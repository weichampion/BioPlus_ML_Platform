#!/usr/bin/env bash
# build_trt.sh —— 在目标 GPU 上构建 TensorRT engine（spec §6.4）
#
# 强制规则：
#   1. 只在目标架构机器上构建（sm_75 -> 2080Ti, sm_86 -> 3090）
#   2. TRT 版本必须与 Triton 运行时一致
#   3. 构建结果按 (onnx_hash, profile, trt_ver, arch, precision, calib_hash) 缓存
set -euo pipefail

ARCH=""
PRECISION="fp16"
MODEL="encoder"
ARTIFACT_DIR="${ARTIFACT_DIR:-/artifacts}"
CACHE_DIR="${CACHE_DIR:-/cache/trt}"
CALIB_CACHE="${CALIB_CACHE:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
    --calib-cache) CALIB_CACHE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "${ARCH}" ]] || { echo "--arch is required" >&2; exit 2; }

if [[ "${MODEL}" == "detector" ]]; then
  PROFILE="image:1x3x1024x1024"
  DEF_MIN="image:1x3x1024x1024"; DEF_OPT="image:4x3x1024x1024"; DEF_MAX="image:8x3x1024x1024"
else
  PROFILE="image:1x3x384x384"
  DEF_MIN="image:1x3x384x384"; DEF_OPT="image:8x3x384x384"; DEF_MAX="image:16x3x384x384"
fi
MIN_SHAPES="${MIN_SHAPES:-${DEF_MIN}}"
OPT_SHAPES="${OPT_SHAPES:-${DEF_OPT}}"
MAX_SHAPES="${MAX_SHAPES:-${DEF_MAX}}"

# --- 1. 校验真实 GPU 架构 ---
CAP_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
ACTUAL="sm_${CAP_RAW//./}"
if [[ "${ACTUAL}" != "${ARCH}" ]]; then
  echo "FATAL: node is ${ACTUAL}, but --arch=${ARCH}. Refuse cross-arch build." >&2
  exit 3
fi

TRT_VER=$(trtexec --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
echo "TensorRT: ${TRT_VER:-unknown}, arch=${ARCH}, precision=${PRECISION}"

ONNX="${ARTIFACT_DIR}/${MODEL}/model.onnx"
[[ -f "${ONNX}" ]] || { echo "missing ${ONNX}" >&2; exit 4; }

# --- 2. 缓存键 ---
ONNX_HASH=$(sha256sum "${ONNX}" | awk '{print $1}')
CALIB_HASH="none"
if [[ "${PRECISION}" == "int8" ]]; then
  [[ -n "${CALIB_CACHE}" && -f "${CALIB_CACHE}" ]] || { echo "int8 requires --calib-cache" >&2; exit 5; }
  CALIB_HASH=$(sha256sum "${CALIB_CACHE}" | awk '{print $1}')
fi
KEY=$(printf '%s|%s|%s|%s|%s|%s|%s|%s' "${ONNX_HASH}" "${ARCH}" "${PRECISION}" "${TRT_VER}" "${MIN_SHAPES}" "${OPT_SHAPES}" "${MAX_SHAPES}" "${CALIB_HASH}" | sha256sum | awk '{print $1}')
mkdir -p "${CACHE_DIR}"
ENGINE="${ARTIFACT_DIR}/${MODEL}/arch/${ARCH}/model_${PRECISION}.plan"
mkdir -p "$(dirname "${ENGINE}")"

if [[ -f "${CACHE_DIR}/${KEY}.plan" ]]; then
  echo "cache hit: ${KEY}"
  cp "${CACHE_DIR}/${KEY}.plan" "${ENGINE}"
else
  echo "building engine (cache miss)..."
  ARGS=(
    --onnx="${ONNX}"
    --minShapes="${MIN_SHAPES}"
    --optShapes="${OPT_SHAPES}"
    --maxShapes="${MAX_SHAPES}"
    --builderOptimizationLevel=5
    --timingCacheFile="${CACHE_DIR}/timing.cache"
    --saveEngine="${ENGINE}"
    --useCudaGraph
    --verbose
  )
  if [[ "${PRECISION}" == "fp16" ]]; then ARGS+=(--fp16); fi
  if [[ "${PRECISION}" == "int8" ]]; then ARGS+=(--int8 --calib="${CALIB_CACHE}"); fi

  trtexec "${ARGS[@]}" 2>&1 | tee "${ARTIFACT_DIR}/${MODEL}/build_${ARCH}_${PRECISION}.log"
  cp "${ENGINE}" "${CACHE_DIR}/${KEY}.plan"
fi

# --- 3. 校验可加载 + 记录 hash ---
trtexec --loadEngine="${ENGINE}" --shapes="${PROFILE}" --iterations=1 --warmUp=100 >/dev/null
ENGINE_HASH=$(sha256sum "${ENGINE}" | awk '{print $1}')
cat > "${ARTIFACT_DIR}/${MODEL}/arch/${ARCH}/engine_${PRECISION}.json" <<JSON
{
  "arch": "${ARCH}",
  "precision": "${PRECISION}",
  "tensorrt": "${TRT_VER}",
  "onnx_sha256": "${ONNX_HASH}",
  "engine_sha256": "${ENGINE_HASH}",
  "min_shapes": "${MIN_SHAPES}",
  "opt_shapes": "${OPT_SHAPES}",
  "max_shapes": "${MAX_SHAPES}",
  "calib_sha256": "${CALIB_HASH}"
}
JSON
echo "OK ${ENGINE} ${ENGINE_HASH}"

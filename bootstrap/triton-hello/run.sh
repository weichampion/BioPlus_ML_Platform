#!/usr/bin/env bash
# 30 分钟验证：GPU -> 容器 -> Triton -> HTTP 推理
set -euo pipefail
cd "$(dirname "$0")"

DOCKER="${DOCKER:-docker}"
if ! $DOCKER info >/dev/null 2>&1; then
  echo "docker unavailable; set DOCKER='sudo docker' or add user to docker group" >&2
  exit 1
fi
trap '$DOCKER rm -f triton-hello >/dev/null 2>&1 || true' EXIT

python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet onnx numpy
python3 make_model.py
cp config.pbtxt model_repository/hello_add/config.pbtxt

$DOCKER rm -f triton-hello >/dev/null 2>&1 || true
$DOCKER run --gpus all --rm -d --name triton-hello \
  -p 8100:8000 -p 8101:8001 -p 8102:8002 \
  -v "$PWD/model_repository:/models" \
  nvcr.io/nvidia/tritonserver:24.05-py3 \
  tritonserver --model-repository=/models --model-control-mode=explicit --load-model=hello_add

echo "waiting for Triton..."
for i in $(seq 1 60); do
  if curl -sf http://localhost:8100/v2/health/ready >/dev/null; then break; fi
  sleep 2
done
curl -sf http://localhost:8100/v2/health/ready && echo " ready"

echo "infer..."
curl -s -X POST http://localhost:8100/v2/models/hello_add/infer \
  -H 'Content-Type: application/json' \
  -d '{"inputs":[{"name":"a","shape":[4],"datatype":"FP32","data":[1,2,3,4]},
                 {"name":"b","shape":[4],"datatype":"FP32","data":[10,20,30,40]}],
       "outputs":[{"name":"c"}]}' | python3 -m json.tool

echo "cleanup"
$DOCKER rm -f triton-hello >/dev/null 2>&1 || true

#!/usr/bin/env bash
# smoke.sh —— 平台最小验收（只读为主；--gpu-test 会临时创建一个 Pod）
#
# 用法：
#   bash bootstrap/smoke.sh
#   bash bootstrap/smoke.sh --gpu-test
#
# 环境变量（可选，缺省则跳过对应检查）：
#   TRITON_URL=http://triton-ocsr.bp-online:8000
#   API_URL=http://ocsr-api.bp-online:8080
#   MINIO_ALIAS=local
#   PG_HOST=postgres.bp-data PG_PORT=5432
#   REDIS_HOST=redis.bp-online REDIS_PORT=6379
#   REDPANDA_BROKERS=redpanda.bp-data:9092
set -u

GPU_TEST=0
[[ "${1:-}" == "--gpu-test" ]] && GPU_TEST=1

PASS=0; FAIL=0; SKIP=0
ok()   { printf '  ✅ %s\n' "$1"; PASS=$((PASS+1)); }
bad()  { printf '  ❌ %s\n' "$1"; FAIL=$((FAIL+1)); }
skip() { printf '  ⏭️  %s\n' "$1"; SKIP=$((SKIP+1)); }
have() { command -v "$1" >/dev/null 2>&1; }

echo "== 1. 节点 =="
if have kubectl && kubectl get nodes >/dev/null 2>&1; then
  kubectl get nodes -o wide || true
  NOT_READY=$(kubectl get nodes --no-headers 2>/dev/null | awk '$2!="Ready"{print $1}')
  [[ -z "$NOT_READY" ]] && ok "所有节点 Ready" || bad "未 Ready: $NOT_READY"
else
  bad "kubectl 不可用或无法连接集群"
fi

echo "== 2. GPU 可分配 =="
if have kubectl; then
  GPU=$(kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' 2>/dev/null || true)
  echo "$GPU"
  if echo "$GPU" | grep -qE ' [1-9]'; then ok "至少一个节点有 nvidia.com/gpu"; else bad "没有可分配的 GPU"; fi
else
  skip "无 kubectl"
fi

if [[ "$GPU_TEST" == "1" ]]; then
  echo "== 2.1 GPU Pod 实测 =="
  POD="gpu-smoke-$(date +%s)"
  if kubectl run "$POD" --rm -i --restart=Never \
      --image=nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04 \
      --overrides='{"spec":{"containers":[{"name":"gpu-smoke","image":"nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04","command":["nvidia-smi"],"resources":{"limits":{"nvidia.com/gpu":"1"}}}]}}' \
      >/tmp/gpu-smoke.log 2>&1; then
    ok "GPU Pod 可调度并执行 nvidia-smi"
    head -20 /tmp/gpu-smoke.log || true
  else
    bad "GPU Pod 失败（见 /tmp/gpu-smoke.log）"
    tail -30 /tmp/gpu-smoke.log || true
  fi
fi

echo "== 3. Triton =="
if [[ -n "${TRITON_URL:-}" ]]; then
  CODE=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$TRITON_URL/v2/health/ready" || true)
  [[ "$CODE" == "200" ]] && ok "Triton ready ($TRITON_URL)" || bad "Triton not ready: HTTP $CODE"
  curl -s --max-time 5 -X POST "$TRITON_URL/v2/repository/index" -d '{}' | head -c 800 || true
  echo
else
  skip "未设置 TRITON_URL"
fi

echo "== 4. API =="
if [[ -n "${API_URL:-}" ]]; then
  CODE=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$API_URL/healthz" || true)
  [[ "$CODE" == "200" ]] && ok "API healthz" || bad "API healthz: HTTP $CODE"
else
  skip "未设置 API_URL"
fi

echo "== 5. MinIO =="
if [[ -n "${MINIO_ALIAS:-}" ]] && have mc; then
  if mc ls "$MINIO_ALIAS" >/dev/null 2>&1; then ok "MinIO alias 可用"; else bad "MinIO alias 不可用"; fi
else
  skip "未设置 MINIO_ALIAS 或缺少 mc"
fi

echo "== 6. PostgreSQL =="
if [[ -n "${PG_HOST:-}" ]] && have pg_isready; then
  pg_isready -h "$PG_HOST" -p "${PG_PORT:-5432}" && ok "PG ready" || bad "PG not ready"
else
  skip "未设置 PG_HOST 或缺少 pg_isready"
fi

echo "== 7. Redis =="
if [[ -n "${REDIS_HOST:-}" ]] && have redis-cli; then
  [[ "$(redis-cli -h "$REDIS_HOST" -p "${REDIS_PORT:-6379}" ping 2>/dev/null)" == "PONG" ]] && ok "Redis PONG" || bad "Redis 无响应"
else
  skip "未设置 REDIS_HOST 或缺少 redis-cli"
fi

echo "== 8. Redpanda =="
if [[ -n "${REDPANDA_BROKERS:-}" ]] && have rpk; then
  rpk cluster health --brokers "$REDPANDA_BROKERS" >/dev/null 2>&1 && ok "Redpanda healthy" || bad "Redpanda 异常"
else
  skip "未设置 REDPANDA_BROKERS 或缺少 rpk"
fi

echo
printf '结果：PASS=%d FAIL=%d SKIP=%d\n' "$PASS" "$FAIL" "$SKIP"
[[ "$FAIL" -eq 0 ]] || exit 1

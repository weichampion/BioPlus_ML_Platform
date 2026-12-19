#!/usr/bin/env bash
# 在 13 号机（llm1）上构建、导入并部署平台。可重复执行；不会覆盖已有密钥和数据。
#   bash deploy/k8s/overlays/node13/deploy.sh            # 构建 + 部署
#   SKIP_BUILD=1 TAG=<已导入的 tag> bash .../deploy.sh    # 只部署
set -euo pipefail
cd "$(dirname "$0")/../../../.."
OVERLAY=deploy/k8s/overlays/node13
TAG=${TAG:-$(git rev-parse --short HEAD)}
PY_BASE=${PY_BASE:-docker.m.daocloud.io/library/python:3.11-slim}
NGINX_BASE=${NGINX_BASE:-docker.1ms.run/nginxinc/nginx-unprivileged:1.27-alpine}
PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
# 本机 shell 通常设置了 HTTP 代理，kubectl 经代理访问 API Server 会 TLS 超时
API_HOST=$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}' | sed -E 's#https?://([^:/]+).*#\1#')
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1},$API_HOST" no_proxy="${no_proxy:-localhost,127.0.0.1},$API_HOST"

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  docker build -f deploy/docker/Dockerfile.python --build-arg BASE="$PY_BASE" --build-arg PIP_INDEX_URL="$PIP_INDEX_URL" \
    -t "biopulse/platform:$TAG" .
  docker build -f deploy/docker/Dockerfile.platform-gpu --build-arg BASE="biopulse/platform:$TAG" \
    --build-arg PIP_INDEX_URL="$PIP_INDEX_URL" -t "biopulse/platform-gpu:$TAG" deploy/decimer
  # 国内镜像源拿不到 node 基础镜像：前端在本机构建，再用同一份 nginx 配置打包
  ctx=$(mktemp -d); trap 'rm -rf "$ctx"' EXIT
  (cd web && { [ -e node_modules ] || npm ci; } && npx tsc --noEmit -p . && npx vite build --outDir "$ctx/dist" --emptyOutDir)
  cp deploy/docker/nginx.conf "$ctx/"
  printf 'FROM %s\nCOPY nginx.conf /etc/nginx/conf.d/default.conf\nCOPY dist /usr/share/nginx/html\nEXPOSE 8080\n' \
    "$NGINX_BASE" > "$ctx/Dockerfile"
  docker build -t "biopulse/web:$TAG" "$ctx"
  # 训练与 Airflow 镜像的素材：预训练权重、Airflow 依赖约束（下载一次后复用）
  A=deploy/docker/assets; mkdir -p "$A/pretrained"
  W="$A/pretrained/resnet18-f37072fd.pth"
  [ -s "$W" ] || curl -fL --retry 5 -C - -o "$W" https://download.pytorch.org/models/resnet18-f37072fd.pth
  sha256sum "$W" | grep -q '^f37072fd' || { echo "pretrained weight checksum mismatch: $W" >&2; exit 1; }
  [ -s "$A/constraints-3.11.txt" ] || curl -fL -o "$A/constraints-3.11.txt" \
    https://raw.githubusercontent.com/apache/airflow/constraints-2.10.3/constraints-3.11.txt
  docker build -f deploy/docker/Dockerfile.trainer --build-arg BASE="${TRAINER_BASE:-$PY_BASE}" \
    --build-arg PIP_INDEX_URL="$PIP_INDEX_URL" --build-arg GIT_SHA="$(git rev-parse HEAD)" -t "biopulse/trainer:$TAG" .
  docker build -f deploy/docker/Dockerfile.airflow --build-arg BASE="${AIRFLOW_BASE:-$PY_BASE}" \
    --build-arg PIP_INDEX_URL="$PIP_INDEX_URL" --build-arg DEBIAN_MIRROR="${DEBIAN_MIRROR:-http://mirrors.tuna.tsinghua.edu.cn}" \
    -t "biopulse/airflow:$TAG" .
  for i in platform platform-gpu web trainer airflow; do docker save "biopulse/$i:$TAG" | ctr -n k8s.io images import -; done
fi

mkdir -p /data/biopulse/pv/{model-registry,release-artifacts,redis,postgres,minio,train-ocsr,train-path,airflow-logs}
kubectl apply -f deploy/k8s/base/00-namespaces.yaml

# 密钥只在首次生成，之后复用（重新生成会导致 PG 密码与数据目录不一致、制品签名失效）
if ! kubectl get secret -n bp-online biopulse-secrets >/dev/null 2>&1; then
  r() { openssl rand -hex 24; }
  pg=$(r) ak=$(openssl rand -hex 10) sk=$(r) rd=$(r)
  kubectl create secret generic biopulse-data -n bp-data --from-literal=POSTGRES_PASSWORD="$pg" \
    --from-literal=MINIO_ACCESS_KEY="$ak" --from-literal=MINIO_SECRET_KEY="$sk"
  kubectl create secret generic biopulse-redis -n bp-online --from-literal=REDIS_PASSWORD="$rd"
  kubectl create secret generic biopulse-secrets -n bp-online \
    --from-literal=PG_DSN="postgresql://biopulse:$pg@postgres.bp-data:5432/biopulse" \
    --from-literal=REDIS_URL="redis://:$rd@redis.bp-online:6379/0" \
    --from-literal=MINIO_ACCESS_KEY="$ak" --from-literal=MINIO_SECRET_KEY="$sk" \
    --from-literal=INTERNAL_TOKEN="$(r)" --from-literal=AUTH_DEV_SECRET="$(r)" --from-literal=ARTIFACT_HMAC_SECRET="$(r)"
fi
if ! kubectl get secret -n bp-dev run-store >/dev/null 2>&1; then    # 正式运行的存储服务（C-35）
  t=$(openssl rand -hex 24)
  for ns in bp-dev bp-online; do kubectl create secret generic run-store -n "$ns" --from-literal=TOKEN="$t"; done
fi
# 编排 / 训练命名空间需要同一份连接信息；Airflow 账号、会话密钥单独生成一次
if ! kubectl get secret -n bp-orchestration airflow-secrets >/dev/null 2>&1; then
  apw=$(openssl rand -hex 16)
  pgp=$(kubectl get secret -n bp-data biopulse-data -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)
  kubectl create secret generic airflow-secrets -n bp-orchestration \
    --from-literal=AIRFLOW_USERNAME=biopulse --from-literal=AIRFLOW_PASSWORD="$apw" \
    --from-literal=AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="postgresql+psycopg2://biopulse:$pgp@postgres.bp-data:5432/airflow" \
    --from-literal=AIRFLOW__WEBSERVER__SECRET_KEY="$(openssl rand -hex 24)" \
    --from-literal=AIRFLOW__CORE__FERNET_KEY="$(openssl rand -base64 32 | tr '+/' '-_')"
  kubectl create secret generic airflow-api -n bp-online \
    --from-literal=AIRFLOW_USERNAME=biopulse --from-literal=AIRFLOW_PASSWORD="$apw"
fi
for ns in bp-orchestration bp-training-ocsr bp-training-path; do
  kubectl get secret -n bp-online biopulse-secrets -o json \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); json.dump({"apiVersion":"v1","kind":"Secret","type":d["type"],"data":d["data"],"metadata":{"name":d["metadata"]["name"],"namespace":sys.argv[1]}},sys.stdout)' "$ns" \
    | kubectl apply -f -
done
kubectl create configmap decimer-server -n bp-online --from-file=deploy/decimer/server.py --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -k "$OVERLAY/data"
kubectl rollout status -n bp-data deploy/postgres deploy/minio --timeout=180s
kubectl rollout status -n bp-online deploy/redis --timeout=120s

kubectl exec -n bp-data deploy/postgres -- sh -c \
  "psql -U biopulse -tAc \"select 1 from pg_database where datname='airflow'\" | grep -q 1 || createdb -U biopulse airflow"

kubectl delete job -n bp-online db-migrate --ignore-not-found
sed "s/__TAG__/$TAG/" "$OVERLAY/migrate-job.yaml" | kubectl apply -f -
kubectl wait -n bp-online --for=condition=complete job/db-migrate --timeout=180s

# 按需服务（C-40）的副本数由 ocsr-api 管：apply 前记下，apply 后还原，正在用的不会被清单里的 0 停掉
declare -A KEEP
for d in ocsr-infer decimer-ocsr; do
  KEEP[$d]=$(kubectl get deploy -n bp-online "$d" -o jsonpath='{.spec.replicas}' 2>/dev/null || echo 0)
done
kubectl kustomize "$OVERLAY" | sed "s/__TAG__/$TAG/" | kubectl apply -f -
for d in ocsr-infer decimer-ocsr; do kubectl scale deploy -n bp-online "$d" --replicas="${KEEP[$d]:-0}"; done
# ConfigMap 内容变化不会触发滚动：代码更新后显式重启引擎
kubectl patch deploy -n bp-online decimer-ocsr --type merge -p "{\"spec\":{\"template\":{\"metadata\":{\"annotations\":{\"biopulse.ai/server-sha\":\"$(sha256sum deploy/decimer/server.py | cut -c1-12)\"}}}}}"
for d in decimer-ocsr ocsr-infer release-controller ocsr-api job-worker hard-example-miner web; do
  kubectl rollout status -n bp-online "deploy/$d" --timeout=360s
done
kubectl rollout status -n bp-orchestration deploy/airflow --timeout=400s
kubectl get pods -n bp-online -o wide

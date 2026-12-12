# BioPulse 本地真机开发规范（DEV-SPEC v1.1）

| 项 | 值 |
| :--- | :--- |
| 适用环境 | 自有 K8s（原生）+ HAMi GPU 插件 + 已有 Airflow / PostgreSQL / Redis |
| 与 SPEC 的关系 | **产品与契约以 [`SPEC.md`](../SPEC.md) 为准**；本文只规定"怎么在真机上开发、部署、扩展、验收" |
| 代码基线 | `dev@ff10ec0`（v0.1）+ P0-1..P0-7 落地（v0.2） |
| 读者 | 后续二次开发的后端 / ML / 平台工程师 |

> 约定：`MUST / SHOULD / MAY` 同 SPEC。本文中 **[P0]** 表示上真机前必须完成，否则链路跑不通。

---

## 目录

1. 完成度核查（是否开发完毕）
2. 环境映射：你的组件 ↔ 平台依赖
3. 三种开发模式
4. 配置规范（环境变量全集）
5. 基础服务约定（PG / Redis / 对象存储 / 事件总线）
6. GPU 与 HAMi 规范
7. Airflow 集成规范
8. Spark 规范
9. Triton 与发布控制器的部署拓扑
10. 真机落地步骤（按 Gate 推进）
11. 二次开发规范
12. 测试与验收
13. 已知坑

---

## 1. 完成度核查（是否开发完毕）

**结论：没有开发完毕。** v0.1 交付了各子系统的可运行实现，并在单机上（SQLite + fakeredis + 本地对象存储 +
onnxruntime + LocalEngine）跑通了"数据 → 训练 → 发布 → 推理 → 反馈"全链路（101 个测试通过）。
但下面三类工作仍然存在，其中 §1.3 的 P0 项**不做就无法在集群里跑通发布**。

### 1.1 已实现并验证（单机）

| 模块 | 内容 | 验证方式 |
| :--- | :--- | :--- |
| TaskSpec / 插件 | OCSR、图像分类两个插件；新增任务不改控制器 | 单测 + 端到端 |
| 数据集管线（阶段代码） | ingest→render→crop→dedupe→split→validate→pack→publish；连通分量切分；门禁绑定 manifest | LocalEngine 单测 |
| 训练 CLI | data-gate / train / evaluate / export；`linear_softmax`（CPU）真实训练、ONNX 导出 | 单测 + 端到端 |
| 门禁 G1–G5 | numpy↔ONNX Runtime 真实 parity、质量、校准、bootstrap 发布判定 | 单测 |
| 发布控制器 | 状态机、DB 租约、签名、补偿、灰度、guardrail、回滚 | 16 个验收测试 |
| 在线 API | 鉴权、限流、幂等、缓存、路由、降级、异步任务、复核、反馈、数据集、Airflow 触发 | 单测 + uvicorn 冒烟 |
| job-worker | PDF 拆页、续跑、partial、DLQ、HMAC webhook、HardExampleMiner | 单测 |
| GPU Lease | 互斥、排队、3×TTL、抢占协议、GPU-H | 单测 |
| Web | 工作台、任务、复核（键盘流）、队列、数据集与训练、发布、用量 | `tsc` + `vite build`（无浏览器 E2E） |
| 真实数据案例 | CIFAR-10 60k → SparkEngine(local[8]) → ResNet18 → G1–G5 → 发布 → 真实 HTTP 推理/压测 | `scripts/run_real_case.py`、`docs/REAL_CASE_CIFAR10.md` |

### 1.2 已写但从未在真实组件上运行（真机必须逐项验证）

| 组件 | 代码位置 | 风险点 |
| :--- | :--- | :--- |
| SparkEngine / spark-submit 入口 | `pipelines/src/biopulse_pipelines/dataset/engine.py`、`pipelines/spark/jobs/` | 已在 `local[8]` 跑过 60k CIFAR-10（21.6s）；**未在真 Spark/K8s 集群**；executor 端对象存储凭据、分区数仍需验证 |
| Iceberg 写入 + tag | `SparkEngine.snapshot` | catalog 配置、`CREATE OR REPLACE TAG` 需 Iceberg ≥ 1.2 SQL 扩展 |
| Airflow DAG | `pipelines/airflow/dags/*.py` | provider 版本、模板渲染、KPO 权限、XCom sidecar |
| Triton 管理 / gRPC 后端 | `release_controller/model_server.py::TritonHttpAdmin`、`ocsr_api/backend.py::TritonGrpcBackend` | 模型级 reload 语义、优先级参数、输出名缓存 |
| Kafka 事件总线 | `biopulse_core/events.py::KafkaEventBus` | 依赖 `kafka-python`；无 Kafka 时用 Redis Streams |
| S3/MinIO 存储 | `biopulse_core/storage.py::S3ObjectStore` | 预签名 URL 的对外域名、对象锁桶 |
| cosign 签名 | `release_controller/artifact.py::CosignSigner` | 密钥注入方式 |
| OIDC + PKCE | `ocsr_api/auth.py`、`web/src/auth.tsx` | JWKS 地址拼接（Keycloak/通用两种）、角色 claim 位置 |
| OCSR Swin-B recipe | `ml/src/biopulse_ml/recipes/ocsr_swin.py` | 未训练过；缺 atom/bond/坐标辅助损失 |

### 1.3 上真机前必须修的问题 [P0]

> **状态（v0.2，2026-12-05）**：P0-1..P0-7 的代码与清单已修改并通过单测 / `kubectl kustomize`。
> 这只表示"具备上真机条件"，**不表示已在你的集群验证**；仍按 §10 的 Gate 逐项验收。

| # | 原问题 | 修复 | 状态 | 真机验收 |
| :--- | :--- | :--- | :---: | :--- |
| P0-1 | `GATE_RUNNER=file` 但无人写报告 | 控制器清单改为 `GATE_RUNNER=subprocess`；`make_gate_runner` 支持 `file/subprocess/k8s`；`K8sJobGateRunner` 挂共享 PVC、失败 Job 收敛为门禁失败 | ✅ | 发布一次，`release_steps.GATE_REPORT` 有报告；切 `k8s` 后 Job 完成并收集 |
| P0-2 | 控制器没有 `MODEL_REPOSITORY` | 控制器迁到 `bp-online`，挂 `model-registry` PVC 到 `/models`，设置 `MODEL_REPOSITORY=/models`、`TRITON_ADMIN_URL`、`TRITON_TARGET_ARCH`；NodeSelector/toleration 跟随推理节点 | ✅ | `sync` 后 Triton 仓库出现数字版本目录，LOADING 成功 |
| P0-3 | HAMi 下 `nvidia.com/gpu: 1` 不独占 | Triton 与训练 Pod 增加 `nvidia.com/gpucores: 100`、`nvidia.com/gpumem-percentage: 100`；`bp-online` / 训练命名空间配额增加 gpucores | ✅ | §6.3 的 dev 切片 Pod 不能落到在线卡 |
| P0-4 | 官方 Triton 镜像无 PyTorch | 新增 `deploy/docker/Dockerfile.triton`（torch 2.3.1 cu121 + pyyaml），`13-triton.yaml` 使用 `biopulse/triton` | ✅ | `ocsr_decoder` 能 load，Python backend 推理成功 |
| P0-5 | 没有迁移工具 | `alembic.ini` + `migrations/`（基线 `0061c1191034`），`tests/test_migrations.py` 验证与 `schema.metadata` 一致 | ✅ | 真 PG 首建后 `alembic stamp head`；后续变更走迁移 |
| P0-6 | 没有 web 的 K8s 清单 | 新增 `deploy/k8s/base/16-web.yaml`（Deployment/Service/PDB/Ingress）+ 非特权 nginx 镜像 + NetworkPolicy | ✅ | Ingress 打开工作台，`/v1` 反代可用 |
| P0-7 | RoleBinding 主体写死 | base 保留默认值；`deploy/k8s/overlays/example` 用 patches 改 `airflow-pod-launcher` / `spark-driver` 的 subjects | ✅ | 按实际 Airflow namespace/SA 改 overlay，KPO 与 spark-submit 有权限 |

### 1.4 SPEC 范围内仍未实现的功能

Flink 流处理（HardExampleMiner 目前是 MVP 消费者）；无标注页面检测（Ray Data + Triton）；TRT 构建流水线与维护窗口；
`outbox` P1 触发器；OpenTelemetry span、Grafana 看板、告警规则；L2 降级（INT8 变体）；Ketcher 编辑器；
API 响应 `response_model`；备份 / 恢复演练自动化；分类 recipe（ResNet18 已补真实训练；ConvNeXt / ViT 未实现）。
建议按 SPEC §16.6 的 Epic 编号开票，见 §11.9。

---

## 2. 环境映射：你的组件 ↔ 平台依赖

| 平台依赖 | 你已有 | 平台怎么用 | 没有时的替代 |
| :--- | :---: | :--- | :--- |
| Kubernetes | ✅ | 所有服务、训练 Pod、Spark on K8s | — |
| GPU 调度 | ✅ HAMi | 在线 / 训练整卡独占，dev 切片（§6） | — |
| PostgreSQL | ✅ | 业务库 `biopulse`（`PG_DSN`）；可选 `mlflow` 库 | — |
| Redis | ✅ | 路由（`route:*`）、限流、幂等、缓存、Redis Streams 事件 | — |
| Airflow | ✅ | `build_dataset`、`train_to_serve` 两个 DAG（§7） | — |
| 对象存储（S3 协议） | ❓ 需确认 | bronze / silver / gold / models / mlflow 等桶（§5.3） | 部署 MinIO（单实例 + PVC 即可起步） |
| 事件总线 | ❓ | 预测 / 反馈 / 任务事件 | **`EVENT_BUS=redis`**（Redis Streams，已测试），无需 Kafka |
| Triton | ❓ | 在线推理 | 开发期 `INFERENCE_BACKEND=onnx-local` + `MODEL_SERVER=onnx-local`（仅 ONNX 模型） |
| Spark | ❓ | 数据集构建 | Airflow worker 内 `local[*]`（需 Java + pyspark），或 `--engine local`（单进程，同一套阶段代码） |
| 镜像仓库 | ❓ | 平台镜像 | 本地 registry（`registry:2`）或 Harbor |
| MLflow | 可选 | 实验追踪 | 不设 `MLFLOW_TRACKING_URI` 时写 `{run_dir}/tracking.json` |
| OIDC IdP | 可选 | Web 登录 | 开发期 `AUTH_MODE=dev` |

开发前 MUST 填写下表并提交到 `deploy/k8s/overlays/<env>/README.md`（建议新建 overlay，见 §10）：

| 变量 | 值 |
| :--- | :--- |
| PG 地址 / 库名 / 账号 | |
| Redis 地址 / DB 号 / 密码 | |
| Airflow Web/API 地址、认证方式、Worker 所在命名空间与 SA | |
| 对象存储 endpoint / 桶前缀 / 凭据来源 | |
| GPU 节点名、型号、`gpu-model` 标签 | |
| 镜像仓库地址 | |
| StorageClass（RWO / RWX 是否可用） | |

---

## 3. 三种开发模式

| 模式 | 用途 | 依赖 | 入口 |
| :--- | :--- | :--- | :--- |
| **L0 单进程** | 改业务逻辑、写单测 | 仅 Python 3.11（+ Node 20 改前端） | `make venv && make test`；`make dev-api`；`make demo-pipeline` |
| **L1 本地进程 + 集群服务** | 调试与真实 PG/Redis/对象存储的交互 | `kubectl port-forward` 或直连 | 设置 §4 环境变量后运行 `uvicorn ... --factory` |
| **L2 集群内** | 联调 Airflow / Spark / Triton / HAMi | 镜像 + kustomize overlay | `kubectl apply -k deploy/k8s/overlays/<env>` |

规则：

- 新功能 MUST 先在 L0 用单测覆盖（fakeredis / SQLite / LocalEngine / MockBackend），再上 L1 / L2；
- L1 连接共享 PG 时 MUST 使用独立库（如 `biopulse_dev_<name>`），禁止连生产库调试；
- L2 的每次部署 MUST 走镜像 tag（git sha），禁止 `latest`。

L1 示例（API 连集群 PG/Redis，推理先用 mock）：

```bash
export PG_DSN=postgresql://biopulse:***@127.0.0.1:5432/biopulse_dev_alice
export REDIS_URL=redis://:***@127.0.0.1:6379/5 EVENT_BUS=redis
export OBJECT_STORE=s3 MINIO_ENDPOINT=http://127.0.0.1:9000 MINIO_ACCESS_KEY=... MINIO_SECRET_KEY=...
export MOCK_INFERENCE=1 AUTH_MODE=dev AUTH_DEV_SECRET=$(openssl rand -hex 32) TASKSPEC_DIR=./tasks
make dev-api
```

---

## 4. 配置规范（环境变量全集）

所有服务只通过环境变量配置（`biopulse_core.config.Settings` + 少量服务专用变量）。
敏感值 MUST 放 Secret `biopulse-secrets`，非敏感值放 ConfigMap `biopulse-config`（`deploy/k8s/base/05-config.yaml`）。

### 4.1 公共

| 变量 | 默认 | 说明 | 敏感 |
| :--- | :--- | :--- | :---: |
| `PG_DSN` | `sqlite:///./.data/biopulse-dev.db` | `postgresql://user:pass@host:5432/db` | ✅ |
| `REDIS_URL` | `fakeredis://local` | 真实环境 `redis://:pass@host:6379/0`；`fakeredis://` 仅测试 | ✅ |
| `EVENT_BUS` | `redis` | `redis`（Streams）/ `kafka` / `memory` | |
| `KAFKA_BOOTSTRAP` | `localhost:9092` | `EVENT_BUS=kafka` 时 | |
| `OBJECT_STORE` | `local` | 集群内 MUST 为 `s3` | |
| `OBJECT_STORE_ROOT` | `./.data/objects` | `local` 时的目录 | |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | — | S3 兼容存储 | ✅（key） |
| `TASKSPEC_DIR` | `./tasks` | 镜像内为 `/etc/biopulse/tasks` | |
| `INTERNAL_TOKEN` | 开发默认值 | 服务间认证；非 dev 模式下使用默认值会拒绝启动 | ✅ |
| `AUTH_MODE` | `dev` | `dev` / `oidc` | |
| `AUTH_DEV_SECRET` | 开发默认值 | dev JWT 签名密钥（≥ 32 字节） | ✅ |
| `OIDC_ISSUER` / `OIDC_CLIENT_ID` / `OIDC_AUDIENCE` | — | `AUTH_MODE=oidc` 时必填 issuer | |
| `MOCK_INFERENCE` | `1` | 1 = mock 推理 + Fake 模型服务 | |

### 4.2 ocsr-api

| 变量 | 说明 |
| :--- | :--- |
| `INFERENCE_BACKEND` | `mock` / `triton` / `onnx-local`（默认按 `MOCK_INFERENCE` 推断） |
| `TRITON_URL` | Triton gRPC，如 `triton-ocsr.bp-online:8001` |
| `MODEL_REPOSITORY` | `onnx-local` 时的模型仓库路径 |
| `RELEASE_CONTROLLER_URL` | 发布代理目标 |
| `AIRFLOW_URL` / `AIRFLOW_USERNAME` / `AIRFLOW_PASSWORD` / `AIRFLOW_TOKEN` | 触发 DAG；不设则只发事件，`POST /v1/datasets` 返回 503 |
| `PUBLIC_BASE_URL` | 本地对象存储预签名 URL 的对外地址 |
| `CORS_ORIGINS` | 逗号分隔 |
| `MOCK_LATENCY_MS` | mock 后端模拟延迟 |
| `MAX_INFLIGHT_INTERACTIVE` / `MAX_INFLIGHT_BATCH` | 进程内准入上限（默认 128 / 32）；**按实测容量设置**，超过快速 429，避免排队到 P99 超 SLO |
| `OCSR_CHEM_INLINE` / `OCSR_CHEM_WORKERS` / `OCSR_CHEM_TIMEOUT_S` | RDKit 进程池（生产 MUST 不设 INLINE） |

### 4.3 release-controller

| 变量 | 说明 |
| :--- | :--- |
| `MODEL_SERVER` | `fake` / `triton` / `onnx-local` |
| `TRITON_ADMIN_URL` | Triton HTTP，如 `http://triton-ocsr.bp-online:8000` |
| `MODEL_REPOSITORY` | **[P0-2]** Triton 模型仓库挂载路径（如 `/models`） |
| `TRITON_TARGET_ARCH` | TRT 模式选择 engine：`sm_75` / `sm_86` |
| `ARTIFACT_DIR` | 制品工作目录（PVC） |
| `ARTIFACT_UPLOAD` | 1 = 打包后上传 `models` 桶 |
| `MODEL_BUCKET_URI` | 制品桶名，默认 `models` |
| `ARTIFACT_SIGNER` / `ARTIFACT_HMAC_SECRET` | `hmac`（dev）/ `cosign` |
| `GATE_RUNNER` / `GATE_GOLDEN` | **[P0-1]** `file` / `subprocess` / `k8s`（见下） |
| `GATE_NAMESPACE` / `GATE_IMAGE` / `GATE_ARTIFACTS_PVC` / `GATE_ARTIFACT_MOUNT` | `k8s` 模式：Job 命名空间、镜像、共享 PVC、挂载点（默认 `release-artifacts` / `/artifacts`） |
| `GATE_SERVICE_ACCOUNT` / `GATE_TASKSPEC_MOUNT` | `k8s` 模式：Job 的 SA 与 TaskSpec 挂载路径 |
| `GATE_NODE_SELECTOR` / `GATE_TOLERATIONS` | `k8s` 模式：JSON，如 `{"gpu-model":"rtx-2080ti"}`（`local-path` RWO 必须同节点） |
| `PROM_URL` | guardrail 指标源；不设则 guardrail 无数据（不会触发自动回滚）。ocsr-api 也用它读 DCGM 指标（资源视图） |
| `GPU_K8S_SOURCE` / `GPU_INVENTORY` | ocsr-api 资源视图：`1` = 读 K8s nodes/pods（HAMi 分配，需 `biopulse-gpu-viewer` ClusterRole）；`GPU_INVENTORY` = 静态 JSON 兜底 |
| `K8S_CLUSTER_SOURCE` | `1` = 管理员资源页读取真实 K8s 总览（节点 CPU/内存、Pod、命名空间、ResourceQuota、metrics-server；需 `biopulse-resource-viewer` ClusterRole，已在 `10-ocsr-api.yaml`） |
| `GUARDRAIL_INTERVAL_S` / `WARMUP_N` / `CONTROLLER_ID` / `RELEASE_DRY_RUN` | 见 SPEC §9 |

### 4.4 job-worker / 训练 / 管线

| 变量 | 说明 |
| :--- | :--- |
| `OCSR_API_URL` / `WORKER_API_KEY` | worker 以平台服务账号调用 API（API Key 需 `tenant_id="*"`、`roles=["service"]`） |
| `JOB_MAX_RUNNING` | 全局批处理槽位（C-20）；**ocsr-api 与 job-worker 必须相同**（API 用它算排队位置与资源是否不足） |
| `MAX_INFLIGHT_PAGES` / `GPU_QUEUE_TOKENS` / `WORKER_ID` | 并发控制 |
| `ARTIFACT_ROOT` | 训练运行目录（训练 PVC） |
| `EXPORT_UPLOAD` | 1 = export 上传 `mlflow` 桶（集群内 MUST） |
| `TRAIN_GPU` / `BIOPULSE_TENANT` | 训练 CLI 默认值 |
| `MLFLOW_TRACKING_URI` | 设置后写 MLflow |
| `BIOPULSE_TRAIN_EXECUTOR` | DAG：`kubernetes`（默认）/ `local` |
| `BIOPULSE_REGISTRY` / `BIOPULSE_IMAGE_TAG` | DAG 拉取的训练镜像 |
| `BIOPULSE_SPARK_CONN` / `BIOPULSE_SPARK_IMAGE` / `BIOPULSE_APP_ROOT` | build_dataset DAG |
| `ICEBERG_CATALOG` | 设置后 Spark 写 Iceberg |
| `GIT_SHA` / `IMAGE_DIGEST` | 写入数据集与复现 manifest |

---

## 5. 基础服务约定

### 5.1 PostgreSQL

- 库：`biopulse`（业务）；MLflow MAY 单独建 `mlflow` 库。
- 账号：业务账号只授予 `biopulse` 库权限；MUST NOT 使用超级用户。
- **建库 / 升级**：仓库已含 Alembic 基线（`alembic.ini`、`migrations/versions/0061c1191034_baseline_v0_1.py`）[P0-5]：

```bash
# 空库：直接建全部表
PG_DSN=postgresql://biopulse:***@host:5432/biopulse make migrate
# 已由 create_all 建过表的库：只打基线，不重复建
PG_DSN=... alembic stamp head
```

  之后表结构变更 MUST：改 `biopulse_core/schema.py` → `alembic revision --autogenerate` → 人工审阅 → 在 SPEC 记录。
  `tests/test_migrations.py` 会校验迁移与 `metadata` 无差异。
  届时 SHOULD 把各服务的 `create_schema=True` 改为仅在 SQLite / 测试时开启。
- 备份：按 SPEC §13.3（全量 + WAL，RPO 15min）。

### 5.2 Redis

| Key 前缀 | 写入方 | 说明 |
| :--- | :--- | :--- |
| `route:{model}`、`route:{model}:changed`（pub/sub） | **只允许** release-controller（FR-ARCH-01） | 路由 JSON；Lua CAS |
| `rl:{tenant}:{priority}` | ocsr-api | 令牌桶 |
| `quota:{tenant}:pages:{yyyymmdd}` | ocsr-api、job-worker | 日页数 |
| `idem:{tenant}:{scope}:{key}` | ocsr-api | 幂等，24h |
| `res:*`、`neg:*` | ocsr-api | L2 缓存、负缓存 |
| `upload:{tenant}:{id}` | ocsr-api | 预签名上传状态 |
| `gpu_tokens:batch`（ZSET） | job-worker | 全局批处理令牌 |
| `biopulse.*`（Stream） | 各服务 | `EVENT_BUS=redis` 时的事件流 |

- 与其他业务共用 Redis 时 MUST 使用独立 DB 号或独立实例；SHOULD 用 ACL 限制只有控制器账号可写 `route:*`。
- 内存淘汰策略 SHOULD 为 `noeviction` 或 `volatile-lru`（路由键无 TTL，不能被淘汰）。

### 5.3 对象存储

桶（`biopulse_core.storage.BUCKETS`）：`bronze`、`silver-pages`、`silver-items`、`gold-datasets`（MUST 开对象锁，FR-DATA-02）、
`gold-predictions`、`models`、`mlflow`、`backups`、`uploads`。建桶命令见 `docker-compose.yml` 的 `minio-init`。
训练只写 `mlflow`；只有控制器写 `models`（FR-TRAIN-03）。

### 5.4 事件总线

没有 Kafka/Redpanda 时 MUST 使用 `EVENT_BUS=redis`。HardExampleMiner 的消费组是 `hard-example-miner`。
切到 Kafka 前 MUST 先补 `KafkaEventBus` 的集成测试（目前未验证）。

---

## 6. GPU 与 HAMi 规范

SPEC 约束（ADR-05、§11.2）：**在线推理卡与全量训练卡整卡独占；HAMi 切片只用于 `bp-dev` 和离线任务**。
集群装了 HAMi 后，`nvidia.com/gpu` 由 HAMi 的设备插件与调度器处理，只写 `nvidia.com/gpu: 1` **不等于独占** [P0-3]。

### 6.1 资源声明

| 工作负载 | 资源声明 | 说明 |
| :--- | :--- | :--- |
| Triton（`bp-online`） | `nvidia.com/gpu: 1` + `nvidia.com/gpucores: 100` + `nvidia.com/gpumem-percentage: 100` | HAMi 约定 `gpucores: 100` 表示独占该卡；同时占满显存，防止其他 Pod 被调度到同卡 |
| 全量训练（`train_to_serve` 的 train / evaluate / export） | 同上 | 修改 `pipelines/airflow/dags/train_to_serve.py` 的 `GPU_TRAIN` |
| dev / HPO / 离线批 | `nvidia.com/gpu: 1` + `nvidia.com/gpumem: <MiB>` + `nvidia.com/gpucores: <%>` | 受 `bp-dev` 的 `hami-slices` ResourceQuota 约束（12GiB / 60%） |

> 以上是 HAMi 社区文档的约定。HAMi 各版本的资源名与"独占"语义 MUST 以你集群里 HAMi 版本的文档为准，
> 落地后用 §6.3 的检查验证。

### 6.2 节点

```bash
kubectl label node <推理卡节点> gpu-model=rtx-2080ti
kubectl label node <训练卡节点> gpu-model=rtx-3090
kubectl taint node <推理卡节点> dedicated=inference:NoSchedule   # FR-TEN-05
kubectl taint node <训练卡节点> dedicated=training:NoSchedule
```

- 在线卡 SHOULD 在 HAMi 配置里排除切片（节点注解或 HAMi 的节点级配置），从根上避免 dev Pod 落到推理卡。
- MUST NOT 在同一节点同时启用 HAMi 切片与 MPS（SPEC §11.2）。

### 6.3 验证

```bash
# 1) 在线卡独占：Triton 运行时，再提交一个 dev 切片 Pod，应当 Pending 或落到别的卡
kubectl -n bp-dev run gpu-probe --image=nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"p","image":"nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04","command":["sleep","600"],"resources":{"limits":{"nvidia.com/gpu":"1","nvidia.com/gpumem":"2048"}}}]}}'
# 2) 切片隔离：dev Pod 内 nvidia-smi 只能看到被分配的显存
# 3) 全量训练拿 GPU Lease（平台层互斥，与 HAMi 独立）：训练运行中查看持有者与排队
curl -s $API/v1/usage -H "Authorization: Bearer $TOKEN" | jq .leases
```

GPU Lease（`biopulse_core/lease.py`）与 HAMi 的关系：HAMi 决定 **Pod 落在哪张卡、能用多少**；
Lease 决定 **哪个训练作业有资格用训练卡、如何协商抢占**（FR-TEN-09/11）。两者都需要。

---

## 7. Airflow 集成规范

### 7.1 安装到你现有的 Airflow

Airflow 的 scheduler / worker 环境（镜像）MUST 包含：

```bash
pip install "apache-airflow-providers-cncf-kubernetes>=8.4" "apache-airflow-providers-apache-spark>=4.10"
pip install ./packages/biopulse-core[postgres,s3] ./packages/biopulse-chem-ops[chem] ./packages/biopulse-tasks ./pipelines
# 仅当使用本地执行器（BIOPULSE_TRAIN_EXECUTOR=local）时还需要：
pip install ./ml onnx onnxruntime
```

参考镜像：`deploy/docker/Dockerfile.airflow`（含 Java 17 与 pyspark，可在 worker 内跑 `local[*]` Spark）。

### 7.2 DAG 部署

- DAG 文件：`pipelines/airflow/dags/build_dataset.py`、`train_to_serve.py`；
  通过 git-sync / 镜像 COPY 同步到 Airflow 的 dags 目录。MUST 与已安装的 `biopulse_pipelines` 版本来自同一 commit。
- `TASKSPEC_DIR` 在 scheduler 与 worker 中都要可读（`/etc/biopulse/tasks`）。

### 7.3 连接与变量

| 名称 | 类型 | 用途 |
| :--- | :--- | :--- |
| `spark_default`（或 `BIOPULSE_SPARK_CONN`） | Connection | `spark://local` / `k8s://https://<apiserver>:6443` |
| `PG_DSN`、`OBJECT_STORE`、`MINIO_*`、`TASKSPEC_DIR`、`INTERNAL_TOKEN`、`RELEASE_CONTROLLER_URL` | worker 环境变量 | DAG 任务库与 spark-submit 透传 |
| `BIOPULSE_TRAIN_EXECUTOR` | 环境变量 | 集群内 `kubernetes`；单机调试 `local` |
| `BIOPULSE_REGISTRY` / `BIOPULSE_IMAGE_TAG` | 环境变量 | 训练 Pod 镜像 `{registry}/trainer:{tag}` |

API 侧（ocsr-api）需要能调用 Airflow REST API：启用 `basic_auth` 或 token，并配置 §4.2 的 `AIRFLOW_*`。

### 7.4 权限 [P0-7]

KubernetesPodOperator 在 `bp-training-*` 创建 Pod，SparkSubmit（k8s 模式）在 `bp-data` 创建 driver。
按你 Airflow worker 的实际 ServiceAccount 修改 `deploy/k8s/base/14-training.yaml`、`15-spark.yaml` 里 RoleBinding 的 `subjects`。
训练命名空间 MUST 存在 `biopulse-config`（ConfigMap）、`biopulse-secrets`（Secret）、`training-artifacts`（PVC）、`trainer`（SA）。

### 7.5 运行契约

| DAG | dag_run_id | conf 必填 | 触发方 |
| :--- | :--- | :--- | :--- |
| `build_dataset` | `ds-{dataset_version}` | `task`、`dataset_version`、`sources` | `POST /v1/datasets`、UI |
| `train_to_serve` | `training_job_id` | `task`、`dataset_version`、`config_uri` | `POST /v1/training-jobs`、`build_dataset` 的 `train_after` |

- 同一 `dag_run_id` 重复触发返回已有 run（幂等）；
- `train_to_serve` 的每个阶段执行 `python -m biopulse_ml.cli <cmd>`，最后一行 stdout 是 JSON（即 XCom）；
- 训练被抢占时退出码 3，Airflow 重试即从 checkpoint 续训；
- DAG 成功 / 失败回调写 `training_jobs.status`。

### 7.6 本地调试

```bash
airflow dags test build_dataset 2026-12-05 -c '{"task":"pathology-classification","dataset_version":"path-dev1","sources":"s3://bronze/manifests/path.jsonl"}'
BIOPULSE_TRAIN_EXECUTOR=local airflow dags test train_to_serve 2026-12-05 \
  -c '{"task":"pathology-classification","dataset_version":"path-dev1","config_uri":"s3://mlflow/configs/linear.yaml"}'
```

首次接入 MUST 跑通 `pytest pipelines/tests/test_airflow.py`：装了 Airflow 后 `test_dagbag_imports` 会自动启用。

---

### 7.7 从原始数据到上线模型（13 号机实测流程）

```bash
# 0) 部署（含 Airflow）：bash deploy/k8s/overlays/node13/deploy.sh
# 1) 原始数据入 bronze，生成源清单（格式见 biopulse_pipelines/dataset/stages.py 顶部说明）
python scripts/import_cifar10.py --train train.parquet --test test.parquet --out /tmp/raw --upload-as cifar10-22k
# 2) 一次请求：Spark 清洗/去重/切分/门禁 → 发布数据集 → 训练 → 评估 → 导出 → 门禁 → 发布
curl -X POST $API/v1/datasets -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d \
  '{"task":"cifar10-classification","version":"cifar10-v1","sources":"s3://bronze/manifests/cifar10-22k.jsonl","train_after":true}'
# 3) 只用已有数据集再训练：POST /v1/training-jobs {"task","dataset_version","template"}
```

- 把人工复核过的线上样本并入下一版：请求里加 `"include_feedback": true`（同图以人工标签为准）。
- 换成自己的数据：只需写出同格式的源清单；任务专属清洗阈值写在 `tasks/*.yaml` 的 `data.build`。
- 训练与数据的约定是「数据集版本 + manifest 哈希」，训练代码不读 bronze / silver，也不依赖 Airflow 的中间产物。


## 8. Spark 规范

| 方式 | 适用 | 配置 |
| :--- | :--- | :--- |
| `--engine local` | 开发、几千条以内 | 不需要 Spark |
| Airflow worker 内 `local[*]` | 单机、万级 | worker 装 Java 17 + pyspark；`spark_default = spark://local` |
| Spark on K8s | 生产、十万级以上 | 镜像 `deploy/docker/Dockerfile.spark`；`BIOPULSE_SPARK_IMAGE`；SA `spark@bp-data` |

- Spark 配置基线见 `biopulse_pipelines.dataset.engine.SPARK_CONF`（AQE、DPP、executor 3g，FR-DATA-06）；
- executor 通过 `spark.executorEnv.*` 拿对象存储凭据（DAG 已透传）；`s3://` 自动改写为 `s3a://`，需要 `hadoop-aws` jar；
- Iceberg：设置 `ICEBERG_CATALOG=<name>`，并在 spark-submit 中加入
  `--packages org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:<ver>`、`spark.sql.extensions=org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions`
  与对应 catalog 配置；
- 验收：同一源清单用 `--engine local` 与 `--engine spark` 各构建一次（不同版本号），两者的 `hashes.item_set_sha256`
  与 `counts` MUST 一致（阶段代码相同，结果应确定）。

---

## 9. Triton 与发布控制器的部署拓扑

### 9.1 拓扑约束 [P0-1 / P0-2]

控制器需要写 Triton 的模型仓库（sync 新版本目录），并在 GATING 阶段读写制品目录。
`local-path` 是 RWO、节点绑定，因此单 GPU 推理节点阶段推荐：

```
推理节点（gpu-model=rtx-2080ti）
├── Triton Pod（bp-online）          ── 挂 model-registry PVC → /models
└── release-controller Pod（bp-online）── 同一 PVC → /models（MODEL_REPOSITORY=/models）
                                      ── release-artifacts PVC → /artifacts（ARTIFACT_DIR）
                                      ── GATE_RUNNER=subprocess（门禁在控制器容器内以子进程执行）
```

- base 清单已按上图实现：控制器在 `bp-online`，挂 `model-registry` + `release-artifacts`，并带推理节点 nodeSelector / toleration；
- 有 RWX 存储（NFS / CephFS）时 MAY 保持命名空间分离，两边挂同一个 RWX 卷；
- 子进程门禁占用控制器 CPU，base 设 `limits.cpu: 4`；切到 `GATE_RUNNER=k8s` 时，Gate Job 同样挂 `release-artifacts`（`GATE_ARTIFACTS_PVC`）。

### 9.2 Triton 镜像 [P0-4]

```dockerfile
FROM nvcr.io/nvidia/tritonserver:24.05-py3
RUN pip install --no-cache-dir torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121 pyyaml
```

- 仓库种子：`deploy/triton/model_repository/*/config.pbtxt`（只放 config，版本目录由控制器写入）；
- 启动参数：`--model-control-mode=explicit --strict-model-config=true`；
- 优先级：`X-Request-Priority: interactive → priority 1`，`batch → priority 2`；
- 只有 ONNX 模型的任务（如分类）MAY 先用 `onnx-local` 后端跑通，再切 Triton。

---

## 10. 真机落地步骤（按 Gate 推进）

建议新建 overlay：`deploy/k8s/overlays/<env>/`，在其中 patch 镜像仓库、PVC、GPU 资源、控制器拓扑，不直接改 base。

| 步骤 | 操作 | Gate（通过才进入下一步） |
| :---: | :--- | :--- |
| 0 | 填写 §2 环境表；`bash bootstrap/preflight.sh` | 两节点 GPU、驱动、HAMi 状态有记录 |
| 1 | 按 §1.3 复核 P0-1..P0-7（已实现）；填 `<env>` overlay 的镜像/Airflow 身份 | `kubectl kustomize deploy/k8s/overlays/<env>` 无错误；`pytest` 全绿 |
| 2 | 建库、建桶、建 Redis DB；生成 `biopulse-secrets` | `psql -c 'select 1'`；`mc ls`；`redis-cli ping` |
| 3 | 构建并推送镜像：platform（python）、web、trainer、spark、airflow、triton | 镜像 tag = git sha |
| 4 | `kubectl apply -k deploy/k8s/overlays/<env>` | ocsr-api / release-controller `readyz` 200 |
| 5 | 初始化租户与 job-worker 平台服务账号（`POST /v1/admin/tenants`、`POST /v1/admin/api-keys`，`tenant_id="*"`、`roles=["service"]`），写入 `WORKER_API_KEY` | job-worker 日志无 401 |
| 6 | Airflow 安装依赖与 DAG（§7） | `test_dagbag_imports` 通过；Airflow UI 中两个 DAG 无 import error |
| 7 | 用合成数据跑 `build_dataset`（`biopulse_pipelines.dataset.synthetic` 生成源清单并上传） | `GET /v1/datasets/<v>` 显示门禁通过 |
| 8 | `POST /v1/training-jobs`（`recipe: linear_softmax`，分类任务） | DAG 成功；`GET /v1/releases` 出现 SUCCEEDED（首发成为 stable） |
| 9 | 线上推理（Triton 或 onnx-local） | `POST /v1/tasks/pathology-classification/infer` 返回 `X-Model-Version` = 新版本 |
| 10 | 再训练一次 → canary → 调权重 → promote → rollback | 回滚 ≤ 10s；`release_events` 有审计 |
| 11 | HAMi 验证（§6.3）+ GPU Lease 抢占演练 | 在线卡不被共享；抢占后训练可续 |
| 12 | OCSR：Triton 自定义镜像 + `ocsr_swin` 在 3090 上训练 | 达到 SPEC §16.2 M2 / M3 验收 |

---

## 11. 二次开发规范

### 11.1 仓库与包

| 目录 | 放什么 | 不放什么 |
| :--- | :--- | :--- |
| `packages/biopulse-core` | 任务无关的基础设施（表、存储、事件、路由、Lease、数据集目录） | 任何任务特定逻辑 |
| `packages/biopulse-tasks` | TaskSpec、插件协议、内置插件、切分 / 门禁库 | 服务代码、数据库连接 |
| `packages/biopulse-chem-ops` | 训练与在线共用的预处理 / 化学后处理 | 模型代码 |
| `services/*` | 各服务；服务之间只通过 HTTP / 事件 / 数据库交互 | 互相 import |
| `ml/` | 训练 CLI、recipe、门禁、评估 | 在线服务代码 |
| `pipelines/` | 数据集阶段、引擎、Airflow 任务库、DAG | 训练代码 |

依赖方向：`core ← tasks ← {services, ml, pipelines}`，`chem-ops ← tasks`。MUST NOT 反向依赖。

### 11.2 新增任务类型（FR-TASK-06）

1. `tasks/<name>.yaml`：TaskSpec（可选字段见 SPEC §17.7 C-06）；
2. `packages/biopulse-tasks/src/biopulse_tasks/plugins/<type>.py`：实现 `TaskPlugin` 全部方法，
   以及 `serving`、`mock_infer`、`label_schema`、`dataset_enrich`、`label_key`、`data_checks`、`export_rows`；
3. 注册：内置的写入 `registry._BUILTINS`；外部包用 entry point `biopulse.tasks`；
4. Triton：`deploy/triton/model_repository/<triton_name>/config.pbtxt`（遵守 §9.2 与 SPEC §9.5 约束）；
5. 训练：新增 recipe（§11.3）或复用已有 recipe；
6. 前端：`web/src/components/Results.tsx` 的 `RENDERERS` 增加渲染器，名字 = `TaskSpec.ui.renderer`；
7. golden set ≥ 500 条；
8. 验收：MUST NOT 修改 `release-controller`、`ocsr_api/orchestrator.py`、`routers/infer.py`；
   跑一次"数据集 → 训练 → 门禁 → canary → 回滚"。

### 11.3 新增训练 recipe

- 文件 `ml/src/biopulse_ml/recipes/<name>.py`，实现 `fit / predict / export`，并在 `recipes._RECIPES` 注册；
- `fit` MUST 通过 `ctx.runner.steps(total)` 迭代，并设置 `ctx.runner.save_fn / load_fn`（Lease、checkpoint、续训由 runner 负责）；
- `export` MUST 产出发布输入布局：`{stage}/model.*`、`{stage}/warmup.json`、`preprocess.yaml`、`resources.yaml`、
  `parity/{reference,onnx,runtime}.npz`、`parity/e2e.jsonl`，有条件时加 `perf/perf_analyzer.csv`；
- MUST 使用 `biopulse_chem_ops.image.preprocess` 做预处理（与线上一致，FR-SERVE-06）；
- 训练配置 YAML：`{recipe: <name>, seed: <int>, hyperparams: {...}}`。

### 11.4 新增数据管线阶段

- 写成 `fn(rows: Iterable[dict], ctx: StageContext) -> Iterator[dict]`，放在 `pipelines/.../dataset/stages.py`；
- MUST 可 pickle（Spark executor 执行），不得捕获驱动端对象；客户端通过 `ctx.store()` / `ctx.spec()` 在分区内获取；
- 写对象 MUST 用确定性 key，写前检查 `exists`（FR-DATA-05）；
- 错误不抛出整个分区：产出 `{"_error": ...}` 行，由驱动端汇总成软告警。

### 11.5 新增 / 修改 API

1. 在 `services/ocsr-api/src/ocsr_api/routers/` 实现；写接口支持 `Idempotency-Key`；错误只用 `ApiError(code)`；
   所有查询 MUST 带 tenant 过滤；
2. SHOULD 声明 `response_model`（逐步补齐，见 §1.4）；
3. `make openapi` → `make web-types` → 前端使用生成类型；`tests/test_manifests.py::test_openapi_in_sync` 会拦截未同步的契约；
4. 在 SPEC §5.2 / §17.7 登记。

### 11.6 数据库变更

改 `biopulse_core/schema.py` → Alembic 迁移（§5.1）→ 在 SPEC §17.3 / §17.7 登记。MUST NOT 修改已发布数据集或制品相关表的语义。

### 11.7 代码规范

- Python 3.11；`ruff check`（配置见根 `pyproject.toml`）MUST 通过；
- 文本文件读写 MUST 显式 `encoding="utf-8"`（真机 locale 可能不是 UTF-8，见 §13）；
- 日志只用 `biopulse_core.logjson` 的白名单字段；MUST NOT 记录原图、SMILES 全文、token；
- 指标 label MUST NOT 使用 request_id / item_id / user_id（FR-OBS-01）；
- 外部依赖缺失时 MUST 在 import 处给出明确错误；测试中用 `pytest.importorskip`。

### 11.8 测试规范

| 层 | 位置 | 依赖 | 何时跑 |
| :--- | :--- | :--- | :--- |
| 单元 / 服务 | `packages/*/tests`、`services/*/tests`、`ml/tests`、`pipelines/tests` | 无外部依赖 | 每次提交 |
| 端到端（单机） | `tests/test_e2e.py`、`tests/test_data_to_serve_e2e.py` | onnxruntime | 每次提交 |
| 清单 / 契约 | `tests/test_manifests.py`、`pipelines/tests/test_airflow.py` | — | 每次提交 |
| 集成（真组件） | 新建 `tests/integration/`，用 `@pytest.mark.integration` 标记 | PG / Redis / S3 / Airflow / Spark / Triton | 合并前在真机运行 |

集成测试 SHOULD 优先补：PG 上的租约并发（`SKIP LOCKED`）、Redis Lua 路由 CAS、S3 预签名、
SparkEngine 与 LocalEngine 结果一致性、DagBag、Triton load / reload / 推理。

### 11.9 分支、提交与 DoD

- 分支：`feat/<epic>-<short>`、`fix/<id>-<short>`；MUST NOT 直接推 `main`；
- 提交信息与 PR 描述 MUST 引用需求 ID（如 `FR-REL-09`、`E2.3`）；改契约 MUST 同时改 SPEC；
- DoD（继承 SPEC §16.4）：单测 + 必要的集成测试通过；`make check` 通过；文档更新（SPEC / 本文 / runbook）；
  涉及发布链路的改动 MUST 做一次回滚演练。

---

## 12. 测试与验收

```bash
make venv && make test          # L0：约 1 分钟，101 passed / 1 skipped（DagBag 需要 Airflow）
make check                      # + OpenAPI 一致性
cd web && npm ci && npm run build
pytest -m integration           # 真机集成测试（待补，§11.8）
```

真机冒烟（步骤 4 之后）：

```bash
TOKEN=$(curl -s -X POST $API/v1/dev/token -H 'content-type: application/json' \
  -d '{"sub":"dev","tenant":"acme","roles":["ml-engineer","admin","sre","annotator"]}' | jq -r .access_token)
curl -s $API/readyz
curl -s -X POST $API/v1/tasks/pathology-classification/infer -H "Authorization: Bearer $TOKEN" -F image=@x.png -D -
curl -s $API/v1/models -H "Authorization: Bearer $TOKEN" | jq
curl -s $API/v1/usage  -H "Authorization: Bearer $TOKEN" | jq '.leases'
```

（`/v1/dev/token` 只在 `AUTH_MODE=dev` 下可用。）

---

## 13. 已知坑

| 坑 | 现象 | 处理 |
| :--- | :--- | :--- |
| 主机 locale 非 UTF-8 | 写中文文件报 `UnicodeEncodeError` | 代码已统一显式 UTF-8；容器内设 `LANG=C.UTF-8` |
| Triton 没有版本级 unload | 卸载新版本需要删版本目录后 reload 模型 | 控制器补偿流程已按此实现（`sync.remove` → `unload`） |
| HAMi 下 `nvidia.com/gpu: 1` 不独占 | 在线卡被 dev Pod 共享 | §6.1 |
| `local-path` 卷节点绑定 | 控制器与 Triton 不在同一节点时无法同步模型 | §9.1 |
| 小数据集 + 少量分组 | 某个 split 为空，硬门禁失败 | 增加数据或调整 `split_version`；这是门禁按预期工作 |
| 泄漏键把数据连成一团 | `largest_component_ratio` 软告警、split 极不均衡 | 检查 family_id / InChIKey 的来源质量 |
| `linear_softmax` 的 G3 是 CPU 估算 | 与真实 GPU 性能不符 | 生产 MUST 由 perf_analyzer 在目标卡上覆盖 `perf/perf_analyzer.csv` |
| `AUTH_MODE=dev` 进入共享环境 | 任何人可签发 token | 共享集群 MUST 使用 OIDC；dev 模式只限个人环境 |
| 默认 `INTERNAL_TOKEN` | 非 dev 模式启动即报错（设计如此） | 生成随机值放入 Secret |

---

## 14. 排队、加急审批与资源视图（v0.2，SPEC §17.7 C-20 – C-22）

### 14.1 异步任务排队

| 概念 | 实现 | 配置 |
| :--- | :--- | :--- |
| 优先级 | `jobs.priority`：low / normal / high（用户可选）/ urgent（仅审批） | 提交时 `priority` 表单字段或 JSON 字段 |
| 全局容量 | 同时 running 的异步任务数 ≤ `JOB_MAX_RUNNING` | ocsr-api 与 job-worker 同值 |
| 租户公平 | 同优先级时，当前运行数少的租户先领取 | — |
| 租户上限 | `quotas.max_concurrent_jobs`（默认 2；urgent 不受限） | `POST /v1/admin/tenants` 或直接改表 |
| 背压 | 租户排队数 ≥ `quotas.max_queued_jobs` → 429 `queue_full`，`Retry-After: 30` | 同上 |
| 可见性 | `GET /v1/jobs/{id}.queue`、`GET /v1/queue`、前端"我的任务 / 概览" | — |

实现：`packages/biopulse-core/src/biopulse_core/scheduling.py`；worker 通过 `JobScheduler.claim()` 领取。

### 14.2 加急审批（审批式抢占）

```
用户「申请加急」(POST /v1/preemptions，需理由)
  → 管理员 / SRE 在「加急审批」页查看评估（资源是否不足、会暂停谁）
  → 批准（申请人不能自批）/ 驳回，均写审计 + biopulse.scheduling.v1 事件
  → 执行：目标升为 urgent
        异步任务：资源不足 → 暂停 1 个更低优先级的运行中任务（worker 在下一页前停止调度，在途页完成后放回队列，
                  已完成页保留，恢复时跳过）；资源充足 → 只插队，不暂停任何人
        训练任务：正在排队等卡 → 当前低优 Lease 持有者收到 preempting，checkpoint 后释放（训练以退出码 3 结束，
                  Airflow 重试即续训）；未在等卡 → 训练进程申请 Lease 时带 allow_preempt
```

- GPU Lease 的抢占**只在有已批准申请时发生**（`acquire(allow_preempt=…)`），FR-TEN-07（1h 1 次、累计 3 次）审批也不能突破；
- 实现：`biopulse_core/preemption.py`、`lease.py::preempt_for`、`job_worker/worker.py::_pause`、`biopulse_ml/train/runner.py`。

### 14.3 资源视图

`GET /v1/admin/resources`（前端「资源与调度」）汇总：

| 数据 | 来源 | 开启方式 |
| :--- | :--- | :--- |
| GPU 利用率 / 显存 / 温度 / 功耗 | DCGM exporter（Prometheus） | `PROM_URL` |
| 每个 Pod 的 GPU 分配（含 HAMi gpumem / gpucores、是否独占、设备 UUID） | K8s API | `GPU_K8S_SOURCE=1` + ClusterRole `biopulse-gpu-viewer`（已在 `10-ocsr-api.yaml`） |
| 节点 CPU/内存/Pod、Pod 状态、命名空间、ResourceQuota、metrics-server 使用量 | K8s API | `K8S_CLUSTER_SOURCE=1` + ClusterRole `biopulse-resource-viewer`（已在 `10-ocsr-api.yaml`） |
| GPU Lease 持有者与排队 | PG `gpu_leases` / `gpu_lease_waiters` | 默认 |
| 批处理槽位、按优先级 / 租户的运行与排队、等待时长 | PG `jobs` | 默认 |
| 在线并发 | 当前 API 实例 | 默认（集群级看 Prometheus `ocsr_inflight_requests`） |

数据源互不影响：任一不可用时页面显示告警，其余照常。

### 14.4 升级已有库

```bash
PG_DSN=postgresql://... alembic upgrade head      # 29731b668760：jobs/quotas 新列 + preemption_requests
```

## 15. 前端：工作台与运维控制台（v0.3，SPEC §17.7 C-23）

| 入口 | 角色 | 路由 |
| :--- | :--- | :--- |
| 生物工程师 · 工作台 | viewer / annotator / ml-engineer | `/home` `/new` `/jobs` `/jobs/:id` `/trainings/:id` `/queue` `/review/:id` `/models` `/datasets` `/taskspecs` |
| 管理员 · 运维控制台 | admin / sre | `/admin` `/admin/resources` `/admin/approvals` `/admin/services` `/admin/tenants` |

- 登录后 admin / sre 落到 `/admin`，其他人落到 `/home`；同时拥有两类角色的人在右上角用户菜单里切换。菜单隐藏只是展示，后端仍按 RBAC 校验。
- **训练模板**：在 TaskSpec 里加 `training.templates`（见 `tasks/cifar10-classification.yaml`），「新建任务 → 训练」就能直接选模板；没有模板的能力需在「高级设置」里填配置路径。`configUri` 必须是训练容器能读到的路径（本地相对路径或 `s3://`）。
- **平台总览的 SLO**：配了 `PROM_URL` 时查询 Prometheus（最近 5 分钟，按模型下钻）；没配时显示本 API 实例启动以来的累计值，页面会标出数据源。目标值：错误率 ≤ 0.5%、P99 ≤ 900 ms（SPEC §1.6）。
- **MLflow 链接**：构建前端时设 `VITE_MLFLOW_URL=https://mlflow.example`，训练详情里的实验记录会变成可点击链接。
- **配额**：`租户与配额` 页修改后本实例立即生效，其他 ocsr-api 实例在配额缓存 TTL 内收敛。


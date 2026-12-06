# 实现总览（v0.1）

> 架构图：[`biopulse-architecture.drawio`](biopulse-architecture.drawio)（用 draw.io / diagrams.net 打开；
> 第 1 页总体架构，第 2 页"数据 → 训练 → 发布 → 推理 → 反馈"流程与发布状态机）。

> 规格：[`SPEC.md`](../../SPEC.md)。本文描述**已实现的代码**如何对应规格、怎么跑、还差什么。

## 1. 代码地图（SPEC §2.6）

```
packages/
  biopulse-core/        配置、ID、错误码、日志、表结构(§7.2/§17.3)、Redis、事件总线、对象存储、路由、GPU Lease、审计
  biopulse-tasks/       TaskSpec 模型、6 个插件协议 + ServingPipeline、注册表、门禁表达式、按组切分、数据门禁、
                        内置插件：ocsr / image_classification
  biopulse-chem-ops/    训练/在线共用预处理（PIL BOX≈INTER_AREA）、RDKit 分析、隔离进程池（FR-SERVE-07）
services/
  ocsr-api/             鉴权/RBAC/租户、限流配额、幂等、两级缓存、路由缓存、编排、异步任务、上传、复核、反馈、发布代理
  release-controller/   发布状态机(§9.2) + DB 租约、制品打包/签名/校验、门禁收集、Triton saga、路由 CAS、guardrail
  job-worker/           PDF 拆页 → 逐页低优推理 → 聚合 JSONL → HMAC webhook；HardExampleMiner（MVP 替代 Flink）
ml/                     训练 CLI（data-gate/train/evaluate/export）、recipe（linear_softmax CPU 可跑；ocsr_swin torch）、
                        门禁 G1–G5、配对 bootstrap 发布判定、训练运行器（Lease/SIGTERM/续训）、复现 manifest、追踪
pipelines/
  src/biopulse_pipelines/dataset/   数据集构建阶段（ingest→render→crop→dedupe→split→validate→pack→publish）
                                    + 执行引擎（LocalEngine / SparkEngine，同一份阶段代码）
  src/biopulse_pipelines/airflow_tasks.py   DAG 业务逻辑（可单测，不依赖 airflow）
  spark/jobs/build_dataset.py       spark-submit 入口
  airflow/dags/                     build_dataset（SparkSubmit）、train_to_serve（K8s Pod / 本地执行器）
deploy/                 Dockerfile、Triton 模型仓库种子、K8s（命名空间/配额/优先级/服务/NetworkPolicy/Kyverno）
web/                    Vite + React + AntD 工作台（工作台/任务/复核/队列/TaskSpec/发布/用量）
tasks/                  TaskSpec（ocsr、pathology-classification）
```

## 2. 关键流程

### 2.1 同步识别（SPEC §10.1）

```
POST /v1/ocr/structure 或 /v1/tasks/{task}/infer
 → 鉴权（JWT/API Key，X-Tenant 交叉校验） → 令牌桶限流（Redis Lua，失败退化本地桶）
 → 幂等检查 → 负缓存 → 路由（内存，pub/sub + 5s 轮询；crc32(doc_id)%100<weight 选臂）
 → 准入/降级（并发上限 128/32；≥70% 降 beam；批流量 ≥90% 转异步；熔断 503）
 → L1/L2 缓存（key 含 triton 版本 + preprocess hash）
 → 插件 ServingPipeline：detector → crop → encoder(批) → decoder(批 beam) → RDKit 进程池
 → 响应（X-Model-Version / X-Cache / X-Elapsed-Ms / X-Degraded）
 → 旁路：预测事件（非阻塞发布器）、待复核原图异步落 bronze
```

总 deadline 2.8s、Triton 单次 ≤ 1.8s；超时 504，不返回半成品（FR-API-05）。

### 2.2 训练 → 发布（SPEC §9）

```
训练产物目录（导出模型 + parity + perf + eval）
 → POST /v1/releases（training_run_id 幂等）
 → REQUESTED → PACKAGING（拷贝、校验布局、manifest v3、签名、上传 models 桶）
 → PACKAGED（提交门禁 Job）→ GATING（收集 G1..G5，报告必须绑定 manifest hash）
 → GATED（显存预算 + 2GB）→ LOADING（部署前再验签/验 hash → 同步仓库 → 三模型 saga load）
 → LOADED（≥200 次 warmup，P99 ≤ 0.8×SLO）→ WARMING（首版直接成为 stable；否则写 canary）
 → CANARY（按 TaskSpec.steps 阶梯推进；guardrail 连续 3 窗违规自动回滚）
 → PROMOTING → SUCCEEDED   /   ROLLING_BACK → ROLLED_BACK（只写 Redis，≤10s）
```

崩溃恢复：所有 step 幂等；租约 60s 过期后其他副本接管（测试覆盖"LOADING 中崩溃不重复 load"）。

### 2.3 数据集 → 训练 → 发布（Spark + Airflow，一条龙）

```
POST /v1/datasets ──► Airflow build_dataset（dag_run_id = ds-{version}，幂等）
   spark_build：spark-submit pipelines/spark/jobs/build_dataset.py（SparkEngine，AQE，FR-DATA-06）
     ingest（bronze，sha256 幂等）→ render（silver-pages，(sha,dpi,ver) 幂等）→ crop（silver-items + 质量/pHash）
     → dedupe（pHash LSH 分桶）→ split（groupKey ∪ leakageKeys 连通分量，三重零交集由构造保证）
     → validate（SPEC §7.6 硬/软门禁 + PSI）──硬门禁失败：退出码 1，不发布（FR-DATA-13）
     → pack（WebDataset 分片，gold-datasets）→ publish（manifest + 门禁报告绑定 sha + datasets/items 入库；
       可选 Iceberg 追加 + tag）
   verify_dataset → [train_after] 触发 train_to_serve
POST /v1/training-jobs ──► Airflow train_to_serve（dag_run_id = training_job_id，幂等；GET 时同步状态）
   validate_conf → data_gate（manifest/报告校验，FR-DATA-14）→ train（GPU Lease，checkpoint 续训）
   → evaluate（切片 + bootstrap CI + champion 对比）→ export（ONNX/TorchScript + parity + perf；上传 mlflow 桶）
   → request_release（POST /v1/releases，training_run_id 幂等）──► 2.2 发布状态机
   DAG 成功/失败回调写回 training_jobs
```

本地（无 Spark/Airflow/GPU）：同一套阶段代码用 LocalEngine 跑，训练用 `linear_softmax`（numpy → ONNX），
控制器用 `LocalOnnxModelServer`、API 用 `INFERENCE_BACKEND=onnx-local` —— `tests/test_data_to_serve_e2e.py`
就是这样把整条链路真实跑通的。docker compose `--profile pipelines` 提供 Airflow + Spark local[*]。

### 2.4 异步任务 + 反馈闭环

```
PDF → 预签名直传 → complete（内容寻址入 bronze）→ POST /v1/jobs（幂等）
 → job-worker 领取（SKIP LOCKED + 租约）→ 渲染页（silver-pages）→ 逐页 batch 推理（GPU 令牌信号量）
 → job_pages 记账（断点续跑）→ 单页 3 次失败进 DLQ、任务 partial → 结果 JSONL（gold-predictions）
 → webhook（HMAC，3 次指数退避）
预测事件 → HardExampleMiner → predictions 表 + review_items（低置信/非法/1% 审计，选样分数）
 → /queue 领取 → /review 键盘复核 → POST /v1/feedback（按 TaskSpec label schema 校验，labels 版本留痕）
 → biopulse.feedback.v1
```

## 3. 运行

```bash
# 测试（单元 + 服务 + 端到端；约 30s，无需外部依赖）
make venv && make test

# 单进程开发 API（SQLite + 内存 Redis + MOCK 推理）
make dev-api               # http://localhost:8080/docs
make web-dev               # http://localhost:5173 （开发登录）

# 全栈（PG/Redis/Redpanda/MinIO + 三个服务 + web；MOCK 推理）
make up
# GPU 节点再加 Triton：docker compose --profile gpu up -d
```

本地走一遍发布：`make demo-artifact` 生成可过门禁的训练产物，然后
`POST /v1/releases {"training_run_id": "...", "task": "ocsr", "semantic_version": "1.0.0", "source_uri": ".data/train-out/demo", ...}`。

## 4. 已知差距（诚实清单）

| 项 | 现状 | 下一步 |
| :--- | :--- | :--- |
| Spark 引擎 | `SparkEngine` 已在 `local[8]` 跑过 CIFAR-10 60k（21.6s）；spark-submit / K8s 集群模式未验证 | 真机：`docker compose --profile pipelines` 或集群跑 build_dataset |
| Iceberg | `SparkEngine.snapshot` 追加写 + tag 已写，未验证；本地引擎用 item 集合哈希派生快照号 | 配置 Iceberg catalog（REST/Hive/JDBC）后验证 |
| Airflow | 两个 DAG 已写；静态校验（引用的模块/作业文件真实存在）+ 任务库单测 + API 触发/状态同步测试。**未在 Airflow 里跑过**（DagBag 测试在装了 airflow 时自动启用） | 真机加载 DAG、跑一次 build_dataset → train_to_serve |
| 无标注页面检测（Ray Data + Triton） | 只定义了 `Detector` 协议；有标注数据直接用标注框 | E2.3 |
| OCSR 训练 recipe（Swin-B） | `ocsr_swin` 已写（AMP/累积/分层 lr/续训/导出 ONNX+TorchScript），**未实测**；缺 atom/bond/坐标辅助损失 | 3090 上训练；数据管线补分子图标注 |
| 分类 recipe | `linear_softmax` 是全链路基线；**`resnet18` 已在 CIFAR-10 60k 上真实训练/导出/门禁/推理**；ConvNeXt/ViT 未实现 | 按 recipe 协议新增 ConvNeXt/ViT |
| G3 性能门禁 | linear recipe 写本地 CPU 估算；生产应由 Gate Job 在目标 GPU 上用 perf_analyzer 覆盖 | K8sJobGateRunner 接 perf_analyzer |
| Triton gRPC 后端、Kafka、S3、cosign | 代码已写，未在真实组件上验证 | 按 `bootstrap/README.md` 落地后跑 smoke |
| 真机 P0（DEVELOPMENT §1.3） | 门禁执行器（file/subprocess/k8s）、控制器与 Triton 共享模型仓库、HAMi 独占、Triton 自定义镜像、Alembic 基线、Web K8s 清单、Airflow 身份 overlay **已补齐**；单测 + `kubectl kustomize` 通过 | 按 DEVELOPMENT §10 的 Gate 逐项真机验收 |
| OIDC + PKCE | 前后端代码已写，未对接真实 IdP | 接 Keycloak/Authentik |
| OpenTelemetry span、Grafana 看板、告警规则 | 只有 Prometheus 指标与 `traceparent` 透传 | E9.1 |
| Ketcher 结构编辑器 | 复核页用 SMILES 输入 + RDKit.js 实时校验/预览 | 引入 `ketcher-react` |
| API 响应模型 | 多数端点返回 dict；前端用 `api/views.ts` 补类型 | 补 Pydantic `response_model` |
| `outbox` 表（§9.3 P1 触发器） | 表已建，未接入（P0 触发器：DAG 直接 POST /v1/releases 已实现） | Controller 轮询 outbox |

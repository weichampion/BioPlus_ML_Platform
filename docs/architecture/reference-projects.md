# 参考的开源项目与借鉴点

> 本文说明 BioPulse 实现中借鉴了哪些 GitHub 上成熟项目的设计，以及**为什么只借鉴模式、不直接引入**。
> 规格仍以 [`SPEC.md`](../../SPEC.md) 为准；这里只解释"怎么实现"的来源。

## 总览

| 领域 | 参考项目 | 借鉴的模式 | 在本仓库的落点 |
| :--- | :--- | :--- | :--- |
| 灰度发布 | [argoproj/argo-rollouts](https://github.com/argoproj/argo-rollouts) | canary `steps`（setWeight + pause）、AnalysisRun 连续失败阈值自动 abort | `TaskSpec.release.steps/stepMinutes`；`release_controller/guardrail.py`；`machine.py::_on_canary` |
| 模型服务编排 | [kserve/kserve](https://github.com/kserve/kserve) | `canaryTrafficPercent`、storage-initializer 把制品拉到本地卷、保留上一修订用于回滚 | `release_controller/sync.py`（制品 → Triton 仓库）；路由中的 `previous` |
| 推理运行时 | [triton-inference-server/server](https://github.com/triton-inference-server/server)、[python_backend](https://github.com/triton-inference-server/python_backend)、[perf_analyzer](https://github.com/triton-inference-server/perf_analyzer) | 数字版本目录、`explicit` 模型控制、`version_policy latest{3}`、dynamic batching 优先级队列、Python backend 批量解码、perf_analyzer CSV | `deploy/triton/model_repository/*`；`model_server.py`；G3 门禁 `biopulse_ml/gates` |
| 控制器 | [kubernetes-sigs/controller-runtime](https://github.com/kubernetes-sigs/controller-runtime) | 对账循环（reconcile）+ 租约（leader election lease）+ 幂等 step | `machine.py::Reconciler.tick` + `store.py::claim/renew`（DB 租约，FR-REL-02） |
| 补偿事务 | Saga 模式（如 [temporalio/samples-python](https://github.com/temporalio/samples-python) 的 saga 示例） | 正向步骤失败 → 反序补偿 | `model_server.py::load_group`（FR-REL-03） |
| 实验 / 注册 | [mlflow/mlflow](https://github.com/mlflow/mlflow) | run 命名、模型 alias（champion/challenger）、只存元数据 | `biopulse_ml/train/repro.py`（`{git_sha[:7]}-{config_hash}`） |
| 流水线抽象 | [kubeflow/pipelines](https://github.com/kubeflow/pipelines)、[flyteorg/flyte](https://github.com/flyteorg/flyte)、[zenml-io/zenml](https://github.com/zenml-io/zenml) | 类型化步骤 + 产物血缘；Flyte 按输入 hash 缓存；ZenML "stack" 端口/适配器 | 制品 manifest 血缘（§9.1）；`ObjectStore/EventBus/ModelServer/GateRunner` 端口 + 本地/生产两套适配器 |
| PG 任务队列 | [procrastinate-org/procrastinate](https://github.com/procrastinate-org/procrastinate)、[riverqueue/river](https://github.com/riverqueue/river) | `FOR UPDATE SKIP LOCKED` 领取 + 租约过期接管；PG 为真相源，消息只做唤醒 | `job_worker/worker.py::claim`；`biopulse.job.created` 只用于唤醒 |
| 幂等写接口 | Stripe API 的 Idempotency-Key 语义（公开文档） | 同 key 同请求回放、同 key 异请求 409、进行中 409、可重试错误释放 key | `ocsr_api/idempotency.py` |
| Webhook 签名 | Stripe / GitHub webhook 签名约定 | `t=<ts>,v1=<hmac>` 防篡改防重放 | `job_worker/webhook.py`（FR-API-02） |
| 标注 / 复核 | [HumanSignal/label-studio](https://github.com/HumanSignal/label-studio) | 任务领取与锁超时、快捷键驱动的标注流、标注版本留痕 | `routers/review.py`（30min 领取 TTL）；`web/src/pages/Review.tsx`（J/K/A/E/R/Enter） |
| API 工程 | [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | FastAPI 应用工厂、依赖注入、OpenAPI → 前端类型 | `ocsr_api/app.py`；`scripts/export_openapi.py` |
| 前端类型 | [openapi-ts/openapi-typescript](https://github.com/openapi-ts/openapi-typescript)（含 openapi-fetch） | 从 OpenAPI 生成 TS 类型 + 中间件注入头 | `web/src/api/schema.d.ts`（生成）、`web/src/api/client.ts`（FR-WEB-07） |
| 分子渲染 / 编辑 | [rdkit/rdkit-js](https://github.com/rdkit/rdkit-js)、[epam/ketcher](https://github.com/epam/ketcher) | 浏览器端 WASM 校验与 SVG 渲染，与后端 RDKit 同源 | `web/src/components/Molecule.tsx`（FR-WEB-05）；Ketcher 见路线图 |
| OCSR 模型 | [thomas0809/MolScribe](https://github.com/thomas0809/MolScribe)、[Kohulan/DECIMER-Image_Transformer](https://github.com/Kohulan/DECIMER-Image_Transformer) | Swin 编码器 + 自回归解码；原子/键辅助损失（SPEC §8.3 recipe 的来源） | 训练 recipe 尚未实现，`OcsrExporter` 约定 encoder→ONNX、decoder→TorchScript |
| 数据契约 | [unionai-oss/pandera](https://github.com/unionai-oss/pandera) | 结构 / 取值校验与统计检查分离 | `biopulse_tasks/datagates.py`（无依赖实现同一组规则） |
| 多租户调度 | [kubernetes-sigs/kueue](https://github.com/kubernetes-sigs/kueue)、[Project-HAMi/HAMi](https://github.com/Project-HAMi/HAMi)、[kyverno/kyverno](https://github.com/kyverno/kyverno) | 队列/配额（ADR-09 暂缓 Kueue，改 GPU Lease）；HAMi 仅 dev 切片；Kyverno 准入 | `biopulse_core/lease.py`；`deploy/k8s/base/30-kyverno-policies.yaml` |

## 为什么不直接引入这些系统

- **Argo Rollouts / KServe**：两者都以"多副本 Pod 之间分流"为前提。我们只有 **1 张推理卡 + 1 个 Triton 进程**，
  stable/canary 是同一个 Triton 里的两个模型版本，分流只能在 API 层按 `crc32(doc_id)` 做（SPEC §9.7）。
  所以复用的是 *steps + analysis + 自动回滚* 的语义，而不是它们的控制面。
- **Temporal / Argo Workflows** 做发布状态机：引入一个新的有状态组件，收益小于成本；
  发布只有十几个状态，PG 表 + 租约 + CAS 迁移足够，并且审计天然落在同一个库（FR-REL-09）。
- **Celery / RQ** 做异步任务：任务状态必须以 PG 为准且可断点续跑（FR-JOB-01），
  `SKIP LOCKED` 领取比"消息即任务"更容易保证不丢不重。
- **Label Studio** 作为复核前端：复核页需要与 TaskSpec 渲染器、RDKit 校验、反馈事件深度绑定，
  而且业务用户 3 次点击内完成（FR-WEB-01）；借鉴交互，不嵌入整个系统。
- **Kueue / Volcano**：SPEC ADR-09 已决定 2 卡阶段用 GPU Lease + PriorityClass；Kueue 只管 Job/JobSet。

## 端口 / 适配器一览（本地 ↔ 生产）

| 端口 | 本地 / 测试 | 生产 |
| :--- | :--- | :--- |
| 数据库 | SQLite | PostgreSQL（`psycopg`） |
| Redis | `fakeredis://`（同进程共享） | Redis 7 |
| 事件总线 | Redis Streams / 内存 | Redpanda（Kafka 协议） |
| 对象存储 | 本地目录 + HMAC 预签名 | MinIO（S3 预签名） |
| 推理后端 | `MockBackend`（插件提供确定性输出） | Triton gRPC（单 channel 复用） |
| 模型服务管理 | `FakeModelServer`（可注入故障） | Triton Repository API |
| 门禁执行 | 子进程 `python -m biopulse_ml.gates` | K8s Job（`K8sJobGateRunner`） |
| 制品签名 | HMAC | cosign |
| SLI 源 | `StaticSli` | Prometheus |

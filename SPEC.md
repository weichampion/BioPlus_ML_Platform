# BioPulse Platform — Development Specification

| 项 | 值 |
| :--- | :--- |
| 文档状态 | **Canonical / 唯一开发规格** |
| 版本 | 1.0 |
| 适用对象 | 后端、前端、ML、平台/SRE、测试 |
| 实现依据 | **只以本文件为准** |
| 代码骨架 | `reference/`（仅示例，非规格） |
| 历史分析 | `docs/background/`（**不要作为实现依据**） |

> **开发约定**
> 1. 本文用 `MUST / SHOULD / MAY` 表示强制、建议、可选。
> 2. 需求 ID 不可复用；实现、测试、PR 必须引用 ID。
> 3. 与本文冲突的旧文档、口头结论、代码注释，一律以本文为准。
> 4. `reference/` 中的代码是骨架，允许与本文不一致；以本文的契约与状态机为准。

---

## 目录

| 章节 | 内容 |
| :--- | :--- |
| 1 | 产品定义、角色、任务类型、SLO |
| 2 | 总体架构、服务清单、技术栈、ADR |
| 3 | 多任务抽象（TaskSpec + 插件） |
| 4 | 前端产品（页面、组件、权限） |
| 5 | 公共 API 契约 |
| 6 | 后端服务实现 |
| 7 | 数据平台 |
| 8 | 训练平台 |
| 9 | 模型发布管道 |
| 10 | 在线推理 |
| 11 | 多租户、资源切割、抢占 |
| 12 | 可观测性 |
| 13 | 可靠性与容灾 |
| 14 | 安全与合规 |
| 15 | 成本 |
| 16 | 交付计划与验收 |
| 17 | 附录（API/TaskSpec/DB/Triton/仓库） |

---

# 1. 产品定义

## 1.1 一句话

**BioPulse 是一个 API-first 的多任务 ML 平台**：业务用户只做「上传 → 看结果 → 复核 → 导出」；ML 工程师只做「建任务 → 准备数据 → 训练 → 评估 → 发布 → 灰度」；平台负责数据管线、训练编排、制品、门禁、在线推理、观测、配额与回滚。

**MUST NOT** 让业务用户接触 Kubernetes、GPU、Triton、MinIO 等基础设施概念。
**MUST** 让 ML 工程师看到版本、指标、门禁、灰度、失败原因、配额与成本。

## 1.2 角色与权限

| 角色 | 主要界面 | 能做什么 | 不能做什么 |
| :--- | :--- | :--- | :--- |
| 业务用户（化学家/医生） | Web 工作台 | 上传、查看、复核、导出、反馈 | 训练、发布、改配额 |
| ML 工程师 | Web + CLI/SDK | 建任务、跑训练、看指标、发起发布、回滚 | 改集群、改其他团队配额 |
| 平台 SRE | Web 控制台 + Grafana | 配额、队列、发布、故障、成本 | 改业务数据内容 |
| 平台管理员 | Admin | 租户、配额、密钥、策略 | 绕过门禁直接上线 |
| 服务账号 | API | 同步/异步推理、查询任务、提交反馈 | 训练/发布（除非显式授权） |

## 1.3 任务类型

| 任务 | 优先级 | 输入 | 输出 | 主指标 | 运行时 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| OCSR（分子结构识别） | P0 | 页面/裁剪图 | SMILES + InChIKey | InChIKey match、RDKit valid | ONNX Runtime（默认）/ TRT（性能模式）+ Python decoder |
| 图像分类 | P0 | 图像 | 类别 + 概率 | Macro-F1、Top-1、ECE | TRT / ONNX |
| 目标检测 | P1 | 图像 | bbox + 类别 | mAP50/95 | TRT + NMS |
| 图像分割 | P2 | 图像 | mask | mIoU / Dice | TRT |
| 向量检索 | P2 | 图像/文本 | embedding | Recall@K | ONNX / TRT |
| 表格/风控 | P2 | 特征 | 分数/概率 | AUC / PR | ONNX / XGBoost |

**FR-TASK-01**：平台 MUST 通过 `TaskSpec` 声明任务类型，而不是在代码里写 `if task == ...`。
**FR-TASK-02**：新增一个任务类型 MUST 只需要新增 `TaskSpec` + 插件实现 + 前端渲染器，不修改发布控制器。
**FR-TASK-03**：v1 MUST 支持 OCSR 与图像分类；其余任务类型接口预留，不要求首版实现。

## 1.4 核心用户旅程

### 旅程 A：业务用户（同步/异步识别）

```
上传图片/PDF → 创建任务 → 轮询/SSE 看进度 → 查看结果（bbox + 结构/标签）
→ 复核（接受/修正/拒绝）→ 导出 CSV/SDF → 反馈写回
```

**FR-PROD-01**：单图 MUST 支持同步返回；整份 PDF MUST 支持异步任务 + webhook。
**FR-PROD-02**：结果 MUST 包含模型版本、置信度、耗时、警告；低置信度 MUST 可进入复核队列。
**FR-PROD-03**：复核修改 MUST 产生 `feedback` 事件，进入训练数据闭环。

### 旅程 B：ML 工程师（训练到发布）

```
创建 TaskSpec → 选择/构建数据集 → 提交训练 → 看实验指标 → 通过门禁
→ 生成制品 → 注册模型 → shadow → canary → promote / rollback
```

**FR-PROD-04**：训练任务 MUST 可复现（manifest：数据快照 + git + 镜像 + 环境 + 种子 + 超参）。
**FR-PROD-05**：发布 MUST 是状态机，支持断点续跑、失败补偿、10 秒级回滚。
**FR-PROD-06**：发布 MUST NOT 依赖人工拷贝文件、改 YAML、重启 Triton。

### 旅程 C：平台 SRE

```
看配额/队列 → 处理排队/抢占 → 看发布状态 → 处理告警 → 回滚 → 复盘
```

**FR-PROD-07**：SRE MUST 能看到每个租户/任务的 GPU 使用、排队、抢占、失败与成本。

## 1.5 范围与非目标

**In scope（v1）**

- 多任务 TaskSpec 与插件机制；
- OCSR + 图像分类两条完整链路；
- 数据管线（批 + 流）、数据集版本、门禁；
- 训练编排、实验追踪、复现；
- 模型制品、发布状态机、Triton 热加载、canary/rollback；
- 在线推理 API（同步 + 异步）、缓存、限流、降级；
- Web 工作台（上传/结果/复核/队列/发布/配额）；
- 多租户配额、优先级、GPU Lease、抢占；
- 可观测、备份、安全基线。

**Out of scope（明确不做）**

| 不做 | 原因 |
| :--- | :--- |
| 完整 ELN / 实验记录系统 | 不是本产品价值 |
| 全功能化学绘图软件 | 用 Ketcher |
| 任意任务的通用 AutoML | 先做 3–5 类，避免失焦 |
| 移动端 App | 桌面为主 |
| 多集群 / 跨云 burst | 当前 2 节点，无需求 |
| 在线学习（实时梯度更新） | 风险高，只做准实时再训练 |
| 自研推理框架 | 用 Triton |

## 1.6 成功指标与 SLO

### 产品指标

| 指标 | 目标 |
| :--- | :--- |
| 业务用户一次任务完成率（上传→结果） | ≥ 99% |
| 复核后接受率（模型质量代理） | ≥ 90% |
| 低置信度回流到队列时延 | ≤ 5 min |
| 新模型从训练完成到 canary | ≤ 45 min（engine 缓存时 ≤ 15 min） |
| 回滚生效 | ≤ 10 s |
| 化学家单页处理时间 | 比人工基线降低 ≥ 50% |

### 平台 SLO（按月）

| SLI | 目标 | 测量点 |
| :--- | :--- | :--- |
| 非 5xx 请求占比 | ≥ 99.5% | Envoy |
| 单 crop 同步 P95 / P99 | ≤ 350ms / ≤ 900ms（ONNX）或 ≤ 800ms（TRT） | API histogram |
| 单页（含渲染 + 5 crop）P95 / P99 | ≤ 2.5s / ≤ 4.5s | API histogram |
| detector P99 | ≤ 12ms（ONNX）/ ≤ 10ms（TRT） | Triton |
| encoder P99 | ≤ 20ms（ONNX）/ ≤ 15ms（TRT） | Triton |
| decoder P99 | ≤ 45ms（batch ≤ 4，beam=3） | Triton |
| 单 crop 模型级 P99 | ≤ 100ms（ONNX）/ ≤ 80ms（TRT） | 三模型 span 之和 |
| 100 页 PDF 异步 P95 | ≤ 10min | job 表 |
| 交互排队 P95 | ≤ 30ms | API |
| 线上 RDKit 合法率 | ≥ 99.5% | 在线采样 |
| 人工复核一致率 | ≥ 96% | 每周 2k 盲评 |
| 冷启动（Triton 重启到 ready） | ≤ 90s | probe |

**NFR-PERF-01**：SLO 必须可在 Grafana 上按 `model_version`、`task_type`、`tenant` 下钻。
**NFR-PERF-02**：任何发布 MUST 在 SLO 上保留 20% 余量（实测 P99 ≤ 0.8 × SLO）。

---

# 2. 总体架构

## 2.1 三层模型

```
L1 用户旅程：Train → Publish → Infer → Monitor → Feedback
L2 平台能力：Data | Training | Release | Serving | Observability | Quota
L3 基础设施：K8s | GPU | HAMi | MinIO | PG | Redis | Redpanda
```

**架构约束**

- 业务用户只接触 L1；
- ML 工程师接触 L1 + L2；
- SRE 接触 L1 + L2 + L3；
- 在线请求 MUST NOT 经过 Airflow/Flink/Spark；
- 前端 MUST NOT 直连 Triton/MLflow；对象存储只允许预签名 URL。

## 2.2 服务拓扑

```
Browser ──► nginx (静态 web + /api) ──► Envoy ──► ocsr-api ──► Triton
                                                   │  │
                                                   │  ├─► Redis (缓存/路由/限流)
                                                   │  ├─► PostgreSQL (任务/租户/审计)
                                                   │  └─► Redpanda (事件)
                                                   ▼
                                            job-worker ──► MinIO
                                                   │
Airflow / Argo ──► 训练/数据 Job ──► MLflow + MinIO
                                                   │
Release Controller ──► Triton admin / Redis route / K8s sync Job
```

## 2.3 可部署单元

| 服务 | 技术 | 职责 | 扩缩 |
| :--- | :--- | :--- | :--- |
| `web` | Vite + React + TS | 工作台 | 静态/CDN |
| `gateway` | Envoy | TLS、限流、路由、超时 | 2 副本 |
| `ocsr-api` | FastAPI + Pydantic v2 | 鉴权、配额、幂等、缓存、编排、反馈 | 2–6 副本 |
| `job-worker` | Python + Redis/Redpanda | PDF 拆分、分页调用、聚合、webhook | 1–8 副本 |
| `release-controller` | FastAPI + PG | 发布状态机、Triton load、路由、回滚 | 1 副本（租约） |
| `triton` | Triton | detector/encoder/decoder/分类模型 | 1 副本/GPU |
| `airflow` | Airflow | 数据/训练阶段编排 | 1 scheduler + workers |
| `argo` | Argo Workflows | per-document fan-out（可选） | — |
| `mlflow` | MLflow | 实验/模型注册 | 1–2 副本 |
| 数据 | MinIO/PG/Redis/Redpanda/Iceberg | 存储/元数据/缓存/事件 | 单实例 + 备份 |

**FR-ARCH-01**：`release-controller` MUST 是唯一能调用 Triton Repository API 的角色。
**FR-ARCH-02**：`ocsr-api` MUST 无状态；会话/缓存放 Redis。
**FR-ARCH-03**：`job-worker` MUST 可水平扩，且受 GPU 队列令牌限制。

## 2.4 技术栈

| 层 | 选型 | 说明 |
| :--- | :--- | :--- |
| 前端 | Vite + React 18 + TypeScript + Ant Design 5 | 内部工作台，无 SSR |
| 服务端状态 | TanStack Query | job 轮询/缓存/重试 |
| 分子 | RDKit.js + Ketcher | 渲染/编辑 |
| API 客户端 | openapi-typescript + openapi-fetch | 契约生成 |
| API | FastAPI + Pydantic v2 | 异步、OpenAPI |
| 模型服务 | NVIDIA Triton | batching/版本/指标 |
| 编排 | Airflow + Argo | 阶段 + fan-out |
| 训练 | PyTorch + MLflow + Optuna | 标准组合 |
| 数据 | Spark + Flink + Ray Data | 批流 |
| 表 | Iceberg on MinIO | 快照/版本 |
| 元数据 | PostgreSQL | 任务/发布/租户/审计 |
| 缓存 | Redis | 结果/路由/限流 |
| 事件 | Redpanda | Kafka 兼容 |
| 认证 | Authentik / Keycloak | OIDC + RBAC |
| 观测 | Prometheus + Grafana + Loki + Tempo | — |
| 部署 | K8s + Helm/Kustomize + Argo CD | GitOps |
| 供应链 | Harbor + Trivy + cosign | 签名/扫描 |

## 2.5 关键决策（ADR）

| ID | 决策 | 备选 | 理由 |
| :--- | :--- | :--- | :--- |
| ADR-01 | Airflow 管阶段，Argo 管 fan-out，Flink 管事件 | 全 Airflow / Flyte | Airflow 不适合百万 task instance；Flyte 学习成本高 |
| ADR-02 | **只选 Triton** 作为在线模型执行层 | TorchServe / Ray Serve / TF Serving | 多后端、batching、优先级、版本、指标最完整；JD 的框架列表是"或"不是"且" |
| ADR-03 | Iceberg 作为表版本 | LakeFS / Delta | 快照 + tag 可当 dataset version |
| ADR-04 | Redpanda 作为事件总线 | Kafka / NATS | 运维轻，Kafka 协议兼容 |
| ADR-05 | 在线 GPU 整卡独占；离线 HAMi 切片 | MPS / 全 HAMi | 在线 P99 要求；HAMi 非硬件隔离 |
| ADR-06 | 分阶段调用 Triton，不用大 ensemble | ensemble / BLS | decoder 可跨请求批量；局部降级 |
| ADR-07 | decoder 用 Python backend + KV cache | TRT 全图 / ONNX step | 自回归 + beam 无法静态导出 |
| ADR-08 | 量化以 PTQ 为主，敏感层回退 FP16 | 全 INT8 / QAT | decoder 对量化敏感 |
| ADR-09 | 2 卡用 GPU Lease + PriorityClass | Kueue / Volcano | 1 张训练卡，队列系统收益 < 成本 |
| ADR-10 | API-first + 薄 Web | 全栈大后台 | 核心价值在模型/数据/发布，不在 CRUD |
| ADR-11 | TaskSpec + 插件 | if/else | 多任务可扩展，发布链路不变 |
| ADR-12 | 常规发布用 ONNX Runtime，TRT 走维护窗口 | 每次重建 TRT | 单卡无法同时服务与编译 |

### 2.5.1 模型服务框架选型：只选一个

JD 的原文是：

> Experience with model serving frameworks such as NVIDIA Triton Inference Server, TorchServe, Ray Serve, TensorFlow Serving, **or similar systems**.

这是**举例列表**，不是要求四个都会。正确策略是：**深入一个 + 能解释另外几个为什么不选**。

**BioPulse v1 决策：在线模型执行只用 Triton 一个运行时。**

| 框架 | 优势 | 短板 | 本项目结论 |
| :--- | :--- | :--- | :--- |
| **NVIDIA Triton** | 多后端（TRT/ONNX/PyTorch/Python/TF）、dynamic batching、priority levels、模型版本、显式 load/unload、ensemble/BLS、Prometheus 指标、共享内存 | 配置复杂；不做编排/扩缩；Python backend 需自己管批处理 | **选用（唯一在线运行时）** |
| TorchServe | PyTorch 原生、自定义 handler 简单、上手快 | 多框架/TRT 支持弱；batching/优先级/版本管理不如 Triton | 不选；仅作 PyTorch 快速验证备选 |
| Ray Serve | Python 组合能力强、自动扩缩、fractional GPU、适合多模型编排 | 每请求 Python 开销；批处理/优先级不如 Triton；引入第二套运行时 | 不选；仅允许离线批量推理使用 |
| TensorFlow Serving | TF 生态成熟、gRPC/版本稳定 | 只支持 TF；与 PyTorch/TRT 工作流不匹配 | 不选 |
| 自研 FastAPI + torch | 完全可控、依赖少 | 要自己实现 batching/队列/版本/指标/GPU 共享 | 只做 orchestrator，不做模型执行 |

**边界要求**

- **NFR-SERVE-01**：v1 在线热路径 MUST 只有一个模型执行运行时（Triton）；MUST NOT 同时跑 TorchServe/Ray Serve。
- **NFR-SERVE-02**：发布控制器、路由、制品契约 MUST 只依赖 `(triton_name, triton_version)`；不得依赖 Triton 特有 API 之外的框架概念，便于未来替换。
- **NFR-SERVE-03**：Ray Serve 如使用，MUST 只在离线批量推理；MUST NOT 出现在在线同步链路。
- **NFR-SERVE-04**：FastAPI 只做鉴权/缓存/编排/反馈，MUST NOT 承担模型执行与 GPU 批处理。

**Triton 不负责什么（必须由平台补）**

| 能力 | 由谁负责 |
| :--- | :--- |
| 自动扩缩 | KEDA/HPA（CPU 侧）+ 未来多 GPU 副本 |
| 请求编排 | `ocsr-api` |
| 多租户配额 | API/Redis + K8s ResourceQuota |
| 发布状态机 | `release-controller` |
| 灰度/回滚 | Redis route + Controller |
| 特征/数据 | 数据平台 |

**面试/评审话术**

> "JD 列了四个框架，但它是 'such as ... or similar'。我选 Triton 作为唯一在线运行时：它同时覆盖 TRT/ONNX/PyTorch/Python 四种后端，有 dynamic batching、优先级队列、模型版本和显式 load/unload，正好匹配我们的发布管道。TorchServe 更偏纯 PyTorch，TRT/多框架弱；Ray Serve 适合 Python 组合和离线批量，但在线每请求开销和调度不如 Triton；TF Serving 只覆盖 TF。我的编排用 FastAPI，模型执行只用 Triton，边界清晰。"

## 2.6 仓库结构

```
biopulse/
├── SPEC.md                      # 唯一开发规格（本文件）
├── services/
│   ├── ocsr-api/
│   ├── job-worker/
│   └── release-controller/
├── web/
│   ├── src/pages/{workspace,jobs,review,queue,admin}
│   ├── src/components/{molecule,bbox,classification}
│   └── src/api/                 # 生成代码
├── ml/
│   ├── train/
│   ├── export/
│   └── gates/
├── pipelines/
│   ├── airflow/dags/
│   ├── spark/jobs/
│   └── flink/jobs/
├── packages/
│   ├── biopulse-chem-ops/       # 训练/在线共用预处理
│   ├── biopulse-tasks/          # TaskSpec/插件协议
│   └── api-client/
├── deploy/
│   ├── helm/
│   └── k8s/
├── reference/                   # 骨架代码（非规格）
└── docs/background/             # 历史分析（非实现依据）
```

---

# 3. 多任务抽象（TaskSpec + 插件）

## 3.1 TaskSpec

**FR-TASK-04**：每个任务 MUST 有一份 `TaskSpec`，存储在 K8s CRD 或 PG；发布、训练、门禁、前端都从它读取。

```yaml
apiVersion: biopulse.ai/v1alpha1
kind: TaskSpec
metadata:
  name: ocsr
  namespace: bp-training-ocsr
spec:
  taskType: ocsr
  input:
    modality: image
    shape: [3, 384, 384]
    preprocess: biopulse.tasks.ocsr.preprocess:v1
  output:
    type: smiles
    canonicalize: true
    derive: [inchikey]
  data:
    split: scaffold
    groupKey: scaffold_hash
    leakageKeys: [inchikey, family_id]
  runtime:
    backend: onnx+python        # 常规发布零停机；TRT 作为性能模式（§9.6）
    precision: fp16
    maxBatch: 8
    tritonModels: [ocsr_detector, ocsr_encoder, ocsr_decoder]
  metrics:
    primary: inchikey_match
    slices: [scaffold_freq, source, quality, stereo]
    gates:
      - inchikey_match >= 0.96
      - rdkit_valid >= 0.995
      - p99_ms <= 80
  slo: {p99Ms: 80, minRps: 150}
  release:
    strategy: canary
    steps: [1, 5, 25, 100]
    guardrails: [error_rate, p99, rdkit_valid, drift]
  ui:
    renderer: molecule
    editor: ketcher
```

**字段说明**

| 字段 | 必填 | 说明 |
| :--- | :---: | :--- |
| `taskType` | ✅ | `ocsr` / `image_classification` / `object_detection` / `segmentation` / `embedding` / `tabular` |
| `input` | ✅ | 模态、shape、预处理插件版本 |
| `output` | ✅ | 输出类型、派生字段（如 InChIKey） |
| `data` | ✅ | 切分策略、分组键、泄漏键 |
| `runtime` | ✅ | 后端、精度、batch、Triton 模型名 |
| `metrics` | ✅ | 主指标、切片、门禁表达式 |
| `slo` | ✅ | P99、最小吞吐 |
| `release` | ✅ | 发布策略、阶段、guardrail |
| `ui` | ✅ | 结果渲染器、编辑器 |

## 3.2 插件协议

**FR-TASK-05**：以下六个接口 MUST 由 `packages/biopulse-tasks` 定义，任务实现只依赖协议。

```python
from typing import Protocol, Any
import pandas as pd

class DataBuilder(Protocol):
    def build(self, spec: dict, snapshot: int) -> tuple[pd.DataFrame, dict]: ...

class Evaluator(Protocol):
    def evaluate(self, predictions: list[dict], labels: list[dict]) -> dict: ...
    def slices(self) -> list[str]: ...

class Exporter(Protocol):
    def export(self, checkpoint: str, out_dir: str) -> dict: ...

class GateSuite(Protocol):
    def gates(self) -> list[str]: ...
    def run(self, artifact: str, golden: str) -> dict: ...

class Postprocessor(Protocol):
    def decode(self, raw: Any) -> dict: ...

class UIRenderer(Protocol):
    name: str
    def schema(self) -> dict: ...     # 前端动态表单/结果结构
```

## 3.3 任务矩阵

| 能力 | OCSR | 图像分类 | 目标检测 | 向量检索 |
| :--- | :--- | :--- | :--- | :--- |
| DataBuilder | PDF→裁剪→scaffold split | DICOM→resize→stratified group | COCO→split | 图文对→split |
| Evaluator | InChIKey/RDKit/Tanimoto | Top-1/Macro-F1/ECE | mAP | Recall@K |
| Exporter | encoder ONNX + decoder PT | 单 ONNX/TRT | ONNX + NMS | ONNX |
| GateSuite | 三层精度 + 性能 | ONNX 一致 + 性能 + 校准 | 精度 + 性能 | Recall + 性能 |
| Postprocessor | SMILES→RDKit→InChIKey | softmax→top-k | NMS→boxes | 归一化 |
| UIRenderer | 分子卡片 + Ketcher | 标签 + 概率 + 热力图 | bbox 叠加 | 相似结果 |

**共享**：TaskSpec、制品 manifest、发布控制器、Triton 运行、配额、观测、审计、认证。
**不共享**：预处理、后处理、指标、切分、门禁、UI 渲染。

## 3.4 新增任务类型的步骤

**FR-TASK-06**：新增任务类型 MUST 按以下顺序完成，缺一不可。

1. 写 `TaskSpec`（CRD 或 PG）；
2. 实现 `DataBuilder` + `Evaluator`；
3. 实现 `Exporter` + `GateSuite`；
4. 实现 `Postprocessor` + `UIRenderer`；
5. 注册到 `biopulse-tasks` 的 registry；
6. 准备 1 个 golden set（≥ 500 条）；
7. 跑通一次「训练 → 制品 → 门禁 → canary → 回滚」；
8. 更新前端页面（渲染器由 `TaskSpec.ui` 选择）。

**验收**：新增任务类型不改 `release-controller`、不改 `ocsr-api` 的路由代码、不改 Triton 部署清单。

---

# 4. 前端产品

## 4.1 页面地图

> 实现按 §17.7 C-23 分为「工作台」与「运维控制台」两个入口，路由以 C-23 为准。

| 路由 | 角色 | 功能 | 优先级 |
| :--- | :--- | :--- | :---: |
| `/login` | 全部 | OIDC 登录 | P0 |
| `/workspace` | 业务用户 | 上传单图/PDF、最近任务、配额提示 | P0 |
| `/jobs` | 业务用户 | 任务列表、状态筛选、批量操作 | P0 |
| `/jobs/{id}` | 业务用户 | 页面列表、分子/标签列表、进度、导出 | P0 |
| `/review/{item_id}` | 业务用户/标注员 | 单条复核：原图 vs 模型、编辑、接受/修正/拒绝 | P0 |
| `/queue` | 标注员/ML | 低置信度/非法/漂移队列，领取与筛选 | P0 |
| `/tasks` | ML 工程师 | TaskSpec 列表、创建、版本 | P1 |
| `/datasets` | ML 工程师 | 数据集版本、门禁报告、样本浏览 | P1 |
| `/experiments` | ML 工程师 | MLflow run 列表（嵌入/外链）、对比 | P1 |
| `/models` | ML 工程师 | 已注册模型、版本、alias、指标 | P1 |
| `/releases` | ML/SRE | 发布列表、状态、灰度权重、回滚 | P1 |
| `/admin/usage` | 管理员/SRE | 配额、GPU-H、成本、排队 | P1 |
| `/admin/tenants` | 管理员 | 租户、配额、API Key | P2 |
| `/admin/settings` | 管理员 | Webhook、保留策略、审计 | P2 |

**FR-WEB-01**：业务用户 MUST 在 3 次点击内完成"上传 → 看结果"。
**FR-WEB-02**：复核页 MUST 支持键盘操作（J/K 切换、A 接受、E 编辑、R 拒绝、Enter 保存）。
**FR-WEB-03**：结果页 MUST 显示模型版本、置信度、耗时、警告；不得显示 K8s/GPU 细节。
**FR-WEB-04**：发布页 MUST 显示版本、门禁报告、canary 权重、回滚按钮、审计记录。

## 4.2 关键组件

| 组件 | 职责 | 技术要求 |
| :--- | :--- | :--- |
| `UploadDropzone` | 拖拽/选择/粘贴上传 | 预签名 URL 直传 MinIO；大文件分片；进度 |
| `JobProgress` | SSE/轮询进度 | 断线重连、失败重试、取消 |
| `PageViewer` | 页面缩放/平移 | canvas 渲染；bbox 高亮；坐标归一化 |
| `MoleculeCard` | 结构渲染 | RDKit.js WASM；SMILES/InChIKey；valid 标记 |
| `MoleculeEditor` | 结构编辑 | Ketcher；实时校验；与原结构 diff |
| `ClassificationResult` | 标签/概率 | 概率条、Top-K、热力图（可选） |
| `ReviewQueue` | 队列 | 筛选、批量领取、键盘流、双盲标记 |
| `ReleasePanel` | 发布 | 状态时间线、门禁报告、权重滑块、回滚确认 |
| `QuotaBanner` | 配额 | 剩余额度、限流提示、升级引导 |

**FR-WEB-05**：分子渲染 MUST 与后端 RDKit 版本一致（同一 WASM 版本），避免"前端合法、后端非法"。
**FR-WEB-06**：所有破坏性操作（回滚、删除、吊销 Key）MUST 二次确认并写审计。

## 4.3 API 客户端与契约

**FR-WEB-07**：前端 MUST 从 OpenAPI 生成类型，不允许手写重复类型。

```bash
npx openapi-typescript services/ocsr-api/openapi.yaml -o packages/api-client/schema.d.ts
npm run typecheck
```

- 请求封装：`openapi-fetch`，统一注入 `Authorization`、`Idempotency-Key`、`traceparent`；
- 错误处理：按 `code` 映射 UI 文案，不直接展示后端 message；
- 上传：先 `POST /v1/uploads/presign` 拿 URL，再直传，最后 `POST /v1/uploads/{id}/complete`。

## 4.4 权限与租户

- OIDC claim：`sub`、`tenant`、`roles`；前端只做展示，**后端强制校验**；
- 租户切换器仅在多租户账号下显示；
- 管理员页面按 `role` 隐藏路由；
- 所有 API 调用带 `X-Tenant`（或从 token 解析），后端交叉校验。

## 4.5 前端验收

| ID | 验收 |
| :--- | :--- |
| AC-WEB-01 | 上传 1 张图，3 秒内看到进度，完成后看到 bbox + SMILES/标签 |
| AC-WEB-02 | 复核 20 条，全部可键盘操作，刷新后状态不丢 |
| AC-WEB-03 | 断网 10 秒恢复，任务进度继续，不重复提交 |
| AC-WEB-04 | 发布页能把 canary 从 5% 调到 100%，再回滚，全程无 kubectl |
| AC-WEB-05 | 配额用尽时显示明确提示与 `Retry-After`，不是白屏 |

---

# 5. 公共 API 契约

## 5.1 原则

| 原则 | 要求 |
| :--- | :--- |
| 版本 | URL `/v1`；破坏性变更升 `/v2`，并行 6 个月 |
| 幂等 | 写接口支持 `Idempotency-Key`，24h 去重 |
| 错误 | 统一 `{code, message, request_id, retryable, details}` |
| 分页 | `limit` + `cursor`，不用 offset |
| 超时 | 同步 3s（网关）→ 2.8s（API）→ 1.8s（Triton） |
| 追踪 | 透传 `traceparent`，响应带 `X-Request-Id` |
| 版本 | 响应带 `X-Model-Version`、`X-Cache` |

## 5.2 端点

| 方法 | 路径 | 说明 | 认证 |
| :--- | :--- | :--- | :--- |
| POST | `/v1/ocr/structure` | 同步识别单图 | Bearer |
| POST | `/v1/jobs` | 创建 PDF 异步任务 | Bearer |
| GET | `/v1/jobs/{id}` | 查询任务 | Bearer |
| DELETE | `/v1/jobs/{id}` | 取消 | Bearer |
| GET | `/v1/jobs/{id}/results` | 下载 JSONL | Bearer |
| POST | `/v1/feedback` | 人工修正 | Bearer |
| GET | `/v1/models` | 当前模型/权重 | Bearer |
| POST | `/v1/uploads/presign` | 预签名上传 | Bearer |
| POST | `/v1/uploads/{id}/complete` | 完成上传 | Bearer |
| POST | `/v1/tasks` | 创建 TaskSpec | ML 角色 |
| POST | `/v1/training-jobs` | 提交训练 | ML 角色 |
| GET | `/v1/training-jobs/{id}` | 训练状态 | ML 角色 |
| POST | `/v1/releases` | 创建发布 | ML 角色 |
| GET | `/v1/releases/{id}` | 发布状态 | ML 角色 |
| POST | `/v1/releases/{id}/promote` | 转正 | ML 角色 |
| POST | `/v1/releases/{id}/rollback` | 回滚 | ML/SRE |
| GET | `/v1/usage` | 配额/用量 | 管理员 |
| POST | `/v1/tasks/{task}/infer` | 任意 TaskSpec 的单图同步推理（§17.7 C-01） | Bearer |
| GET | `/v1/jobs/{id}/events` | 任务进度 SSE（§17.7 C-02） | Bearer |
| GET | `/v1/review/items` | 复核队列筛选（FR-DATA-16，§17.7 C-03） | 标注员/ML |
| POST | `/v1/review/items/claim` | 批量领取（§17.7 C-03） | 标注员/ML |
| GET | `/v1/review/items/{item_id}` | 单条复核详情（§17.7 C-03） | 标注员/ML |
| POST | `/v1/releases/{id}/weight` | 设置 canary 权重（AC-WEB-04，§17.7 C-04） | ML/SRE |
| POST | `/v1/admin/tenants` `/v1/admin/api-keys` | 租户与服务账号（§17.7 C-05） | 管理员 |
| GET | `/healthz` `/readyz` | 探针 | 无 |

## 5.3 同步识别

```http
POST /v1/ocr/structure
Authorization: Bearer <token>
Idempotency-Key: 7f3c...
X-Request-Priority: interactive
Content-Type: multipart/form-data
```

```json
{
  "request_id": "01HQ...",
  "task_type": "ocsr",
  "model": {"name": "ocsr", "version": "1.7.3"},
  "cached": false,
  "results": [
    {
      "item_id": "it-01...",
      "smiles": "CC(=O)Oc1ccccc1C(=O)O",
      "smiles_canonical": "CC(=O)Oc1ccccc1C(=O)O",
      "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
      "confidence": 0.973,
      "valid": true,
      "bbox": [0.12, 0.33, 0.48, 0.61],
      "warnings": []
    }
  ],
  "timings_ms": {"queue": 3, "decode": 7, "detect": 6, "encode": 4, "decode_seq": 31, "post": 4, "total": 61}
}
```

## 5.4 异步任务

```
POST   /v1/jobs           → 202 {job_id, status, poll_url}
GET    /v1/jobs/{id}      → {status, progress, results_url, error}
DELETE /v1/jobs/{id}      → 202
POST   /v1/webhooks       → 注册回调（HMAC 签名）
```

**FR-API-01**：异步任务 MUST 支持幂等创建（同 `Idempotency-Key` 返回同 job）。
**FR-API-02**：webhook MUST 带 HMAC 签名、重试 3 次、指数退避。
**FR-API-03**：结果 MUST 可下载为 JSONL/CSV/SDF（按任务类型）。

## 5.5 错误码

| HTTP | code | 可重试 |
| :---: | :--- | :---: |
| 400 | `invalid_image` | 否 |
| 413 | `payload_too_large` | 否 |
| 422 | `image_too_small` | 否 |
| 429 | `rate_limited` | 是 |
| 503 | `model_unavailable` | 是 |
| 504 | `inference_timeout` | 是 |
| 409 | `conflict` | 否 |
| 500 | `internal_error` | 视情况 |

## 5.6 限流与配额

| 维度 | 默认 |
| :--- | :--- |
| 每租户交互 RPS | 20（突发 40） |
| 每租户批任务 RPS | 5 |
| 单图大小 | ≤ 20MB / ≤ 40MP |
| 单 PDF | ≤ 200MB / ≤ 1000 页 |
| 日页数 | 按租户配额 |
| 响应头 | `X-RateLimit-*`、`Retry-After` |

---

# 6. 后端服务实现

## 6.1 `ocsr-api`

**模块**

| 模块 | 职责 |
| :--- | :--- |
| `auth` | OIDC/JWT 校验、tenant 注入、RBAC |
| `quota` | Redis 令牌桶、日配额 |
| `idempotency` | Redis key → response 缓存 24h |
| `cache` | L1 LRU + L2 Redis；key 含 model_version |
| `orchestrator` | 调 Triton detector/encoder/decoder，组装结果 |
| `jobs` | 创建/查询异步任务，写 PG + Redpanda |
| `feedback` | 写 `feedback` 事件 |
| `uploads` | 预签名 URL |
| `admin` | 模型、发布、用量（仅 ML/SRE） |

**FR-API-04**：`ocsr-api` MUST 无状态；任何实例重启不影响进行中的异步任务（任务在 PG/Redpanda）。
**FR-API-05**：单请求 MUST 有总 deadline；任一阶段超时返回 `inference_timeout`，不返回半成品。
**FR-API-06**：Triton 调用 MUST 复用 gRPC channel，禁止每请求建连。

## 6.2 `job-worker`

- 消费 `ocsr.job.created`；
- 拆分 PDF（PyMuPDF）→ 逐页调用内部接口（低优先级）；
- 聚合成 JSONL → MinIO；
- 更新 PG 状态；
- 失败重试 3 次 → DLQ + 通知；
- 受 `MAX_INFLIGHT_PAGES` 与 GPU Lease/队列令牌限制。

**FR-JOB-01**：任务 MUST 可断点续跑（已处理页不重复）。
**FR-JOB-02**：单页失败 MUST 不阻塞整份任务；结果标记 `partial`。
**FR-JOB-03**：任务取消 MUST 在 5s 内停止调度新页。

## 6.3 `release-controller`

**状态机**

```
REQUESTED → PACKAGING → PACKAGED → GATING → GATED
→ LOADING → LOADED → WARMING → CANARY
→ PROMOTING → SUCCEEDED
   └→ ROLLING_BACK → ROLLED_BACK
任意失败 → FAILED / GATE_FAILED / LOAD_FAILED / WARMUP_FAILED
```

**FR-REL-01**：每个 step MUST 幂等；重复执行不产生副作用。
**FR-REL-02**：发布 MUST 有租约（`locked_until`），崩溃后 60s 内可被接管。
**FR-REL-03**：Triton load 失败 MUST 反序卸载已加载模型，线上 stable 不变。
**FR-REL-04**：回滚 MUST 只切路由，不重建 engine、不重启 Pod。
**FR-REL-05**：发布 MUST 可 dry-run（只 load/warmup，不切流）。

**实现约束**

- 只允许 `release-controller` 调 Triton Repository API；
- 只允许它写 Redis `route:*`；
- 所有变更写 `release_events` 审计；
- 单副本 + DB 租约；未来多副本用 K8s Lease。

## 6.4 认证与租户

- OIDC Authorization Code + PKCE（Web）；
- API Key / JWT（服务账号）；
- tenant 从 token claim 或 `X-Tenant` 解析，后端 MUST 交叉校验；
- RBAC：`viewer` / `annotator` / `ml-engineer` / `admin` / `sre`；
- 所有查询 MUST 带 tenant 过滤，禁止跨租户。

## 6.5 错误与重试

| 场景 | 策略 |
| :--- | :--- |
| 客户端 429/503 | 指数退避 + jitter，最多 3 次 |
| 推理超时 | 不自动重试，返回 504 |
| gRPC UNAVAILABLE | 1 次快速重连 |
| 数据库死锁 | 重试 2 次 |
| 队列满 | 429 + `Retry-After`，批请求转异步 |

---

# 7. 数据平台

## 7.1 存储分层

| 桶 | 内容 | 生命周期 |
| :--- | :--- | :--- |
| `bronze` | 原始 PDF/图像/上传 | 永久（合规） |
| `silver-pages` | 渲染页 | 30–180 天（可重生成） |
| `silver-items` | 裁剪图/切片/样本 | 永久（被数据集引用） |
| `gold-datasets` | WebDataset/TFRecord + manifest | 永久（对象锁） |
| `gold-predictions` | 预测 JSONL | 1 年 |
| `models` | 制品 + engine | 永久（保留 20 版） |
| `mlflow` | 实验 artifact | 1 年 |
| `backups` | PG/etcd/MinIO | 90 天 |

**FR-DATA-01**：所有对象 MUST 内容寻址（sha256）或带 manifest hash；禁止同名覆盖。
**FR-DATA-02**：`gold-datasets` MUST 开启对象锁（WORM），数据集版本不可变。

## 7.2 数据模型（任务无关）

```sql
-- 数据集
CREATE TABLE datasets (
  dataset_id      TEXT PRIMARY KEY,
  task_type       TEXT NOT NULL,
  task_spec       TEXT NOT NULL,
  version         TEXT NOT NULL,
  iceberg_snapshot BIGINT NOT NULL,
  split_version   TEXT NOT NULL,
  manifest_uri    TEXT NOT NULL,
  stats_json      JSONB NOT NULL,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (task_type, version)
);

-- 样本
CREATE TABLE items (
  item_id         TEXT PRIMARY KEY,
  dataset_id      TEXT NOT NULL,
  source_uri      TEXT NOT NULL,
  source_sha256   TEXT NOT NULL,
  group_key       TEXT,              -- scaffold_hash / slide_id / patient_id
  split           TEXT NOT NULL,     -- train/val/test
  meta            JSONB NOT NULL DEFAULT '{}',
  status          TEXT NOT NULL DEFAULT 'ok'
);

-- 标签
CREATE TABLE labels (
  item_id         TEXT NOT NULL,
  label_version   INT NOT NULL,
  payload         JSONB NOT NULL,    -- SMILES / class / boxes / mask
  source          TEXT NOT NULL,     -- human/model/rule/imported
  confidence      DOUBLE PRECISION,
  review_status   TEXT NOT NULL,
  annotator_id    TEXT,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (item_id, label_version)
);

-- 预测（在线回流）
CREATE TABLE predictions (
  prediction_id   TEXT PRIMARY KEY,
  item_id         TEXT,
  task_type       TEXT NOT NULL,
  model_name      TEXT NOT NULL,
  model_version   TEXT NOT NULL,
  payload         JSONB NOT NULL,
  confidence      DOUBLE PRECISION,
  latency_ms      INT,
  trace_id        TEXT,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

**FR-DATA-03**：`items.group_key` MUST 由 TaskSpec 的 `data.groupKey` 决定；切分 MUST 按 group 整组分配。
**FR-DATA-04**：`labels.payload` 的 JSON Schema MUST 由 TaskSpec 定义，写入前校验。

## 7.3 批处理管线

| 阶段 | 实现 | 幂等键 | 输出 |
| :--- | :--- | :--- | :--- |
| ingest | Python/PyMuPDF | `source_sha256` | `datasets/items` + bronze |
| render | Spark mapPartitions | `(sha256, dpi, render_ver)` | silver-pages |
| layout | 轻量分类模型/规则 | `(page_id, model_ver)` | page_type |
| detect | Ray Data + Triton | `(page_id, detector_ver)` | bbox |
| crop | Spark/Ray | `(page_id, bbox, margin)` | silver-items |
| dedupe | Spark + phash/InChIKey | `phash` | 唯一集 |
| split | Spark + TaskSpec | `split_version` | train/val/test |
| validate | Pandera + 统计 | `dataset_version` | gate report |
| pack | Ray Data | `(shard_id, content_hash)` | WebDataset/TFRecord |
| publish | Python | `dataset_version` | Iceberg tag + manifest |

**FR-DATA-05**：批处理 MUST 支持增量：命中幂等键的阶段直接跳过。
**FR-DATA-06**：Spark MUST 开启 AQE、动态分区裁剪；单 executor 内存 2–4GB，防 OOM。
**FR-DATA-07**：百万级 fan-out MUST 用 Argo Workflows 或 Ray，不用 Airflow task 实例。

## 7.4 流处理

**事件（Protobuf + Schema Registry，兼容性 BACKWARD）**

| Topic | 分区 | 保留 | Key | 生产者 |
| :--- | :---: | :--- | :--- | :--- |
| `biopulse.prediction.v1` | 12 | 7d | item_id | API |
| `biopulse.feedback.v1` | 6 | 30d | item_id | 标注/复核 |
| `biopulse.job.created` | 6 | 7d | job_id | API |
| `biopulse.exposure.v1` | 6 | 30d | experiment_id | API |
| `biopulse.drift.v1` | 3 | 30d | window | Flink |
| `biopulse.dlq.v1` | 3 | 14d | 原 key | 所有作业 |

**Flink 作业**

| 作业 | 逻辑 | 输出 |
| :--- | :--- | :--- |
| `HardExampleMiner` | 低置信度/非法/人工修正 → 去重 | PG `labeling_queue` |
| `FeedbackJoiner` | feedback ⋈ prediction | labels + Iceberg |
| `DriftStats` | 1h 窗口 t-digest / 直方图 | Redis + drift topic |
| `MetricAggregator` | 1min 聚合 | PG 物化表 → Grafana |
| `LakeSink` | 预测流 → Iceberg | gold-predictions |

**FR-DATA-08**：Flink MUST 开启 checkpoint（60s）与 RocksDB 增量；sink 采用 at-least-once + 幂等 upsert（`event_id` 唯一）。
**FR-DATA-09**：迟到 > 5min 的事件 MUST 进 DLQ，不静默丢弃。
**FR-DATA-10**：背压 MUST 有监控（`backPressuredTimeMsPerSecond`）与告警。

## 7.5 数据集版本与血缘

**数据集版本 = TaskSpec + Iceberg snapshot + split_version + 过滤条件 + 代码/镜像。**

```yaml
dataset_version: ocsr-v1.3
task_type: ocsr
iceberg_snapshot: 8421337
split_version: scaffold-v2
filters:
  min_laplacian_var: 80
  min_side_px: 48
  max_phash_hamming: 6
counts: {train: 150000, val: 15000, test: 15000}
hashes:
  item_set_sha256: "..."
  label_map_sha256: "..."
  manifest_sha256: "..."
pipeline: {git_sha: "...", image_digest: "sha256:..."}
```

**FR-DATA-11**：给定 `model_version` MUST 能反查：数据版本 → 发版快照 → 样本 ID → 来源文档。
**FR-DATA-12**：给定 `dataset_version` MUST 能反查被哪些模型/发布使用。

## 7.6 数据门禁

**通用硬门禁（所有任务）**

| 规则 | 阈值 |
| :--- | :--- |
| Schema 完整 | 100% |
| item_id 唯一 | 100% |
| 每 split 样本数 | ≥ 1,000 |
| train/val/test group 交集 | 0 |
| 重复率（按 TaskSpec 定义） | ≤ 1% |
| 标签冲突率 | ≤ 0.5% |

**任务特定门禁（插件）**

| 任务 | 规则 |
| :--- | :--- |
| OCSR | RDKit 合法率 ≥ 99.5%；InChIKey 可生成 ≥ 99.5%；scaffold/family 零交集 |
| 分类 | 每类样本 ≥ 200；类别分布 PSI ≤ 0.15；患者/切片零交集 |
| 检测 | 每类 bbox ≥ 500；小目标占比 ≤ 阈值；图像零交集 |
| 检索 | 正样本对 ≥ 10k；query/gallery 零交集 |

**FR-DATA-13**：硬门禁失败 MUST 阻断数据集发布；软门禁 MUST 告警 + 隔离，不阻断。
**FR-DATA-14**：门禁报告 MUST 绑定 `manifest_sha256`，防止复用旧报告。

## 7.7 标注与主动学习

**队列来源**

1. 低置信度（< TaskSpec 阈值）；
2. 非法输出/校验失败；
3. 人工修正；
4. 漂移检测（新来源/新版式）；
5. 主动学习选样；
6. 审计随机抽样 1%。

**选样分数**

```
score = 0.5 * uncertainty + 0.3 * diversity + 0.2 * novelty
```

**质量控制**

- 双盲复核 10%，Cohen's κ ≥ 0.85；
- 冲突进入 adjudication；
- 标注员月度校准（200 条黄金样本，错误率 > 5% 复训）；
- 所有修改留痕（谁/何时/原值/新值）。

**FR-DATA-15**：复核修正 MUST 在 5 分钟内进入 `feedback` 流。
**FR-DATA-16**：标注队列 MUST 可按任务类型、置信度、来源、状态筛选。

## 7.8 保留与 GC

| 数据 | 保留 |
| :--- | :--- |
| 原始 PDF/图像 | 永久（合规） |
| 渲染页 | 30 天热 + 可重生成 |
| 裁剪图 | 被数据集引用则永久，否则 30 天 |
| 预测日志 | 1 年 |
| trace | 7 天 |
| 标注审计 | 3 年 |

**FR-DATA-17**：GC MUST 做引用计数，禁止删除被任何 `dataset_version` 引用的对象。

---

# 8. 训练平台

## 8.1 训练任务契约

```json
{
  "training_job_id": "tj-01HQ...",
  "task_type": "ocsr",
  "task_spec_version": "v3",
  "dataset_version": "ocsr-v1.3",
  "config_uri": "s3://biopulse/configs/ocsr/swinb_384.yaml",
  "base_model": null,
  "priority": "training-full",
  "auto_release": true,
  "requested_by": "user:alice"
}
```

**输出（必须）**

- MLflow run（metrics/params/artifacts）；
- checkpoint（MinIO，含 optimizer/scheduler/rng）；
- `repro_manifest.yaml`；
- 评估报告（切片/置信区间）；
- 导出制品（ONNX/PT）；缺失则 Builder 补。

**FR-TRAIN-01**：训练 MUST 可从最新 checkpoint 恢复；SIGTERM 后 60s 内保存。
**FR-TRAIN-02**：训练 MUST 记录完整复现 manifest（见 8.5）。
**FR-TRAIN-03**：训练 MUST NOT 直接写生产模型仓库；只能写 MLflow/artifacts。

## 8.2 工作流

```
提交 → 数据门禁 → 训练 → 评估 → 导出 → 注册 → 发布（可选自动）
```

- 编排：Airflow DAG（阶段）+ K8s Job/JobSet；
- 资源：3090 整卡，Lease 互斥；
- 失败：重试 2 次，指数退避；OOM 降 batch/开 checkpointing。

## 8.3 OCSR Recipe（v1）

| 项 | 值 |
| :--- | :--- |
| 模型 | Swin-B 384² + 6 层 decoder（d=512） |
| 数据 | 150k/15k/15k，scaffold + family 切分 |
| batch | 32 + 梯度累积 2（等效 64） |
| AMP | 3090 bf16；2080Ti fp16 + GradScaler |
| 优化器 | AdamW，encoder 2e-5 / decoder 3e-4，wd 0.05 |
| 调度 | cosine + 5% warmup，40 epoch，early stop 6 |
| 损失 | CE（label smoothing 0.1）+ atom/bond BCE + coord SmoothL1 |
| 显存 | checkpointing 下 ~18.7GB |
| 吞吐 | 80–150 img/s（需实测） |
| 时间 | 18–24 GPU-H |

## 8.4 图像分类 Recipe（v1）

| 项 | 值 |
| :--- | :--- |
| 模型 | ConvNeXt-T / ViT-B/16（224²） |
| 数据 | 按类别分层 + 患者/切片 group 切分 |
| batch | 64 |
| AMP | bf16 / fp16 |
| 优化器 | AdamW，lr 1e-4，wd 0.05 |
| 调度 | cosine，30 epoch |
| 损失 | CE + label smoothing 0.1 |
| 指标 | Macro-F1、Top-1、ECE、混淆矩阵 |
| 门禁 | macro_f1 ≥ 0.90，ECE ≤ 0.05 |

> 分类任务的具体基线由数据决定；上表是默认起点，不是承诺值。

## 8.5 实验与复现

**MLflow 组织**

- Experiment：`{task_type}/{model_family}`；
- Run：`{git_sha[:7]}-{config_hash}`；
- 指标：train/val loss、主指标、切片、吞吐、显存；
- Artifacts：config、preprocess、vocab、dataset_manifest、eval_report、predictions。

**复现 manifest**

```yaml
run_id: ...
code: {git_sha: ..., git_dirty: false, image_digest: "sha256:..."}
data: {dataset_version: ..., iceberg_snapshot: ..., split_version: ..., manifest_sha256: ...}
preprocess: {package: biopulse-chem-ops, version: 1.4.2, sha256: ...}
env: {cuda: "12.2", driver: "535.161", cudnn: "8.9.2", nccl: "2.20.5",
      torch: "2.3.1", tensorrt: "8.6.1", triton: "24.05"}
hardware: {gpu: RTX3090, count: 1}
seed: 42
determinism: best_effort
hyperparams: {...}
```

**FR-TRAIN-04**：同 manifest 重跑 eval，主指标差异 MUST ≤ 0.2pp；重跑训练 ≤ 0.5pp。
**FR-TRAIN-05**：MLflow 只存元数据；禁止把 MLflow 当运行时依赖。

## 8.6 评估协议

| 层 | 指标 | 用途 |
| :--- | :--- | :--- |
| token | token accuracy | 训练监控（OCSR） |
| 序列 | exact match | 严格指标 |
| 分子 | InChIKey match | 主指标 |
| 结构 | Tanimoto | 近失分析 |
| 合法 | RDKit valid | 上线硬门禁 |
| 分类 | Macro-F1 / Top-1 | 主指标 |
| 校准 | ECE | 置信度/路由 |
| 性能 | P99 / 吞吐 | 上线门禁 |

**FR-TRAIN-06**：评估 MUST 输出切片（骨架/来源/质量/类别/设备等）。
**FR-TRAIN-07**：模型对比 MUST 用配对 bootstrap 95% CI，不用单点阈值。
**FR-TRAIN-08**：发布门槛 MUST 为"CI 下界 > -0.5pp 且点估计 > +0.3pp"（非劣 + 有提升）。

## 8.7 再训练

| 触发 | 条件 |
| :--- | :--- |
| 新增标注 | ≥ 5,000 条 |
| 漂移 | PSI > 0.2 持续 7 天 |
| 质量下降 | 线上主指标下降 ≥ 0.5pp |
| 周期 | 每 4 周 |

**策略**：新数据 100% + 旧数据 replay 30%；分层学习率；蒸馏 champion；回归门禁（旧测试集下降 ≤ 0.5pp）。

---

# 9. 模型发布管道

## 9.1 制品契约

```
models/{task_type}/{model}/{semantic_version}/
├── manifest.yaml
├── model_card.md
├── preprocess.yaml
├── postprocess.yaml
├── tokenizer/vocab.json          # 如适用
├── {stage}/model.onnx
├── {stage}/model.pt              # 如适用
├── {stage}/arch/sm_75/model_fp16.plan
├── {stage}/arch/sm_86/model_fp16.plan
└── gates/{layer}.json
```

**`manifest.yaml`**

```yaml
schema_version: 3
release_id: rel-...
task_type: ocsr
model: ocsr
semantic_version: 1.7.3
models:
  - stage: detector
    triton_name: ocsr_detector
    triton_version: 2026120501
    files: [{path: detector/arch/sm_75/model_fp16.plan, sha256: "..."}]
  - stage: encoder
    triton_name: ocsr_encoder
    triton_version: 2026120501
  - stage: decoder
    triton_name: ocsr_decoder
    triton_version: 2026120501
training: {run_id: ..., mlflow_run_id: ..., dataset_version: ...}
env: {cuda: "12.2", tensorrt: "8.6.1", triton: "24.05", torch: "2.3.1"}
preprocess: {package: biopulse-chem-ops, version: 1.4.2, sha256: ...}
resources:
  gpu_mem_mb: {detector: 1400, encoder: 2100, decoder: 3200}
  load_seconds: {detector: 8, encoder: 12, decoder: 35}
signature: "cosign:..."
```

**FR-REL-06**：Triton 版本 MUST 是单调递增整数；语义版本仅用于人读/MLflow。
**FR-REL-07**：manifest MUST 记录每个文件 sha256；部署前 MUST 校验。
**FR-REL-08**：制品 MUST 签名（cosign），未签名/校验失败 MUST 拒绝加载。

## 9.2 发布状态机

```
REQUESTED → PACKAGING → PACKAGED → GATING → GATED
→ LOADING → LOADED → WARMING → CANARY
→ PROMOTING → SUCCEEDED
   └→ ROLLING_BACK → ROLLED_BACK
失败终态：REJECTED / GATE_FAILED / LOAD_FAILED / WARMUP_FAILED / FAILED
```

| 状态 | 动作 | 成功 → | 超时 |
| :--- | :--- | :--- | :--- |
| REQUESTED | 校验 run/指标/数据集 | PACKAGING | 2min |
| PACKAGING | Builder Job → manifest | PACKAGED | 30min |
| PACKAGED | 提交 Gate Job | GATING | 2min |
| GATING | 汇总 GateReport | GATED / GATE_FAILED | 30min |
| GATED | 注册 MLflow + 显存预算 | LOADING | 5min |
| LOADING | sync → load saga → ready | LOADED / LOAD_FAILED | 5min |
| LOADED | warmup | WARMING / WARMUP_FAILED | 5min |
| WARMING | 写 route canary | CANARY | 2min |
| CANARY | guardrail | PROMOTING / ROLLING_BACK | 按阶梯 |
| PROMOTING | stable=canary | SUCCEEDED | 2min |
| ROLLING_BACK | stable=previous | ROLLED_BACK | 1min |

**FR-REL-09**：状态机 MUST 持久化在 PG；每个 step 有 `release_steps` 记录。
**FR-REL-10**：发布 MUST 支持 dry-run（不切流）。
**FR-REL-11**：任何失败 MUST NOT 改变 stable 路由。

## 9.3 触发器

| 方式 | 说明 | 优先级 |
| :--- | :--- | :--- |
| Airflow 回调 | 训练 DAG 最后 `POST /v1/releases` | P0 |
| Outbox 表 | 训练与 metrics 同事务写，Controller 轮询 | P1 |
| 事件总线 | K8s Job watcher / Argo Events | P2 |

**FR-REL-12**：`training_run_id` MUST 作为发布幂等键；重复事件不产生第二个 release。

## 9.4 门禁

| 层 | 检查 | 阈值 |
| :--- | :--- | :--- |
| G1 ONNX vs PyTorch | 余弦/max_abs/输出一致 | ≥ 0.9995 / ≤ 1e-4 / 100% |
| G2 运行时一致性 | runtime=trt：TRT vs ONNX；runtime=onnx：ORT vs ONNX | exact ≥ 99.5%，InChIKey ≥ 99.0%，valid ≥ 99.7% |
| G3 性能 | P99/吞吐/显存 | P99 ≤ 100ms（ONNX）/ ≤ 80ms（TRT）；≥ 150/s；≤ 18GB |
| G4 质量/切片 | 各切片下降 | ≤ 1pp |
| G5 分类专用 | Macro-F1/ECE | ≥ 0.90 / ≤ 0.05 |

**FR-REL-13**：GateReport MUST 绑定 manifest hash；不匹配即失败。
**FR-REL-14**：门禁 MUST 在独立 Job 跑，不得占用线上 Triton Pod。

## 9.5 Triton 版本与热加载

**硬约束**

1. 版本目录必须是数字；
2. `config.pbtxt` 是模型级，不随版本变化；
3. `version_policy` MUST 为 `latest { num_versions: 3 }`（stable/canary/previous），不能 `specific`；
4. 签名/网络结构变化 → 新 `triton_name`，不是新版本；
5. 模型仓库 MUST 挂共享 PVC（不是 emptyDir），sync Job 与 Triton 同节点；
6. initContainer 只在仓库为空时灌种子，不能每次覆盖。

**加载顺序（saga）**

```
detector → encoder → decoder
任一失败：反序 unload 已加载版本 → 线上 stable 不变
```

**FR-REL-15**：load 前 MUST 做显存预算（`models.gpu_mem_mb` + 2GB 余量）。
**FR-REL-16**：load 后 MUST 等 `/ready`（≤ 120s），再 warmup。
**FR-REL-17**：warmup MUST 用 ≥ 200 条 golden，校验输出与 P99。
**FR-REL-18**：旧版本 MUST 保留 ≥ 24h，保证 10s 回滚。

## 9.6 单卡 TRT 约束

**事实**：2080 Ti 被 Triton 整卡占用，K8s 不会把同一 GPU 分给编译 Job。

**决策**：

- 常规发布：用 **ONNX Runtime CUDA**，热加载、零停机；先压测确认 P99 ≤ 100ms（ONNX 模式 SLO）；
- TRT 大版本：维护窗口 10–15min（drain → compile → reload → canary）；
- 长期：增加第二张同型号 2080 Ti 专用于构建/canary。

**FR-REL-19**：发布 MUST 声明 `runtime: onnx|trt`；UI 显示当前运行时。
**FR-REL-20**：TRT 发布 MUST 在发布日历里预留维护窗口。

## 9.7 路由与回滚

```json
{
  "model": "ocsr",
  "generation": 42,
  "stable": {"release_id": "rel-A", "models": [{"stage": "encoder", "name": "ocsr_encoder", "version": 2026120501}]},
  "canary": {"release_id": "rel-B", "models": [...]},
  "canary_weight": 5
}
```

- 分流：`crc32(doc_id) % 100 < weight`；
- 写入：Redis Lua CAS + `PUBLISH`；orchestrator 订阅 + 5s 轮询；
- promote：`stable=canary`，`canary=null`，`weight=0`；
- rollback：未 promote → `weight=0`；已 promote → `stable=previous`；
- 缓存 key MUST 含 `triton_version`。

**FR-REL-21**：切换前后 MUST 校验三个模型全部 ready；任一不 ready 不得切流。
**FR-REL-22**：回滚 MUST ≤ 10s（只写 Redis）；超时视为事故。

## 9.8 发布失败矩阵

| 失败 | 补偿 | 线上影响 |
| :--- | :--- | :--- |
| Builder 失败 | FAILED，保留日志 | 无 |
| 单架构 engine 失败 | 不发布（不允许单架构） | 无 |
| G1/G2/G3/G4 失败 | GATE_FAILED | 无 |
| 显存不足 | 不 load | 无 |
| load 第 2 个模型失败 | 卸载已 load | 无 |
| warmup 不一致 | 卸载新版本 | 无 |
| canary 指标恶化 | weight=0 | 5% 请求短暂 |
| Controller 崩溃 | 租约接管、幂等续跑 | 无 |
| 回滚时旧版本已卸载 | 先 load 再切（40–90s） | 降级 |

## 9.9 发布验收

| ID | 验收 |
| :--- | :--- |
| AC-REL-01 | 训练完成 → canary 全自动，0 人工步骤 |
| AC-REL-02 | 发布期间 0 个 5xx（ONNX 运行时） |
| AC-REL-03 | 坏模型注入 → GATE_FAILED，stable 不变 |
| AC-REL-04 | canary 恶化 → 10s 内自动回滚 |
| AC-REL-05 | Controller 在 LOADING 被杀 → 60s 内恢复且不重复 load |
| AC-REL-06 | 同一训练 run 重复触发 → 只有一个 release |

---

# 10. 在线推理

## 10.1 请求路径

```
Client → Envoy → ocsr-api → (cache) → queue/admission
  → Triton detector → crop → Triton encoder → Triton decoder
  → postprocess (RDKit / softmax) → response
```

**FR-SERVE-01**：同步路径 MUST NOT 落对象存储、不调 Airflow/Flink、不写 PG（预测日志异步）。
**FR-SERVE-02**：异步路径 MUST 落对象存储 + PG 任务状态，并支持断点续跑。

## 10.2 Triton 配置

| 模型 | 后端 | max_batch | queue delay | 精度 | 说明 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `ocsr_detector` | ONNX / TRT | 8 | 1ms | FP16/INT8 | 页面级 |
| `ocsr_encoder` | ONNX / TRT | 16 | 2ms | FP16 | crop 级 |
| `ocsr_decoder` | Python | 8 | 3ms | FP16 | 自回归，批量收益最大 |
| `pathology_vit` | ONNX / TRT | 32 | 5ms | FP16 | 低优先/夜间 |

**FR-SERVE-03**：decoder MUST 在 Python backend 内做跨请求批量解码（KV cache + beam）。
**FR-SERVE-04**：交互与批处理 MUST 使用 Triton `priority_levels=2`；低优队列满 MUST `REJECT`，不得无限排队。
**FR-SERVE-05**：模型配置 MUST 开启 `strict_model_config`；禁止运行时改 config。

## 10.3 预处理/后处理一致性

| 环节 | 要求 |
| :--- | :--- |
| 解码 | 训练/在线同一实现；GPU 解码与 CPU 参考差 ≤ 2/255 |
| 色彩 | 显式 RGB，禁用 ICC 自动转换 |
| 缩放 | 同一插值（`INTER_AREA`），参数写入 `preprocess.yaml` |
| 归一化 | mean/std 固定在 manifest |
| 分词 | vocab hash 校验，不匹配拒绝加载 |
| 后处理 | RDKit/softmax 版本钉死；RDKit 进程池隔离 |

**FR-SERVE-06**：CI MUST 有离线/在线一致性测试：同一 golden 输入，输出 exact ≥ 99.5%。
**FR-SERVE-07**：RDKit MUST 在独立进程池执行，超时 50ms，崩溃不影响主进程。

## 10.4 缓存、准入、降级

| 层 | 键 | TTL |
| :--- | :--- | :--- |
| L1 进程内 | `sha256(image)+model_version` | 10min |
| L2 Redis | 同上 + `preprocess_hash` | 7d |
| 负缓存 | 非法图片 hash | 1h |
| RDKit | smiles→inchikey | 1d |

**FR-SERVE-08**：缓存 key MUST 含 `model_version`；灰度/回滚不得脏读。
**FR-SERVE-09**：API MUST 有并发上限（交互 128 / 批 32）、请求体上限（20MB/40MP）。
**FR-SERVE-10**：超时预算 MUST 逐级递减（网关 3s → API 2.8s → Triton 1.8s）。
**FR-SERVE-11**：降级 MUST 分四级：L1 降 beam / L2 换 INT8 / L3 转异步 / L4 503；每次降级打点并在响应头标记。

## 10.5 容量模型

**基础服务时间（2080 Ti，FP16，batch 8，TRT 模式）【估算，需实测】**

| 阶段 | 时间 |
| :--- | :---: |
| detector（每页 1024²） | 8ms |
| encoder（每 crop） | 1.5ms |
| decoder（每 crop，beam=3） | 3.1ms |
| 后处理（RDKit） | 3–8ms |
| 预处理（解码+裁剪） | 5–10ms |

> ONNX Runtime 模式约为上表的 1.2–1.6×；容量计算用 1.4× 作为保守值。SLO 也按运行时区分（见 §1.6）。

**公式**

```
pages_per_sec_peak = daily_pages / 86400 * peak_factor
gpu_seconds_per_page = detector + n_crops * (encoder + decoder)
required_gpu = pages_per_sec_peak * gpu_seconds_per_page / target_utilization
```

**15 万页/天、峰值 3×、60% 利用率 → 0.27 GPU（TRT）/ ≈ 0.38 GPU（ONNX 1.4×）。**
结论：GPU 不是瓶颈；CPU（PDF 渲染/RDKit/解码）与编排才是。扩容先加 CPU，日页数到 100 万再考虑第二张推理卡。

**FR-SERVE-12**：上线前 MUST 用 `perf_analyzer` 分别测 ONNX 与 TRT 两种运行时，出 batch 1/4/8 的 P50/P90/P99 与吞吐曲线。
**FR-SERVE-13**：压测 MUST 覆盖 peak × 1.5、混合负载（交互 + 批）、4h soak。

## 10.6 多任务与多模型

- 每个 TaskSpec 有独立 `tritonModels`、队列、SLO；
- 病理/分类模型与 OCSR 共享 Triton，但 MUST 独立 priority/instance；
- 模型加载前 MUST 校验显存预算；
- 低优模型（病理）SHOULD 按时间窗 load/unload。

**FR-SERVE-14**：单个模型 OOM MUST 不影响其他模型；Triton 崩溃 MUST 在 90s 内恢复。
**FR-SERVE-15**：每个任务类型 MUST 有独立 dashboard 与告警。

---

# 11. 多租户、资源切割、抢占

## 11.1 命名空间与配额

| Namespace | 用途 | GPU | CPU/Mem | Priority |
| :--- | :--- | :--- | :--- | :--- |
| `bp-online` | Triton/API/Redis | 1 整卡 | 8 / 24Gi | `online-critical` |
| `bp-orchestration` | Airflow/Argo/MLflow/Controller | 0 | 16 / 32Gi | `platform` |
| `bp-data` | Spark/Flink/Ray | 0 | 24 / 64Gi | `batch` |
| `bp-training-ocsr` | OCSR 训练 | 1（排队） | 24 / 64Gi | `training-full` |
| `bp-training-path` | 病理训练 | 1（排队） | 16 / 48Gi | `training-full` |
| `bp-dev` | Notebook/调试 | HAMi 12Gi/60% | 8 / 16Gi | `dev` |
| `bp-observability` | 监控 | 0 | 8 / 24Gi | `platform` |

**FR-TEN-01**：每个 namespace MUST 有 ResourceQuota + LimitRange。
**FR-TEN-02**：所有 Pod/Job MUST 带 `biopulse.ai/tenant`、`project`、`run-id`、`workload` 标签。

## 11.2 GPU 切割

| 模式 | 机制 | 用途 |
| :--- | :--- | :--- |
| 整卡独占 | `nvidia.com/gpu: 1` | 在线 Triton、全量训练 |
| HAMi 切片 | `nvidia.com/gpumem` + `gpucores` | dev、HPO、离线批 |
| 时间窗 | Cron 控制 load/unload | 病理模型、夜间任务 |

**规则**

- 在线 2080 Ti MUST 整卡独占，MUST NOT 与 HAMi/MPS 混用；
- 3090 全量训练 MUST 整卡独占；
- 2080 Ti MUST NOT 跑离线批任务（避免时间片影响 P99）；
- 批任务去 3090 或 CPU 池。

**FR-TEN-03**：HAMi 仅用于 `bp-dev` 与离线任务；不得用于 `bp-online`。
**FR-TEN-04**：HAMi 显存配额 MUST NOT 超卖（`deviceMemoryScaling: 1.0`）。

## 11.3 优先级与抢占

| PriorityClass | 值 | 可抢占 | 可被抢占 |
| :--- | ---: | :---: | :---: |
| `system-critical` | 1,000,000 | ✅ | ❌ |
| `online-critical` | 900,000 | ✅ | ❌ |
| `platform` | 100,000 | ✅ | ❌ |
| `training-full` | 5,000 | ✅ | ✅ |
| `training-hpo` | 4,000 | ✅ | ✅ |
| `batch` | 2,000 | ❌ | ✅ |
| `dev` | 1,000 | ❌ | ✅ |
| `backfill` | 0 | ❌ | ✅ |

**FR-TEN-05**：在线节点 MUST 加 `dedicated=inference:NoSchedule` taint；训练节点加 `dedicated=training`。
**FR-TEN-06**：可抢占训练 MUST 支持 SIGTERM + checkpoint + resume；否则 MUST 用 `batch` 优先级。
**FR-TEN-07**：同一训练 Job 1h 内最多被抢占 1 次，累计 3 次后 MUST 变为不可抢占并告警。
**FR-TEN-08**：训练 MUST 有 `activeDeadlineSeconds`（≤ 12h）。

## 11.4 GPU Lease（2 卡现状）

**FR-TEN-09**：全量训练 MUST 先获取 GPU Lease；拿不到 MUST 排队，不得直接调度。
**FR-TEN-10**：Lease MUST 有 TTL + 心跳；进程崩溃后 3× TTL 自动释放。
**FR-TEN-11**：高优请求可把低优 Lease 标记 `preempting`；持有者 MUST 在 grace 内 checkpoint 并释放。
**FR-TEN-12**：Lease 事件 MUST 写入历史表，供计费/审计。

> 2 卡阶段不引入 Kueue/Volcano；≥4 卡或 3+ 团队时再评估。Kueue 只管理 Job/JobSet，**不管理裸 Pod**。

## 11.5 计费

```
GPU-Hour = Σ(容器 GPU 数 × 运行秒数) / 3600
成本 = GPU-Hour × ¥/GPU-H
```

**FR-TEN-13**：每月 MUST 出团队/项目 GPU-H、抢占次数、排队时长、成本报表。
**FR-TEN-14**：先 showback（只展示）3 个月，再 chargeback。

## 11.6 准入策略（Kyverno）

| 策略 | 动作 |
| :--- | :--- |
| 必须有 tenant label | Enforce |
| 必须设置 limits | Enforce |
| `bp-online` 仅 Triton/API 可申请 GPU | Enforce |
| 高优可抢占训练必须有 checkpoint 注解 | Enforce |
| 禁止 hostPath | Enforce |
| GPU Pod 必须指定 PriorityClass | Enforce |

---

# 12. 可观测性

## 12.1 指标

| 类别 | 指标 |
| :--- | :--- |
| RED | `ocsr_requests_total`、`ocsr_request_duration_seconds`、错误率 |
| 队列 | `ocsr_queue_wait_seconds`、`ocsr_inflight_requests` |
| 缓存 | `ocsr_cache_hits_total` |
| 质量 | `ocsr_rdkit_valid_total`、`ocsr_confidence_bucket`、`ocsr_task_metric` |
| Triton | `nv_inference_request_duration_us`、`nv_inference_queue_duration_us`、`nv_inference_count` |
| GPU | DCGM util/mem/power/XID |
| 发布 | `release_total{state}`、`release_stage_duration_seconds`、`time_to_serve_seconds`、`canary_weight` |
| 数据 | `dataset_freshness_seconds`、`dlq_total`、`gate_pass_total` |
| 租户 | `gpu_hours_total{tenant}`、`quota_used_ratio` |

**FR-OBS-01**：禁止把 `request_id`/`item_id`/`user_id` 作为指标 label（高基数）。
**FR-OBS-02**：所有指标 MUST 能按 `task_type`、`model_version`、`tenant` 下钻（在允许的基数内）。

## 12.2 日志与追踪

**日志（JSON）**

```json
{"ts":"...","level":"INFO","service":"ocsr-api","trace_id":"...","request_id":"...",
 "tenant":"acme","task_type":"ocsr","status":200,"elapsed_ms":61,
 "model_version":"1.7.3","cached":false,"degraded":null,"error_code":null}
```

- 不记录原图、SMILES 全文、token、内网地址；
- INFO 采样 1%，WARN/ERROR 100%；
- 保留 30 天（Loki）。

**追踪**

- OpenTelemetry；span：`http` → `auth` → `cache` → `queue` → `triton.detector` → `preprocess` → `triton.encoder` → `triton.decoder` → `postprocess`；
- 采样：1% 头采 + 错误/慢请求 100%；
- 保留 7 天（Tempo）。

**FR-OBS-03**：任一请求 MUST 能在 trace 中看到完整链路，耗时之和 ≈ 端到端延迟。

## 12.3 质量与漂移

| 监控 | 频率 | 阈值 |
| :--- | :--- | :--- |
| 在线合法率 | 实时 | < 99.5% 告警 |
| 置信度分布 PSI | 1h | > 0.2 |
| 输入漂移（质量/来源） | 每天 | PSI > 0.2 |
| 切片指标 | 每天 | 下降 > 1pp |
| 人工一致率 | 每周 | < 96% |

**FR-OBS-04**：漂移告警 MUST 触发主动学习选样，而不是只发消息。

## 12.4 告警

| 告警 | 条件 | 级别 |
| :--- | :--- | :--- |
| 5xx 率 | > 1% 5min | P1 |
| P99 超 SLO | > 10min | P2 |
| RDKit 合法率 | < 99.5% 15min | P2 |
| GPU XID | > 0 | P1 |
| 队列积压 | 平均等待 > 30ms 5min | P2 |
| 发布失败 | 连续 2 次 | P2 |
| 错误预算燃烧 | 1h > 14.4× | P1 |
| 配额 > 90% | 持续 1h | P3 |

## 12.5 看板

1. 服务健康（RED/SLO/错误预算）
2. 模型质量（合法率/置信度/漂移/复核一致率）
3. 数据管道（阶段耗时/失败/DLQ/新鲜度）
4. 发布（状态/耗时/canary/回滚）
5. 成本与配额（GPU-H/利用率/排队）

---

# 13. 可靠性与容灾

## 13.1 故障矩阵

| 故障 | 检测 | 自动动作 | 人工 |
| :--- | :--- | :--- | :--- |
| GPU XID | DCGM | cordon 节点、重启 Triton | 换卡/降频 |
| GPU OOM | 日志/指标 | 降 batch、卸载低优模型 | 分析峰值 |
| Triton 崩溃 | readiness | K8s 重启；期间 503 | 查 core |
| 模型加载失败 | startup probe | 保留旧版本 | 查 manifest/hash |
| engine 不兼容 | 加载日志 | 回滚 engine | 重建 |
| MinIO 不可用 | 健康检查 | 异步任务重试/暂停；在线不受影响 | 恢复 |
| PG 不可用 | 连接失败 | 缓存兜底；只读 | 恢复 |
| Redis 不可用 | 连接失败 | 本地 LRU；限流切 Envoy | 恢复 |
| Redpanda 不可用 | lag | 本地 spool | 恢复 |
| 请求洪峰 | 队列 | 429 + 批转异步 | 扩容 |
| 证书过期 | 探针 | 告警 | 轮换 |

## 13.2 单点与 HA

| 组件 | 现状 | 风险 | 缓解 |
| :--- | :--- | :--- | :--- |
| 控制面 | 1 台 | 不能调度/改配置 | etcd 快照 + 恢复演练 |
| 推理 GPU | 1 张 | 全站不可用 | 备卡 + 降级 + 维护窗口 |
| MinIO | 单实例 | 异步/制品受影响 | 备份 + 在线不依赖 |
| PG | 单实例 | 任务/审计受影响 | WAL 归档 + 恢复 |
| Redis | 单实例 | 缓存/限流失效 | 本地兜底 |

**承诺**：99.5%（月停机 ≤ 3.6h）。**不承诺** 99.9%，除非加第三节点 + 第二张推理卡。

## 13.3 备份与恢复

| 对象 | 方式 | RPO | RTO |
| :--- | :--- | :---: | :---: |
| etcd | 每日快照 | 24h | 1h |
| PostgreSQL | 全量 + WAL | 15min | 2h |
| MinIO | 版本 + 异地 copy | 24h | 4h |
| 模型制品 | 保留 20 版 | 0 | 10min |
| K8s 清单 | Git | 0 | 30min |

**FR-REL-23**：每季度 MUST 做一次恢复演练（PG → MLflow → Triton → golden 100 条）。

## 13.4 升级

顺序：`K8s → 驱动 → CUDA → Triton → TensorRT → engine 重建 → 门禁 → 灰度`。

- 驱动升级先在 Node-B 单机验证 48h；
- TRT 升级 MUST 重建全部 engine 并重跑门禁；
- 禁止同一窗口同时升级驱动 + TRT + 模型；
- 维护窗口：每周日 02:00–04:00。

---

# 14. 安全与合规

## 14.1 威胁与边界

| 威胁 | 缓解 |
| :--- | :--- |
| 伪造 API Key | OIDC/JWT + mTLS（内部） |
| 篡改模型 | cosign 签名 + hash 校验 |
| 越权访问 | RBAC + tenant 过滤 |
| 容器逃逸 | 非 root、只读根、drop capabilities |
| SSRF | 不接受远程 URL，只接受上传/对象存储引用 |
| 数据泄露 | 加密、最小权限、审计 |
| DoS | 限流、体积上限、并发上限 |

## 14.2 供应链

- 镜像 digest 固定；Harbor + Trivy（HIGH/CRITICAL 阻断）；
- SBOM（syft）；cosign 签名 + Kyverno 验签；
- 依赖 `pip-compile` 锁定 + `pip-audit`。

## 14.3 网络与密钥

- 默认 deny NetworkPolicy；只放行 DNS/MinIO/PG/Redis/Redpanda/Triton；
- 管理端口不对公网；
- Secret 用 Sealed Secrets / External Secrets；
- 数据库密码 90 天轮换；MinIO 用 STS。

## 14.4 数据分级

| 级别 | 数据 | 要求 |
| :--- | :--- | :--- |
| L1 公开 | 专利/公开文献 | 来源许可 |
| L2 内部 | 预测/实验 | 访问控制 |
| L3 敏感 | 病理图像/患者信息 | 加密、脱敏、审批、保留期 |
| L4 机密 | 密钥 | Vault、不落盘 |

**FR-SEC-01**：L3 数据 MUST 去标识化、单独桶、访问审计。
**FR-SEC-02**：所有导出 MUST 记录操作人、时间、范围。

## 14.5 审计

| 事件 | 保留 |
| :--- | :--- |
| 模型发布/回滚 | 永久 |
| 权限/密钥变更 | 1 年 |
| L3 数据访问 | 1 年 |
| 人工修正 | 3 年 |

---

# 15. 成本

## 15.1 构成

| 项 | 金额【估算】 |
| :--- | ---: |
| 3090 主机 | ¥20,000 |
| 2080 Ti 22G 主机 | ¥14,000 |
| 存储/网络 | ¥4,000 |
| **一次性** | **¥38,000** |
| 电费 | ¥350/月 |
| 折旧（3 年） | ¥1,056/月 |
| **月度固定** | **≈ ¥1,400** |

## 15.2 单位成本

```
GPU-H ≈ ¥0.96
单页 GPU 时间 ≈ 31ms = 8.6e-6 GPU-H
完全分摊（450 万页/月）≈ ¥0.31/千页
```

**含人力**：基础设施 ¥0.31 + 标注 ¥0.89 + 工程 ¥13.3 ≈ **¥14.5/千页**。
结论：人力与标注是主要成本；优化方向是减少返工，不是省 GPU。

## 15.3 FinOps

- 夜间批处理填谷；
- 功耗上限（电费 -15%）；
- 结果缓存；
- 数据生命周期；
- INT8 detector；
- 主动学习减少标注；
- 闲置模型卸载。

**FR-COST-01**：看板 MUST 显示 `$/千页`、GPU 利用率、闲置时长、按租户分摊。

---

# 16. 交付计划与验收

## 16.1 团队假设

| 角色 | 投入 |
| :--- | :---: |
| 平台/Infra | 0.5 |
| ML Infra | 1.0 |
| ML Engineer | 1.0 |
| 数据/标注运营 | 0.5 |
| 产品/QA | 0.25 |

3 人 × 12 周为完整版；单人 8 周为 MVP（砍 Flink/A-B/Kueue/病理）。

## 16.2 里程碑

| 里程碑 | 周 | 交付 | 验收 |
| :--- | :---: | :--- | :--- |
| **M0 基础** | 1 | K8s/MinIO/PG/Redis/Redpanda/观测/CI/GitOps；OpenAPI 冻结；前端脚手架 | `make up` 起环境；Swagger 可调 |
| **M1 数据** | 2–3 | Iceberg 表、Spark 渲染/裁剪、数据集 v0.1、门禁 | 20k 页数据集；门禁全绿 |
| **M2 训练** | 4–5 | OCSR 训练基线、MLflow、复现 manifest、评估 | InChIKey ≥ 96%；可复现 |
| **M3 发布** | 6–7 | Builder、门禁 Job、Triton 热加载、Controller、canary/rollback | 坏模型被拦；回滚 ≤ 10s |
| **M4 服务+前端** | 8–9 | 同步/异步 API、缓存/降级、Workspace/Review/Queue | 化学家可完成 20 条复核 |
| **M5 多租户+硬化** | 10–11 | 配额、PriorityClass、GPU Lease、抢占演练、告警/备份 | 两团队并发不双跑；在线不受影响 |
| **M6 分类+收尾** | 12 | 图像分类 TaskSpec/插件、文档、成本看板 | 分类任务走通全链路 |

## 16.3 Epic 拆分

| Epic | 内容 | 依赖 |
| :--- | :--- | :--- |
| E1 平台底座 | K8s、存储、观测、CI、GitOps | — |
| E2 数据平台 | 表、批/流、版本、门禁 | E1 |
| E3 训练平台 | 任务、recipe、MLflow、复现 | E2 |
| E4 发布管道 | Builder、门禁、Controller、Triton | E3 |
| E5 在线服务 | API、缓存、降级、容量 | E4 |
| E6 前端 | 工作台、复核、队列、发布/配额 | E5 |
| E7 多租户 | 配额、优先级、Lease、抢占 | E1 |
| E8 分类任务 | TaskSpec、插件、UI | E3/E4/E6 |
| E9 安全/成本 | 签名、策略、审计、报表 | E1/E5 |

## 16.4 DoD（每个里程碑）

- [ ] 对应 FR/AC 全部通过；
- [ ] 单测 + 集成测试 + 契约测试；
- [ ] 有 dashboard/告警；
- [ ] 有 runbook；
- [ ] 无 P0/P1 缺陷；
- [ ] 文档更新（本 SPEC + model card）；
- [ ] 回滚演练通过。

## 16.5 风险

| ID | 风险 | 概率 | 影响 | 缓解 |
| :---: | :--- | :---: | :---: | :--- |
| R-1 | 2080 Ti 魔改卡不稳定 | 高 | 高 | 固定驱动、降功耗、备卡、XID 监控 |
| R-2 | decoder/TRT 不达标 | 高 | 中 | Python backend；ONNX Runtime 兜底 |
| R-3 | 数据许可 | 中 | 高 | 优先公共数据；记录 license |
| R-4 | 标注产能不足 | 中 | 高 | 主动学习减量；外包 |
| R-5 | 单 GPU 无冗余 | 中 | 高 | 备卡 + 降级 + 维护窗口 |
| R-6 | 范围蔓延 | 高 | 中 | 非目标清单；MVP 冻结 |
| R-7 | 多任务抽象过度 | 中 | 中 | 只做 3–5 类；插件先行 |
| R-8 | 训练 OOM/收敛慢 | 中 | 中 | checkpointing、梯度累积、降分辨率 |
| R-9 | 存储增长 | 中 | 中 | 生命周期 + 引用计数 |
| R-10 | Airflow 裸 Pod 无法排队 | 高 | 中 | 改 Job/JobSet；或 GPU Lease 互斥 |
| R-11 | 关键人依赖 | 高 | 中 | 文档、runbook、配对 |

## 16.6 开发任务清单（可直接开票）

> 估算单位：人日（PD），按 3 人团队。依赖列写任务 ID。

### E1 平台底座

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E1.1 | K8s 安装/加固、CNI、MetalLB、ingress、local-path | 3 | — | 节点 Ready；NetworkPolicy 生效 |
| E1.2 | MinIO/PG/Redis/Redpanda 部署 + 备份脚本 | 2 | E1.1 | 重启后数据不丢；备份可恢复 |
| E1.3 | Prometheus/Grafana/Loki/Tempo + DCGM | 2 | E1.1 | GPU/服务指标可见 |
| E1.4 | Harbor + CI + cosign + Trivy + Argo CD | 3 | E1.1 | 一次 push 自动部署 staging |
| E1.5 | Monorepo 骨架 + OpenAPI 生成 TS 客户端 | 2 | E1.4 | `npm run typecheck` 通过 |

### E2 数据平台

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E2.1 | Iceberg 表 + 迁移 + dataset 版本 | 3 | E1.2 | 可创建/查询/打 tag |
| E2.2 | PDF ingest/render（300DPI、质量过滤） | 4 | E2.1 | 20k 页跑通，幂等 |
| E2.3 | 检测/裁剪/去重（Ray/Spark） | 4 | E2.2 | 1% 重复率以下 |
| E2.4 | scaffold/group split + 泄漏检查 | 3 | E2.3 | 三重零交集 |
| E2.5 | 门禁 + 报告 + WebDataset 打包 | 4 | E2.4 | `ocsr-v0.1` 可用于训练 |

### E3 训练平台

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E3.1 | 训练 Job 契约 + 启动器 + checkpoint/resume | 3 | E2.5 | SIGTERM 后 60s 存盘，可续训 |
| E3.2 | OCSR 训练基线（Swin-B + decoder） | 6 | E3.1 | val InChIKey ≥ 90% |
| E3.3 | 评估 harness + 切片 + bootstrap | 3 | E3.2 | 输出 eval_report |
| E3.4 | MLflow tracking + repro manifest | 2 | E3.1 | 一键复现差异 ≤ 0.2pp |
| E3.5 | 分类 recipe + 数据插件 | 5 | E3.1 | macro-F1 达标；TaskSpec 可配 |

### E4 发布管道

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E4.1 | 制品 Builder + manifest + 签名 | 4 | E3.4 | 制品可校验、不可变 |
| E4.2 | ONNX/TRT 导出 + G1/G2/G3 门禁 | 5 | E4.1 | 坏模型被拦 |
| E4.3 | Release Controller（状态机 + 租约） | 5 | E4.1 | 崩溃可恢复、幂等 |
| E4.4 | Triton 共享 PVC + sync Job + load saga | 3 | E1.2 | 热加载不重启 |
| E4.5 | Route + canary + rollback + guardrail | 3 | E4.3/E4.4 | 回滚 ≤ 10s |

### E5 在线服务

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E5.1 | API 骨架 + OIDC + 配额 + 幂等 | 3 | E1.4 | 鉴权/限流生效 |
| E5.2 | 同步编排（detect→crop→encode→decode） | 5 | E4.4 | 单图返回 SMILES |
| E5.3 | 异步 job worker + 聚合 + webhook | 4 | E5.2 | 100 页 < 10min |
| E5.4 | 缓存/超时/降级/错误码 | 3 | E5.2 | 故障路径可演练 |
| E5.5 | 容量/压测/调优（perf_analyzer + k6） | 3 | E5.2 | SLO + 20% 余量 |

### E6 前端

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E6.1 | Web 壳 + OIDC + 路由 + API client | 2 | E5.1 | 登录后可用 |
| E6.2 | Workspace + Jobs + 上传/进度 | 4 | E5.3 | 上传→看结果 ≤ 3 点击 |
| E6.3 | Review + 分子渲染/编辑 + 反馈 | 5 | E6.2 | 20 条复核可完成 |
| E6.4 | Queue + 筛选/领取/键盘流 | 3 | E6.3 | 队列可批量处理 |
| E6.5 | Releases + Usage 控制台 | 3 | E4.5/E7.4 | canary/回滚/配额可见 |

### E7 多租户与调度

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E7.1 | Namespace/Quota/LimitRange/Priority/taint | 2 | E1.1 | 超限被拒；在线不可被训练占用 |
| E7.2 | GPU Lease（acquire/heartbeat/release/preempt） | 3 | E7.1 | 两团队不双跑；抢占可恢复 |
| E7.3 | Kyverno 策略 + 标签规范 | 2 | E7.1 | 违规 Pod 被拒 |
| E7.4 | GPU-H/配额报表 + 成本看板 | 2 | E7.2 | 月度报表准确 |

### E8 分类任务（多任务验证）

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E8.1 | `image_classification` TaskSpec + 6 插件 | 4 | E3.5 | 不改发布链路即可接入 |
| E8.2 | 分类结果 UI（概率/热力图） | 2 | E6.3 | 页面可展示/复核 |

### E9 运维与安全

| ID | 任务 | PD | 依赖 | 验收 |
| :--- | :--- | :---: | :--- | :--- |
| E9.1 | 指标/告警/看板（4 张） | 3 | E5.2 | SLO 可下钻 |
| E9.2 | 备份/恢复演练（PG/etcd/MinIO） | 2 | E1.2 | RTO 达标 |
| E9.3 | 安全基线（签名/策略/审计/密钥） | 3 | E1.4 | 未签名镜像被拒 |
| E9.4 | Runbook + 故障演练（Triton/GPU/MinIO） | 2 | E5.4 | 三类演练通过 |

**总估算**：约 118 PD（3 人 × 12 周 ≈ 180 PD，含 35% 缓冲）。
**第一周开票顺序**：E1.1 → E1.2 → E1.4 → E2.1；并行 E5.1（mock 模式）与 E6.1。


---

# 17. 附录

## 17.1 API 摘要

- OpenAPI：`services/ocsr-api/openapi.yaml`（由代码导出：`make openapi`；CI 校验一致；`reference/api/openapi.yaml` 仅作历史骨架）；
- 所有写接口支持 `Idempotency-Key`；
- 错误结构统一。

## 17.2 TaskSpec 示例

- OCSR + 图像分类：`reference/tasks/taskspec.yaml`；
- 字段定义见 §3.1。

## 17.3 数据库

DDL 示例：`reference/release/schema.sql`。核心表：

- `releases` / `release_steps` / `release_events`
- `datasets` / `items` / `labels` / `predictions`
- `training_runs` / `training_jobs`
- `gpu_leases` / `gpu_lease_history`
- `tenants` / `quotas` / `api_keys`
- `audit_logs`

## 17.4 Triton 配置

- `reference/triton/model_repository/*/config.pbtxt`
- 关键：`version_policy latest num_versions 3`、`priority_levels 2`、`max_batch_size`、`queue delay`。

## 17.5 仓库与代码

- `bootstrap/`：真机落地（preflight、启动顺序、Triton hello、smoke）；
- `reference/release/`：发布控制器骨架；
- `reference/tools/`：门禁、TRT 构建、GPU Lease、报表；
- `reference/k8s/`：Triton、Controller、租户、抢占、同步 Job。

## 17.6 环境变量（服务）

| 变量 | 用途 |
| :--- | :--- |
| `PG_DSN` | PostgreSQL |
| `REDIS_URL` | Redis |
| `TRITON_URL` | Triton HTTP |
| `MINIO_*` | 对象存储 |
| `OIDC_ISSUER` / `OIDC_CLIENT_ID` | 认证 |
| `MODEL_BUCKET_URI` | 制品根 |
| `RELEASE_DRY_RUN` | 发布 dry-run |
| `MOCK_INFERENCE` | 前端/联调 mock |

## 17.7 实现期契约补充（v1.1，2026-12-05）

以下补充在 v0.1 实现中引入，均为**新增**，不改变既有契约；每条注明动因。

| ID | 变更 | 动因 |
| :--- | :--- | :--- |
| C-01 | 新增 `POST /v1/tasks/{task}/infer`（`/v1/ocr/structure` 等价于 `task=ocsr`） | FR-TASK-06 验收要求新增任务不改 `ocsr-api` 路由代码 |
| C-02 | 新增 `GET /v1/jobs/{id}/events`（SSE） | §4.2 `JobProgress` 需要 SSE；AC-WEB-03 断线续传 |
| C-03 | 新增复核队列端点（列表/批量领取/详情）；领取 30min 未提交自动释放 | §4.1 `/queue`、`/review` 页面与 FR-DATA-16 需要 API |
| C-04 | 新增 `POST /v1/releases/{id}/weight` | AC-WEB-04 要求 UI 调整 canary 权重 |
| C-05 | 新增 `POST /v1/admin/tenants`、`/v1/admin/api-keys`；API Key 格式 `bp_<key_id>.<secret>`（库存 sha256） | §6.4 服务账号认证 |
| C-06 | TaskSpec 新增可选字段：`output.labelSchema`（FR-DATA-04）、`review.{confidenceThreshold,auditSampleRate}`（§7.7）、`runtime.stages`（triton 名 → stage）、`release.{stepMinutes,autoPromote}`、`data.ratios` | 规格引用了"TaskSpec 阈值/schema/阶梯时长"但未给字段 |
| C-07 | 插件协议新增**可选**扩展点 `ServingPipeline`（在线分阶段编排），六接口不变 | ADR-06 分阶段调用 + FR-TASK-06 |
| C-08 | 异步任务结果增加 `partial: bool`（状态仍为 `succeeded`） | FR-JOB-02 "结果标记 partial" |
| C-09 | 平台服务账号：`tenants=["*"]` 且具备 `service` 角色时可用 `X-Tenant` 代任意租户调用（仅 job-worker） | job-worker 跨租户执行异步任务 |
| C-10 | Triton 优先级约定：`priority 1` = 交互、`2` = 批处理，`default_priority_level: 2` | FR-SERVE-04 落地（Triton 优先级从 1 开始，1 最高） |
| C-11 | 制品签名存放于 `manifest.sig`（签 `manifest.yaml` 原始字节），manifest 内 `signature: {type, file}` | 避免"签名写进被签名文件"的循环；FR-REL-08 |
| C-12 | 首个版本（无 stable 路由）在 WARMING 后直接成为 stable（`bootstrap_stable` 事件）；dry-run 在 warmup 后卸载并以 SUCCEEDED 结束 | §9.2 未定义首发与 dry-run 终态 |
| C-14 | `items` 主键改为 `(dataset_id, item_id)` | 同一样本出现在多个数据集版本中，§7.2 单列主键无法表达 |
| C-15 | 新增 `GET /v1/datasets`、`/v1/datasets/{version}`、`/items`、`/lineage` 与 `POST /v1/datasets`（触发 Airflow `build_dataset`，dag_run_id = `ds-{version}`）；`POST /v1/training-jobs` 触发 `train_to_serve`（dag_run_id = training_job_id），`GET` 读时同步 DAG 状态；请求体增加可选 `semantic_version`、`git_sha` | §4.1 /datasets 页面、FR-DATA-11/12、§8.2 编排 |
| C-16 | 数据切分按 `groupKey ∪ leakageKeys` 的连通分量整体分配（而非仅 groupKey） | §7.6 要求 scaffold/family/InChIKey 三重零交集，仅按 groupKey 切分无法保证 |
| C-17 | 训练导出上传到 `mlflow` 桶 `runs/{task}/{run_id}/export-{digest}/`，`source_uri` 可为对象存储前缀，release-controller 下载后打包 | 训练与控制器在不同命名空间；FR-TRAIN-03 训练不得写 models 桶 |
| C-18 | 开发后端：`MODEL_SERVER=onnx-local`（控制器）/ `INFERENCE_BACKEND=onnx-local`（API）用 onnxruntime 直接服务仓库中的 ONNX 模型 | 无 GPU/Triton 时也能真实走完"训练 → 发布 → 推理" |
| C-19 | 训练入口统一为 `python -m biopulse_ml.cli {data-gate,train,evaluate,export}`，recipe 由训练配置 `recipe` 字段选择 | §8.2 工作流各阶段的可执行契约 |
| C-20 | **异步任务排队**：优先级 `low/normal/high/urgent`（`urgent` 只能经审批获得）；调度顺序 = 优先级 → 租户当前运行数（公平）→ 提交时间；全局批处理槽位 `JOB_MAX_RUNNING`；每租户 `quotas.max_concurrent_jobs`（默认 2，urgent 不受限）与 `max_queued_jobs`（默认 50，超出返回 429 `queue_full`）；`GET /v1/jobs/{id}` 返回 `queue`（位置 / 阻塞原因），新增 `GET /v1/queue` | 用户同时提交过多任务时需要可见、公平、有背压的排队（FR-ARCH-03 的细化） |
| C-21 | **审批式抢占**：`POST /v1/preemptions`（用户对自己的任务申请加急）→ 管理员 / SRE 查看评估（`/assessment`）后 `approve` / `reject`（申请人不能审批自己的申请）。批准后任务升为 `urgent`；**仅当资源不足**时：异步任务 → 暂停 1 个更低优先级的运行中任务（页间暂停，进度保留，自动恢复）；训练任务 → 让低优 GPU Lease 持有者 checkpoint 后让出。**FR-TEN-11 变更**：Lease 抢占不再自动发生，必须持有已批准的申请（`allow_preempt`）；FR-TEN-07 的次数限制审批也不能突破。新增表 `preemption_requests`、事件 `biopulse.scheduling.v1` | 高优任务在资源不足时优先处理，同时避免无审批的随意抢占 |
| C-22 | **管理端资源视图** `GET /v1/admin/resources`：GPU 实际使用（Prometheus/DCGM）、分配（K8s API，含 HAMi `gpumem/gpucores` 与独占）、GPU Lease 与排队、批处理调度快照、在线并发、待审批数；ocsr-api 需只读 `nodes/pods` 的 ClusterRole | FR-PROD-07：SRE 能看到 GPU 使用、排队、抢占 |
| C-23 | **前端按角色分为两个入口**（界面层，RBAC 不变）：「生物工程师 · 工作台」（viewer / annotator / ml-engineer：首页、新建任务、我的任务、复核队列、模型库、数据集、能力定义）与「管理员 · 运维控制台」（admin / sre：平台总览、资源与调度、加急审批、推理服务与发布、租户与配额）；页面地图 §4.1 相应调整（`/workspace`→`/new`、`/releases`→`/models` + `/admin/services`、`/admin/usage`→`/admin/tenants`，旧地址重定向）。配套后端：TaskSpec 新增可选 `training.templates[]`（id / label / configUri / estGpuHours / default），`POST /v1/training-jobs` 可传 `template` 代替 `config_uri`；`GET /v1/training-jobs/{id}` 增加 `runs`（指标 / 复现 manifest）与 `releases`；新增 `GET /v1/models/{task}/versions`、`GET /v1/admin/overview`（推理 SLO：Prometheus 优先，否则本实例累计；在线服务；告警）、`GET /v1/admin/tenants`、`PATCH /v1/admin/tenants/{id}/quota`（仅 admin，写审计，立即生效）；`GET /v1/queue` 增加 `estimate`（预计开始）与 `usage`（本月 GPU·时 / 额度） | SPEC 的 5 个角色在界面上合并为两类用户；工程师不只做识别，训练 / 数据集 / 模型与推理同一入口，且看不到 GPU / 节点；管理员关心平台性能 |
| C-13 | 门禁层命名 `G1_export / G2_runtime / G3_perf / G4_quality / G5_classification`；G3 指标写入 `gates/metrics/`（不进 manifest） | §9.4 层名落地；保证门禁后制品 hash 不变 |
| C-24 | **高并发三级任务调度**：(1) 在线同步层：`Orchestrator` 增加有界优先级突发等待队列（`MAX_QUEUE_INTERACTIVE` / `MAX_QUEUE_BATCH` / `MAX_QUEUE_WAIT_MS`）与 Single-Flight 冷缓存合并防击穿（`X-Cache: coalesced`）；`OnnxLocalBackend` 自动启用 GPU `CUDAExecutionProvider` 与按模型版本隔离的优先级动态微批聚合（`ORT_DYNAMIC_BATCH` / `ORT_BATCH_WINDOW_MS`）；(2) 异步任务调度层：`JobScheduler` 采用 PG 事务咨询锁 + `FOR UPDATE SKIP LOCKED` 批量无冲突领取（`claim_batch`）、`O(1)` 复合索引背压计数（`idx_jobs_tenant_status` / `idx_jobs_running_lease`）、单次批量位置查询（`queue_positions`）与防饥饿优先级老化（`JOB_AGING_SECONDS`）；(3) 执行层：`JobWorker.run_pool` 单进程多任务并发池（`WORKER_CONCURRENCY`）+ 后台心跳续租 + `biopulse.job.created` 事件流即时唤醒 + Redis Lua 原子分布式信号量 | 解决单进程串行推理/领取、全表扫描锁竞争、突发流量无缓冲与低优任务饥饿问题 |
| C-25 | **K8s 集群基础设施深度融合**：支持共享集群 PostgreSQL、Redis Streams、S3/MinIO（`S3_BUCKET_PREFIX` + `S3_PUBLIC_ENDPOINT` 双域名预签名 + 高并发连接池）、私有镜像仓库、真实 DECIMER-V2 OCSR 服务路由（`OCSR_DECIMER_URL` + `HybridBackend`）、Label Studio 协同复核同步（`POST /v1/review/label-studio/sync`）、Volcano 批调度队列（`bp-online` / `bp-training` / `bp-batch`，门禁 Job 支持 `GATE_SCHEDULER_NAME=volcano` + `GATE_VOLCANO_QUEUE`）以及 `KubernetesClusterSource` + `NvmlGpuSource` 对 Volcano 队列、HAMi vGPU 与融合服务的实时展示 | 融合现有 K8s 集群组件并消除真实 OCSR 推理空白 |
| C-26 | **数据 → 训练 → 上线闭环与外部引擎**：(1) 外部 OCSR 引擎：无自研发布时路由到 `OCSR_DECIMER_URL`，响应版本如实标为引擎名，已发布模型优先；引擎按 `X-Timeout-Ms` 准入，容量不足返回 429 且不计入熔断；熔断按模型隔离；`BATCH_DEADLINE_S` 为批处理独立时限；新路由生效前先预热模型。(2) `TaskSpec.data.build`（`minLaplacianVar/minSidePx/maxPhashHamming/minPerSplit/minPerClass`）承载任务级清洗参数，优先级：命令行 > TaskSpec > 平台默认。(3) `build_dataset(train_after)` 以数据集版本幂等登记 `training_jobs`，再以其 ID 触发 `train_to_serve`；训练只读取目录中已发布且 manifest / 分片哈希校验通过的版本。(4) 续训 MUST 恢复优化器、学习率调度、损失缩放与样本顺序，结果与未中断一致；请求预训练权重但不可用时 MUST 失败，不得静默从零训练。(5) `training_runs.progress`（JSON）：模型名、步数、剩余时间、曲线、续训记录，最多每 5 秒写一次，写失败不影响训练。(6) Airflow 镜像内平台代码使用独立 venv（`BIOPULSE_PYTHON`），因 Airflow 2.x 锁定 SQLAlchemy 1.4。 |
| C-27 | **灰度判定收紧**：(1) canary 模型未就绪须连续 `guardrail_windows`（默认 3）个窗口才自动回滚，期间不升权重；单次探测失败（推理服务滚动更新）不再误杀灰度。(2) 未配置 `PROM_URL` 时没有 SLI，控制器 MUST 停在当前权重，只接受人工调权重 / 转正 / 回滚。 |
| C-28 | **复核结果回流数据集**：`POST /v1/datasets` 增加 `include_feedback`，把本租户该任务最新结论为接受 / 修正的样本导出为 `bronze/manifests/feedback/{tenant}/{task}/{version}.jsonl`（不含复核人身份），与原始清单一起构建（`sources` 支持逗号分隔多份清单）。同一内容（同 `item_id`）的多条记录合并为一条：人工标签优先，来源与泄漏键沿用原记录；此前内容完全相同的文档会被近重复去重同时剔除，现保留一份。样本元数据记录 `label_source`、`review_item_id`。 |
| C-29 | **训练过程指标**：`training_runs.progress` 的曲线点增加 `lr` / `grad_norm` / `img_s`（训练吞吐，不含验证）/ `data_wait_pct`（等待数据占比）/ `gpu_mem_mb`（PyTorch 分配峰值）；新增 `progress.info`：参数量、MACs、输入尺寸、优化器、损失、精度等静态信息。均为可选字段，recipe 未提供时消费方 MUST 容忍缺失。 |
| C-30 | **在线模型全部使用 GPU**：node13 的 `ocsr-api`（`ORT_PROVIDERS=cuda`，`ORT_GPU_MEM_MB` 限制每会话显存）与 `decimer-ocsr`（`DECIMER_GPU_MEM_MB`）常驻 GPU 并申请 HAMi `gpumem`。指定 GPU 时若不可用 MUST 启动失败，不得静默退回 CPU。 |
| C-31 | **外部引擎可见**：`GET /v1/models` 与控制台总览的每个能力增加 `external`（无自研发布、由外部引擎应答时为引擎名，否则 `null`），与请求路由共用同一判断；Web 据此开放试用 / 推理并标注“外部引擎”，MUST NOT 伪装成线上版本。 |
| C-32 | **开发环境**：新表 `workspace_images`（管理员维护的镜像，`kind` ∈ python / java，`components` 记录预装组件）与 `workspaces`（分配给某个用户的 JupyterLab）；`/v1/workspace-images`、`/v1/workspaces`（创建 / 启动 / 停止 / 重置密码 / 删除）。镜像 MUST 来自 `WORKSPACE_IMAGE_PREFIXES` 白名单；使用者只能看到并启停自己的。带 GPU 的 MUST 通过显存仲裁器租约创建，不得绕过；显存 1024–6144 MB 可选（启动时可改），不足 MUST 返回 409 并说明还能申请多少，不排队；Pod 固定为非 root、无特权、不挂 K8s token、模型目录只读；空闲 `WORKSPACE_IDLE_S` 秒自动停止，文件保留。JupyterLab 独立密码只返回一次，仅存哈希。 |
| C-33 | **开发环境共用**（修订 C-32）：工作区不再指定使用者，所有 `ml-engineer` / `admin` 都可查看、启动、停止、打开；创建与删除仍仅限 `admin`。取消 JupyterLab 密码：每次启动生成随机访问令牌 `workspaces.access_key`，MUST 只由 `POST /v1/workspaces/{id}/open` 返回并写审计，列表接口不得包含。 |
| C-34 | **平台自有的代码执行页面**：“打开”进入工作台内的 `/workspaces/:id`，由平台自己的界面编辑和运行笔记本（文件格式仍为 `.ipynb`），Pod 只提供内核与文件，不再跳转 JupyterLab。浏览器只访问平台：文件 / 会话 / 内核接口经 `/v1/workspaces/{id}/jupyter/*` 转发，执行消息经 WebSocket `/v1/workspaces/{id}/kernels/{kid}/channels` 转发（首条消息携带登录令牌）；Pod 访问令牌 MUST NOT 经这两个接口下发。同一文件共用一个内核。环境为共用，笔记本输出视为不可信内容：HTML MUST 净化，脚本不执行。 |
| C-35 | **正式运行**：`ml-engineer` / `admin` 可把开发环境里的一个代码目录提交为正式运行（`code_runs`）。提交时 MUST 先把代码冻结成不可变快照（`code.tar` + sha256，≤ 2 GB，不含训练产物目录）并复制开发环境里 pip 安装的包；运行在独立 Pod 中，之后修改代码或停掉开发环境不影响它。`runjob.py` 依次：安装 `requirements.txt` → 试跑（可选，失败即停）→ 正式运行；标准输出里的数值字典自动记为指标。GPU MUST 经仲裁器申请（≤ 12 GB，不可抢占，不足时排队）。Pod MUST NOT 持有任何平台凭据；快照、日志、指标、结果由 17 号机的 `run-store`（令牌认证，仅后端调用）读写，不跟随用户代码创建的符号链接。可用同一快照重新运行。接口：`/v1/workspaces/{id}/run-preview`、`/v1/code-runs*`；下载用 5 分钟有效的签名地址。模型登记属后续阶段。 |
| C-36 | **从本地提交代码包**：`POST /v1/code-packages`（请求体为 .zip / .tar.gz，≤ 2 GB，解压后 ≤ 2 GB）上传后 MUST 先检查能否直接在 Pod 里运行：① 最外层有启动文件或写了 `command` → 直接用平台镜像；② 有 `Dockerfile` → 构建成镜像；③ `ptp.yaml` / `biopulse.yaml` 的 `build` 段（`base_image`、`pip`、`requirements`、`apt`、`env`、`dockerfile`）→ 合成 Dockerfile 再构建；都不满足 MUST 拒绝并说明原因。通过后按 C-35 冻结、排队、运行，后续功能一致。构建由 17 号机的 rootless BuildKit 完成，MUST NOT 使用宿主机的 docker.sock；未启用时（run-store 没有 `BUILDKIT_HOST`）②③ 被拒绝，① 不受影响。构建期间不占显存，构建完由后台起 Pod。自带镜像同样以 uid 10001、无特权运行；镜像的 WORKDIR 会先复制到结果目录再挂回原路径，所以 MUST 是单独的目录。解压时拒绝越界路径和指向包外的链接，未提交的包 24 小时后清理。只支持运行到结束的任务，不部署常驻服务。 |
| C-37 | **训练产出的模型**：正式运行的结果通常是模型文件。提交时可填 `model_name`（默认取 `biopulse.yaml` 的 `model`），运行成功后由后台自动存入模型库（`trained_models`，同名版本号递增）；`model_path` 不填则从结果文件自动识别（最佳 > 最终 > 最新，不含 `checkpoint-*`）。文件硬链接到 `runs/trained/<name>/v<version>/`，所有开发环境和运行 MUST 只读挂载在 `/data/trained`。存模型失败 MUST NOT 把训练改成失败，只在 `reason` 里说明。推理 = 用训练那次的代码快照和镜像再运行一次（`from_run` + `model_id`，默认命令取 `biopulse.yaml` 的 `infer`）：代码从 `MODEL_DIR` / `MODEL_FILE` 读模型，从 `INPUT_FILE` 读上传的输入文件（`POST /v1/run-inputs`）；其他代码包也可选用模型。模型仍在时 MUST NOT 删除产出它的运行。这里的模型与 TaskSpec 的灰度发布（`releases`）无关；在线接口见 C-38。接口：`/v1/trained-models*`、`/v1/code-runs/{id}/model`。 |
| C-38 | **训练产出的模型部署为在线接口**：一个接口 = 一个固定地址 `/v1/serve/<name>/*` + 一把密钥（`bps_…`，只存 SHA-256，只显示一次，可重置）。Pod 用训练那次的代码快照和镜像反复启动（副本在 `runs/<store_id>/`，依赖只装一次），运行代码包自己的服务脚本（`biopulse.yaml` 的 `serve`：启动命令，或 `{command, port, health}`），监听 `PORT`，从 `MODEL_DIR` / `MODEL_FILE` 读模型；显存经仲裁器租约申请，不可抢占。**按需启动**：有请求且没有 Pod 时启动（行锁保证只启动一次），最多等 60 s，仍未就绪返回 503 + `Retry-After`；空闲 `idle_minutes`（≥ 5）后 MUST 停掉 Pod 归还显存。从没就绪过就退出、或 15 分钟没就绪的记为 `failed`，MUST NOT 自动重试；就绪过再退出的由下一个请求重新启动。外部只能经平台代理调用（ClusterIP）：平台令牌、接口密钥、Cookie MUST NOT 转给用户代码；响应去掉 `Set-Cookie` 并加 `CSP: sandbox`；请求体 ≤ 20 MB，单次处理 ≤ 120 s。换模型版本时地址和密钥不变。接口在用的模型 MUST NOT 删除。表：`model_services`；接口：`/v1/model-services*`。 |
| C-39 | **代码运行用的数据集（Airflow 处理）**：大数据不进代码包。页面把原始文件按 32 MB 分片传到对象存储 `uploads/run-datasets/<id>/raw/`（可断点续传），或指定 17 号机 `/data/models` 下已有的目录，或 HuggingFace 数据集（`组织/名称` 或网址，可选分支和目录 / 通配符筛选；处理 Pod 从 hf-mirror.com 16 MB 分段并行下载并校验 sha256，令牌可选放在 bp-data 的 Secret `hf-token`；Pod 在集群 DNS 后加备用 DNS 以解析外网）；parquet 默认原样保留并统计行数，可选转 jsonl 后再清洗（含二进制列的保持 parquet）；`POST /v1/run-datasets/{id}/process` 触发 Airflow `prepare_run_dataset`（dag_run_id = 数据集 ID）：plan（校验分片、生成预签名地址）→ process（bp-data 里固定在 17 号机的 Pod，只用标准库：解压、丢空行和解析失败的行、按内容去重、可选按哈希稳定切出验证集，写 `/data/datasets/<id>/` 与 manifest）→ register（入库、删原始分片）。失败原因取处理 Pod 最后几行输出，可重新处理。同名再建是新版本。提交运行时选数据集（或 `biopulse.yaml` 的 `dataset: 名称[:vN]`），只读挂载到 `/data/datasets/<名称>`，环境变量 `DATASET_DIR`；被运行使用时不能删，删除由 `delete_run_dataset` 清理 17 号机上的文件。 | §4.1 /datasets、§17.7 |
| C-40 | **API 与 GPU 推理分离、GPU 服务按需启动**：`ocsr-api` MUST 只用 CPU（不申请 `nvidia.com/*`，`NVIDIA_VISIBLE_DEVICES=void`），一直运行；已发布的 ONNX 模型由独立的推理服务 `ocsr-infer`（`INFERENCE_BACKEND=remote`，`ocsr_api.infer_server`，请求 / 响应为不含 pickle 的 `.npz`，保留动态微批）执行，OCSR 外部引擎 `decimer-ocsr` 同样按需。两者平时 0 副本：API 收到要用它的请求时，以 Deployment 名为 holder 向显存仲裁器申请**外部租约**（不可抢占，优先级 6000：仲裁器拒绝 elastic-inference 及以上），批下来后扩到 1 副本；Pod 带 `gpu-arbiter.io/holder` 标签，按租约记账、不算常驻显存。多个 API 副本共用 Redis 里的最近使用时间，`ON_DEMAND_IDLE_S`（默认 600 s）没有请求 MUST 缩回 0 并释放租约。服务未就绪时请求在自身时限内等待，仍未就绪返回 503 `model_unavailable` + `Retry-After`（`details.starting = true`，在等显存时 `queued = true`），MUST NOT 计入熔断；异步任务的页面等待启动（最多 300 s）不消耗重试次数。服务启动后先加载当前路由用到的模型再放行。配置：`INFER_ON_DEMAND` / `OCSR_DECIMER_ON_DEMAND` = `Deployment:节点:显存MB`。 | §5、§11.3 |

---

**END OF SPEC**

> 变更流程：任何契约/状态机/表结构变更 MUST 提 PR 修改本文件，并在描述中引用需求 ID；未更新 SPEC 的实现视为未完成。

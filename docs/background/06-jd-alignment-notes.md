# 你的理解 vs JD 三张图：一致吗？

> 结论：**作为产品愿景，一致；作为 JD 的完整复述，约 70% 一致；"多任务平台"是业务扩展，不是 JD 原文要求。**
> 关键偏差：JD 的重心是"在线推理平台 + 数据/训练管线 + 可靠性/性能/发布"，不是"多任务自助训练门户"。

---

## 0. 一句话结论

你说的：

> 用户不需要看到 K8s/HAMi，只需要**训练模型、发布模型、跑推理**；平台还要支持分子识别、图像分类等多种任务。

这是**正确的用户旅程抽象**，但它是"产品前台"，不是"JD 的全部"。

JD 要的是：

> 一个能承载**高流量在线推理**的平台，背后有**大规模数据管线生成训练集**、**可靠的发布/回滚**、**可观测/可复现**、**性能与成本优化**；服务对象主要是 **ML 工程师和平台团队**，不是终端业务用户。

所以：

| 判断 | 结论 |
| :--- | :--- |
| "用户不该看到 K8s/HAMi" | ✅ 完全正确（对终端用户） |
| "用户只要 train/publish/infer" | ⚠️ 作为 UI 旅程正确；作为平台能力不完整 |
| "平台要支持多任务" | ✅ 业务合理；⚠️ JD 没明说，需要抽象，否则会做成 OCSR 专用系统 |
| "这三张图就是在要一个多任务训练平台" | ❌ 不是；三张图的重心是**在线推理 + 数据管线 + 发布可靠性** |

---

## 1. 三张图到底在要什么

### 图 1：The Role（岗位定义）

| 原文 | 在要什么 | 你的模型覆盖了吗 |
| :--- | :--- | :---: |
| design and evolve **online model inference platform** | 在线推理平台是主战场 | ⚠️ 只覆盖了"跑推理" |
| reliable infrastructure for **serving models in production** | 生产级服务：SLO、降级、扩缩、故障恢复 | ❌ 未覆盖 |
| **optimizing inference performance** | batching、量化、编译、GPU 优化、缓存 | ❌ 未覆盖 |
| **safe, efficient experimentation** across high-traffic systems | shadow/canary/A/B/回滚 | ❌ 未覆盖 |
| work with ML engineers, platform teams, product stakeholders | 平台的使用者是 ML 工程师，不是终端用户 | ⚠️ 你的"用户"更像业务用户 |
| models **packaged, served, validated, monitored, optimized** | 模型生命周期管理 | ⚠️ 只覆盖"发布"动作 |

### 图 2：What you'll be doing（七项职责）

| 原文 | 在要什么 | 你的模型覆盖了吗 |
| :--- | :--- | :---: |
| batch + stream big data（Flink/Spark/Ray） | 批流一体的数据底座 | ❌ 被"训练按钮"隐藏了 |
| large-scale data pipelines → **training datasets** | 训练集生成、版本化、去重、切分 | ❌ |
| integrate pipelines with **workflow orchestration**（Flyte/Airflow） | 多阶段编排、失败重试、断点续跑 | ❌ |
| **reproducibility & observability** via dataset validation, monitoring, automated testing | 数据门禁、可复现、自动化测试 | ❌ |
| optimize **performance and resource utilization** across distributed systems | GPU/CPU 利用率、倾斜、OOM | ⚠️ 只在"训练"里隐含 |
| **partner closely with ML engineers** | 平台是给 ML 工程师用的，要减少他们的摩擦 | ✅ 你的"自助"方向对 |
| lead **architectural improvements** for scalable, reliable, cost-efficient offline pipelines | 架构演进、成本 | ⚠️ 未覆盖 |

### 图 3：What we're looking for（能力项）

| 原文 | 在要什么 | 你的模型覆盖了吗 |
| :--- | :--- | :---: |
| production-grade **online ML inference systems** | 生产推理 | ❌ |
| serving frameworks（Triton/TorchServe/Ray Serve/TF Serving） | 选型与深度使用 | ⚠️ 只提了 Triton |
| **inference optimization**（dynamic batching/compilation/quantization/GPU kernels/caching/runtime tuning） | 性能工程 | ❌ |
| distributed systems, **Kubernetes, autoscaling, reliability, observability** | 平台工程 | ⚠️ 被"用户不可见"隐藏了，但**你必须会** |
| Python + PyTorch + **deployment lifecycle** | 打包/验证/服务生命周期 | ⚠️ 只覆盖"发布" |
| **safe rollout, canary, A/B, automated rollback** | 渐进发布 | ❌ |
| **latency/throughput/reliability/scalability/cost tradeoffs** | 量化决策 | ❌ |
| lead technical direction **without formal authority** | ADR、跨团队推动 | ⚠️ 文档有，但产品里没体现 |

**结论**：三张图里，你的模型覆盖了"训练/发布/推理"三个**动作**，但没有覆盖这三个动作背后的**数据、性能、可靠性、可观测、发布治理、成本**。而这些恰恰是 JD 的 80%。

---

## 2. 为什么"用户只要三个按钮"是危险的

### 2.1 三个按钮背后是六条能力链

```
用户看到的:   训练模型          发布模型          跑推理
                 │                 │                 │
实际发生的:   数据版本化        制品构建          动态 batching
              数据门禁          精度/性能门禁      优先级队列
              分布式训练        签名/注册          降级/熔断
              实验追踪          灰度/回滚          缓存/限流
              资源排队          路由切换          容量/扩缩
              复现 manifest     审计              可观测/告警
```

如果 UI 只给三个按钮，而平台没有这六条链，用户第一次遇到"训练失败/精度不达标/线上延迟高/需要回滚"时，平台就崩了。

### 2.2 用户不是一个人，是三类角色

| 角色 | 需要看到 | 不需要看到 |
| :--- | :--- | :--- |
| 业务用户（化学家/医生） | 上传、结果、复核、导出 | K8s、GPU、Triton |
| ML 工程师 | 数据版本、指标、门禁、模型版本、发布状态、日志 | K8s 细节（但要能定位失败） |
| 平台/SRE | 配额、队列、GPU、发布、告警、成本 | 业务数据内容 |

**"用户不可见 K8s"是对的，但"ML 工程师也不可见发布/指标/配额"是错的。** 平台的价值不是隐藏复杂度，而是**把复杂度收敛成可操作的抽象**。

### 2.3 JD 的"用户"主要是 ML 工程师

The Role 原文：

> You will work closely with **ML engineers, platform teams, and product stakeholders** to ensure models can be deployed, scaled, monitored, and iterated on efficiently.

这说明：

- 平台的第一用户是 **ML 工程师**（提交训练、发布模型、看指标）；
- 第二用户是 **平台团队**（配额、可靠性、成本）；
- 业务用户（化学家）是**下游消费者**，通过 API/工作台使用模型。

你的"用户只要 train/publish/infer"更接近**业务用户视角**；但 JD 要求你服务的是**ML 工程师视角**——他们要的是"可复现、可门禁、可灰度、可回滚、可定位"。

---

## 3. 正确的三层产品模型

```
┌──────────────────────────────────────────────────────────────┐
│ L1 用户旅程层（User Journey）                                 │
│   Train  →  Publish  →  Infer  →  Monitor  →  Feedback       │
│   业务用户只看结果；ML 工程师看版本/指标/门禁/发布状态          │
├──────────────────────────────────────────────────────────────┤
│ L2 平台能力层（Platform Capabilities）                        │
│   Data Pipeline │ Training │ Release │ Serving │ Observability│
│   Dataset 版本   │ 实验/复现 │ 门禁/灰度│ Triton │ SLO/告警    │
│   Quota/Queue   │ HPO/蒸馏  │ 回滚    │ 缓存   │ 成本         │
├──────────────────────────────────────────────────────────────┤
│ L3 基础设施层（Infrastructure，用户不可见）                    │
│   K8s │ HAMi │ GPU │ MinIO │ PG │ Redis │ Redpanda │ Airflow  │
└──────────────────────────────────────────────────────────────┘
```

**你的理解 = L1；JD 的要求 = L1 + L2 + L3 的工程能力。**
**"用户不可见"只适用于 L3，不适用于 L2。**

---

## 4. 多任务平台怎么抽象（不要做成 OCSR 专用）

### 4.1 任务类型矩阵

| 任务 | 输入 | 输出 | 主指标 | 运行时 | UI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| OCSR | 页面/裁剪图 | SMILES/InChIKey | InChIKey match、RDKit valid | TRT encoder + Python decoder | 分子卡片 + Ketcher |
| 图像分类 | 图像 | 类别/概率 | Top-1、Macro-F1、ECE | TRT/ONNX | 标签 + 置信度 + 热力图 |
| 目标检测 | 图像 | bbox + 类别 | mAP50/95 | TRT + NMS | bbox 叠加 |
| 图像分割 | 图像 | mask | mIoU/Dice | TRT | mask 叠加 |
| 向量检索 | 图像/文本 | embedding | Recall@K | ONNX/TRT | 相似结果列表 |
| 表格/风控 | 特征 | 分数/概率 | AUC/PR | ONNX/XGBoost | 特征贡献 |

**共性**：数据集、训练、制品、门禁、发布、Triton、配额、观测。
**差异**：预处理、后处理、指标、门禁项、UI 渲染、切分策略。

### 4.2 TaskSpec：把差异收敛成配置

```yaml
apiVersion: biopulse.ai/v1
kind: TaskSpec
metadata:
  name: pathology-image-classification
spec:
  taskType: image_classification
  input:
    modality: image
    shape: [3, 224, 224]
    preprocess: biopulse.tasks.classification.preprocess:v1
  output:
    type: class_probabilities
    classes: [tumor, normal, stroma, necrosis]
  data:
    split: stratified_group
    groupKey: slide_id          # 防止同一张切片泄漏到 train/test
    labelSchema: pathology_label_v2
  runtime:
    backend: tensorrt
    precision: fp16
    maxBatch: 32
    tritonModel: pathology_vit
  metrics:
    primary: macro_f1
    slices: [class, scanner, magnification]
    gates:
      - macro_f1 >= 0.90
      - ece <= 0.05
      - p99_ms <= 30
  slo:
    p99Ms: 30
    minRps: 200
  release:
    strategy: canary
    steps: [1, 5, 25, 100]
    guardrails: [error_rate, p99, macro_f1, drift]
  ui:
    renderer: classification
    editor: none
```

### 4.3 六个插件接口

| 插件 | 作用 | OCSR 实现 | 分类实现 |
| :--- | :--- | :--- | :--- |
| `DataBuilder` | 数据集构建/版本 | PDF→裁剪→去重→scaffold split | DICOM→resize→ stratified group split |
| `Evaluator` | 指标/切片 | InChIKey、RDKit valid、Tanimoto | Top-1、F1、ECE、混淆矩阵 |
| `Exporter` | 导出 | encoder ONNX + decoder PT | 单 ONNX/TRT |
| `GateSuite` | 门禁 | 三层精度 + 性能 | ONNX 一致性 + 性能 + 校准 |
| `Postprocessor` | 输出解析 | SMILES→RDKit→InChIKey | softmax→top-k |
| `UIRenderer` | 结果展示 | 分子卡片 + Ketcher | 标签 + 概率条 + 热力图 |

**共享**：Artifact Manifest、Release Controller、Triton、配额、观测、审计、认证。
**不共享**：预处理/后处理/指标/切分/UI 渲染。

### 4.4 现有方案要改什么

| 模块 | 现在（OCSR 专用） | 改为（task-agnostic） |
| :--- | :--- | :--- |
| 数据表 | `crops/labels/inchikey` | `datasets/items/labels` + `task_type` + `label_schema` |
| manifest | 固定 `detector/encoder/decoder` | `models[]` + `stage` + `signature` + `task_type` |
| 门禁 | RDKit/InChIKey 写死 | `GateSuite` 插件；通用项（parity/perf）固定 |
| Triton | 三个固定模型 | 按 TaskSpec 生成 model repo；每任务独立队列/SLO |
| 发布 | 固定 `ocsr` | `release.model` 泛化为 `task/model`；路由按 model 名 |
| UI | 分子卡片 | TaskSpec 驱动表单 + `UIRenderer` |
| 配额 | 按团队 | 按团队 + 任务类型（分类/OCSR 不同 GPU 预算） |

> **发布控制器和 Triton 本身不需要大改**：它们只认 `(model_name, version)`；任务差异被 TaskSpec 和插件吸收。这正是把"发布"和"任务"解耦的价值。

---

## 5. 你的理解哪里对、哪里要补

### ✅ 对的

1. **用户体验应该是"训练/发布/推理"三个动作**，不是"创建 Deployment/Pod/Service"。
2. **K8s/HAMi/GPU 细节对业务用户不可见**，这是平台产品的基本要求。
3. **平台要支持多任务**，否则每来一个新场景就重做一套，成本不可接受。
4. **API-first**：业务系统集成比 UI 更重要。

### ⚠️ 要补的

1. **不要把"用户旅程"当成"平台能力"**：三个按钮下面必须有数据、门禁、发布、观测、配额、回滚。
2. **不要隐藏 ML 工程师需要的信息**：版本、指标、门禁报告、canary 状态、失败原因、成本。
3. **多任务不是"加一个模型"**：每类任务有独立的预处理/后处理/指标/切分/UI；需要 TaskSpec + 插件，而不是 if/else。
4. **在线推理是主战场**：多任务平台如果只做训练/发布，没有 batching、SLO、降级、扩缩，就不是 JD 要的平台。
5. **"用户"要分清**：业务用户、ML 工程师、平台 SRE，三者的界面和信息需求不同。

---

## 6. 怎么向面试官/评审讲（对齐话术）

> "我把平台分成三层：用户旅程层是 Train/Publish/Infer；平台能力层是数据管线、训练、发布、推理、可观测、配额；基础设施层才是 K8s/HAMi/Triton。业务用户只看到第一层，ML 工程师看到前两层，SRE 看三层。
>
> 多任务不是靠 if/else，而是用 TaskSpec + 六个插件（DataBuilder/Evaluator/Exporter/GateSuite/Postprocessor/UIRenderer）把差异收敛；发布控制器和 Triton 只认 `(model, version)`，所以新增任务类型不用改发布链路。
>
> JD 的三张图里，The Role 要的是在线推理平台，What you'll be doing 要的是数据/训练管线和可复现，Looking for 要的是 serving/性能/K8s/发布治理。我的方案把这三块都落到了具体组件和 SLO，而不是只做一个训练按钮。"

这段话同时回答了：

- 你懂产品抽象（三层）；
- 你懂多任务扩展（TaskSpec/插件）；
- 你懂 JD 的工程重点（推理/数据/发布）；
- 你没有把"隐藏 K8s"误当成"隐藏工程复杂度"。

---

## 7. 结论

| 问题 | 回答 |
| :--- | :--- |
| 你的理解和三张图一致吗？ | **方向一致，约 70%**；用户旅程对，平台能力缺 |
| 用户只需 train/publish/infer 吗？ | **业务用户是**；ML 工程师还需要版本/指标/门禁/灰度/回滚 |
| 平台要支持多任务吗？ | **业务上要**；JD 没明说，但要用 TaskSpec 抽象，不能写死 OCSR |
| 三张图是在要一个多任务训练平台吗？ | **不是**；是在要"在线推理平台 + 数据/训练管线 + 发布可靠性" |
| 最该补的是什么？ | 数据管线、推理性能、SLO/降级、canary/回滚、可观测、配额/成本 |

> 一句话：**用户看到三个按钮，平台背后要有六条能力链；隐藏 K8s 是对的，隐藏工程复杂度是错的。**

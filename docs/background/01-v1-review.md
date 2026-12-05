# BioPulse 方案审核报告（v1 → v2）

> 审核对象：`biopulse_backend_design_spec.md`（131 行）
> 审核基准：JD 截图 3 张（The Role / What you'll be doing / What we're looking for）+ 生产级在线推理平台的工程标准
> 审核日期：2026-12-05
> 结论：**方向正确，但当前不是"可交付的产品方案"，而是"离线数据平台的 PoC 骨架"。按现状无法支撑 JD 中"online model inference platform / high-traffic online systems"的定位。**

---

## 0. 一句话结论

原方案把 80% 的篇幅给了"离线数据 + 编排"，把**训练**压缩成一句"3090 增量训练"，把**推理**压缩成一段"导 ONNX → 编 TRT → Triton 热加载 → Argo 灰度"。而 JD 的岗位名、The Role 三段、Looking for 九条里，有 **6 条直接指向在线推理与服务生命周期**。这不是"补几段"的问题，是**主链路选错了**：真正的主链路应该是

```
数据 → 训练 → 制品 → 门禁 → 发布 → 在线服务 → 观测/回流 → 再训练
```

原方案只把前半段（数据→训练）写厚了，而**后半段（制品→发布→服务→观测）几乎没有设计**，且其中 5 处关键假设与硬件/框架事实不符。

---

## 1. 评分（按"能否作为产品方案落地"打分）

| 维度 | 现状 | 目标 | 主要问题 |
| :--- | :---: | :---: | :--- |
| 离线数据平台（批） | 6.5/10 | 8.5 | 分层/WebDataset/Scaffold Split 有想法，但缺数据模型、版本语义、增量策略的落地细节 |
| 流处理 | 3.0/10 | 8.0 | 只有"难例回流"一条流；缺事件模型、Schema、Exactly-Once、背压、优先级 |
| 训练工程 | 3.5/10 | 9.0 | 无 recipe、无吞吐/显存预算、无 checkpoint/恢复、无评估协议、无实验管理细节 |
| 训练→推理交接 | 2.5/10 | 9.0 | 只有 4 个 bullet；无制品规范、无导出策略、无三层精度门禁、无版本绑定 |
| 在线推理服务 | 1.5/10 | 9.0 | **主链路缺失**：无 API、无 batching、无队列、无容量模型、无降级、无多版本路由 |
| 渐进发布/实验 | 2.0/10 | 8.5 | "Argo Rollouts + ingress-nginx 权重 15%"对 Triton gRPC 不成立；无实验框架 |
| 可观测性 | 3.0/10 | 8.5 | 只有指标名清单；无 SLI/SLO、无 burn-rate、无 trace 结构、无质量监控 |
| 可靠性与容灾 | 2.5/10 | 8.0 | 无故障矩阵、无降级、无备份恢复、单控制面/local-path 无 HA 说明 |
| 安全与合规 | 1.0/10 | 7.5 | 镜像签名/SBOM/网络策略/密钥/审计/病理数据合规全部缺失 |
| 容量与成本论证 | 2.0/10 | 8.0 | 无任何 QPS/延迟/显存/GPU-Hour/成本数字，无法支撑 JD 的 tradeoff 要求 |
| 可复现性 | 4.0/10 | 9.0 | 4 元组不完整；缺驱动/CUDA/TRT/种子/超参/数据过滤条件 |
| 交付计划 | 2.0/10 | 8.0 | 4 周双机从零到灰度不可能；无验收标准、无人力假设、无风险缓冲 |

**综合：3.1/10（产品化视角）→ v2 目标 8.8/10。**

---

## 2. P0 级问题（阻断产品化，必须重写）

### P0-1 在线推理平台整体缺失（最严重）

**证据**：全文只有 §3.5 的 4 步（`L51-L55`）和 §4.2 的第 4 个 task（`L106-L110`）涉及推理，合计约 200 字。

**缺失的能力（逐条对照 JD）**：

| JD 要求 | 现状 | 缺失内容 |
| :--- | :--- | :--- |
| reliable infrastructure for serving models in production | 只有 Triton 部署一句 | 无请求路径、无超时/重试/熔断、无 fallback、无健康检查、无优雅退出 |
| optimizing inference performance | 只有"FP16/INT8" | 无 batching 策略、无 latency/throughput 曲线、无 CUDA graph、无内存池、无 profile 方法 |
| safe, efficient experimentation | 只有 "weight 15" | 无分流键、无曝光日志、无指标口径、无统计功效、无 guardrail |
| models packaged, served, validated, monitored | 只有 MLflow 一行 | 无制品规范、无 signature、无 preprocessing 配置、无版本生命周期 |
| high-traffic online systems | 无 | 无限流、无排队、无优先级、无公平性、无背压、无容量模型 |
| autoscaling | 写了 KEDA 夜间缩容 | 双机单卡场景下 HPA/KEDA 无法水平扩 GPU；未说明真实扩缩边界 |
| observability | 6 个指标名 | 无 SLI/SLO、无 trace、无日志 schema、无质量监控、无告警规则 |

**后果**：面试/评审时无法回答"一个请求从进来到出去经过哪些组件、P99 花在哪、GPU 打满时怎么办、模型坏了怎么降级"这四个必问题。

**修正**：新增 §7 在线推理平台（约 1.2 万字），含 API 契约、Triton 拓扑、动态 batching、优先级队列、缓存、限流、降级、容量模型、压测协议。

---

### P0-2 训练方案不可执行

**证据**：`L15` "3090 增量训练"、`L52` "ML 工程师在 3090 训完模型"、`L85-L92` 只有一个 KPO 壳子，`cmds` 都没有。

**缺失**：
- 模型结构、损失函数、输入分辨率、序列长度、词表；
- 优化器/学习率/调度/warmup/weight decay/EMA/梯度裁剪/AMP 策略；
- batch size 与显存的关系、OOM 时怎么办（grad checkpoint / accumulation / 降分辨率）；
- 单 epoch 时间、总 GPU-Hour、数据规模——没有这些就无法判断"4 周"是否成立；
- checkpoint 策略、断点续训、抢占恢复；
- 评估协议（指标定义、切片、置信区间、显著性检验、错误分类）；
- 增量训练如何避免灾难性遗忘（replay ratio、分层学习率、蒸馏、回归门禁）；
- HPO 预算与早停。

**后果**：ML 工程师拿到文档无法开工；也无法向面试官证明"你真的训过模型"。

**修正**：新增 §5 训练平台（约 1.1 万字），给出完整 recipe、显存/吞吐公式与实测校准方法、评估协议、增量训练策略。

---

### P0-3 跨架构训练的关键假设错误

原文 `L4`、`L30`、`L131`：

> "预留 Node-B 扩展至 双卡 2080 Ti NVLink 44GB（总显存 68GB）"
> "未来 NVLink 44G 启用 `NCCL_P2P_LEVEL=NVL` 跑大 Batch 训练"

**三处错误**：

1. **NVLink 不会把两张 22GB 合并成一张 44GB 卡。** NVLink 提供的是 P2P 带宽与 peer memory access，CUDA 仍然看到两个独立 device（各 22GB）。要"用满 44GB"必须做模型并行 / ZeRO-3 / tensor parallel，且通信量会吃掉收益。把它写成"44GB 可分配显存"是硬伤。
2. **2080 Ti 的 NVLink 是 100 GB/s 双向**（[TechPowerUp 实测](https://www.techpowerup.com/review/nvidia-geforce-rtx-2080-ti-sli-rtx-2080-sli-nvlink/2.html)），约为 PCIe 3.0 x16 的 6 倍，但**双机之间仍是 1/10GbE**（1.25 GB/s 量级）。跨节点 DDP 的 all-reduce 会被网络彻底卡死。
3. **3090（sm_86）与 2080 Ti（sm_75）混合 DDP 不推荐**：编译两份 kernel、FP16/BF16 能力不同、最慢卡拖累全局、调试成本高。正确做法是**训练只在 3090 单卡（必要时单机多卡同架构）**，2080 Ti 专职推理/编译/夜间批处理。

**修正**：§3.3 GPU 资源模型、§5.5 并行策略中明确"训练/推理物理分离"，NVLink 只用于未来同架构双卡推理的 P2P 与模型并行，不承诺 44GB 单卡语义。

---

### P0-4 GPU 共享策略与在线 SLO 直接冲突

原文 `L17`、`L29-L30`：

> "HAMi vGPU + NVIDIA MPS 切分 3090 (24G) / 2080Ti (22G)"
> 3090 上 `14GB 训练 + 8GB 病理 + 2GB 调试` 同卡共存

**问题**：
1. **HAMi 与 MPS 是两套互斥的共享机制**，同时开启有 CUDA context / 拦截层冲突风险，不能当作"叠加增强"直接写进方案（需 PoC；生产建议二选一）。
2. **时间片共享会毁掉 P99**。HAMi 对消费卡走的是"显存配额 + 时间片轮转"，同卡上跑训练时，在线推理的尾延迟会出现数十毫秒到数百毫秒的抖动。JD 明确要求 latency SLO，**在线服务必须独占 GPU**。
3. 24GB 上 `14+8+2` 只是显存账面切分，**算力没有隔离**；训练把 SM 打满时推理仍然饿死。

**修正**：
- **在线推理 GPU 独占**（2080 Ti 整卡给 Triton）。
- 离线训练/批处理用 3090，与在线服务**物理分离**，不做同卡混跑。
- 若未来必须混跑，仅允许"离线任务用 HAMi 切分 + 在线独占"或"夜间批任务 + 日间推理"的**时间维度隔离**，并用 PriorityClass + 抢占而不是同卡时间片。
- 删除"MPS + HAMi 同时开"的表述，改为"二选一 + PoC 验证矩阵"。

---

### P0-5 模型发布机制错误（Argo Rollouts 不能给 Triton 模型做权重灰度）

原文 `L55`：

> "推送至 MinIO Triton 仓库触发热加载，2080 Ti 同卡并存 Stable/Canary 双版本，由 **Argo Rollouts + ingress-nginx** 渐进放量并在 SLA 异常时 10 秒内自动回滚。"

**四个问题**：

1. **Argo Rollouts 管的是 Pod 副本权重，不是模型版本权重。** 你在同一个 Triton 进程里热加载 v1/v2 两个模型版本，Rollouts 根本感知不到，也无法按百分比把流量分给"模型 v2"。
2. **ingress-nginx 是 L7 HTTP 入口，对 Triton gRPC（:8001）支持很弱**；而 Triton 的二进制 tensor 传输、共享内存、流式响应主要走 gRPC。用 nginx 做权重灰度是选错层。
3. **Triton `--model-control-mode=poll` 的"热加载"不是原子发布**：多实例/多副本会短暂看到不同版本；如果仓库里同时有 v1/v2，`version_policy` 的 latest 语义会让"回滚"变成"再改一次仓库"。
4. **没有回滚目标**：回滚到哪个模型版本、engine 文件是否兼容当前 TRT、如何验证回滚后精度——全没定义。

**修正**（§7.3 + §8）：
- **模型版本发布**走"双模型常驻 + 应用层按 key 路由"：Triton 显式 load `ocsr_v1` 与 `ocsr_v2`（两个独立 model name），orchestrator 按 `hash(doc_id) % 100 < weight` 路由；权重存在配置中心，改权重 = 秒级生效，回滚 = 权重归零 + unload。
- **Triton 运行时/镜像升级**才用 Argo Rollouts（且是蓝绿替换 Pod，不是模型灰度）。
- gRPC 流量治理用 Envoy / Istio VirtualService，不用 ingress-nginx 做权重。
- `model_control_mode=explicit` + `/v2/repository/models/{m}/load|unload` + readiness gate，保证发布原子性。

---

### P0-6 没有容量模型，SLO 不可验收

原文 `L54`、`L99`：

> "P99 < 60ms"、"`--max-p99-ms 60`"

**问题**：60ms 没定义边界——是单张裁剪图？整页（含 PDF 渲染）？batch=1 还是 batch=8？是否含网络与排队？在 2080 Ti 上"检测 + Swin-B 编码 + 自回归解码"全链路 60ms 几乎不可能（仅自回归解码的 Python 循环就常超 20ms）。这个数字无法验收，也无法指导压测。

**修正**（§1.3、§7.9）：
- 定义三级 SLO：**模型级**（单 crop、batch≤8、Triton 内部 `nv_inference_request_duration_us`）、**服务级**（API 端到端，含排队/预处理）、**任务级**（整页/整份 PDF，异步）。
- 给出容量公式 + 示例数字 + 压测协议（并发梯度、batch 曲线、soak）。
- 60ms 改为"detector P99 ≤ 10ms、encoder P99 ≤ 15ms、decoder P99 ≤ 45ms（batch≤4）、单 crop 模型级 P99 ≤ 80ms"这种可分解、可归因的口径。

---

### P0-7 无降级与故障恢复设计

**缺失**：GPU XID / ECC / 掉卡、Triton OOM、模型加载失败、MinIO 不可用、PG 故障、Redpanda 故障、节点断电、驱动升级后 engine 不兼容。

**后果**：任意一个发生，服务直接 500，且没有"保底可用"路径。JD 的 "reliability" 无从谈起。

**修正**（§7.11、§10）：
- 故障矩阵（检测信号 → 影响面 → 自动动作 → 人工 runbook）。
- 三级降级：`正常 → 降精度(FP16→INT8 或跳过可选阶段) → 降级到 CPU ONNX（慢但可用）→ 排队转异步 → 快速失败 503 + Retry-After`。
- 模型加载失败时**保留上一版本继续服务**，K8s readiness 不通过，禁止摘除旧 Pod。
- 缓存兜底：相同 `image_sha256 + model_version` 直接命中结果。

---

### P0-8 无请求治理（高流量场景必崩）

**缺失**：限流、并发上限、排队、超时预算、幂等、重试预算、优先级、公平性、批量上传的异步化。

**后果**：一次批量上传 1 万页 PDF 会把在线交互请求全部堵死；客户端重试会放大 3 倍流量；大图会打爆显存。

**修正**（§7.8）：
- API 网关令牌桶（按 tenant/key）+ 并发信号量 + Envoy local rate limit。
- **双通道**：交互式（同步，2.5s 预算）与批量（202 + job + webhook），物理隔离队列。
- Triton 动态批处理的 `priority_levels=2`，交互=1、批量=0，配合 `queue_policy` 超时拒绝。
- `Idempotency-Key` + Redis 去重 24h；重试只对幂等 GET/查询，推理不盲目重试。
- 超时预算逐级递减（API 2.5s → orchestrator 2.3s → Triton 1.8s → 单模型 0.8s）。

---

### P0-9 数据/模型质量没有在线闭环

原文只有离线 PSI 与"置信度 < 0.85 回流"（`L49`）。

**缺失**：在线 RDKit 合法率、InChIKey 与参考值比对、置信度分布漂移、SMILES 长度分布、编辑率（用户改了多少）、按来源/版式切片的质量、漂移检测的具体算法与阈值、告警到人的链路。

**修正**（§9.5）：
- 在线质量指标与业务指标打通（化学家返工率、单页处理时长、每页成本）。
- 漂移检测：PSI（分桶）+ KS + 嵌入空间 MMD（可选），按天/周窗口，阈值分级。
- 质量回归门禁：每周用 2k 条人工复核样本做一次"线上模型 vs 冠军"盲测。

---

### P0-10 可复现性 4 元组不完整

原文 `L121`：`minio_dataset_commit + git_sha + container_image_digest + airflow_run_id`。

**缺失**：GPU 型号/驱动/CUDA/cuDNN/NCCL/TRT 版本、随机种子与确定性开关、完整超参、tokenizer/词表哈希、数据过滤与采样条件、评估脚本版本、校准集 ID。

**后果**：三个月后无法复现同一指标；TRT 升级后无法解释掉点。

**修正**（§6.1、§5.7）：完整的 `reproduction manifest` schema + 一键复现命令 + "同 manifest 必须产出同指标（±容差）"的验收。

---

### P0-11 4 周计划不可行，且无验收标准

原文 `L126-L131`。以 2 人团队计：底座 1 周 + 批流 1 周 + Airflow 1 周 + 灰度 1 周，**没有任何时间给训练、数据标注、精度调试、压测、故障演练**，而训练与精度调试通常占总工期 40% 以上。

**修正**（§15）：给出 **12 周（3 人）/ 8 周（单人 MVP）** 两条路径，每个里程碑有可量化验收标准（DoD），并显式列风险缓冲。

---

## 3. P1 级问题（不阻断上线，但会被追问）

| # | 问题 | 证据 | 影响 | v2 修正 |
| :--- | :--- | :--- | :--- | :--- |
| P1-1 | Airflow 选型无论证，KPO 失败处理缺失 | `L15`、`L69-L113` | GPU 长任务 OOMKilled/节点 NotReady/孤儿 Pod 无处理；Airflow 不适合百万级 fan-out | §2.5 ADR-1；Airflow 只做阶段编排，per-document fan-out 交给 Argo Workflows / Ray Job；KPO 补 `on_finish_action`、`reattach_on_restart`、`retries`、`active_deadline_seconds` |
| P1-2 | Training-Serving Skew 只靠"复用代码" | `L39-L41` | cv2/PIL/nvJPEG 解码像素级差异、插值差异、颜色空间差异会让离线/在线不一致 | §7.5 参考实现 + golden fixtures + 位级/近位级一致性测试；预处理固定为同一实现（CPU 参考实现 + GPU 加速版对照） |
| P1-3 | 数据版本化"PostgreSQL 快照表/LakeFS"二选一未定 | `L14` | 双写不一致、无法回答"模型用了哪些样本" | §4.4 选 **Iceberg（快照 + tag）** 作为表数据版本，对象层用内容寻址 + 对象锁；LakeFS 作为可选替代并写 ADR |
| P1-4 | Flink Exactly-Once/DLQ 语义不清 | `L64` | 重复写 PG、丢事件、checkpoint 与 sink 不一致 | §4.3 幂等 upsert（`event_id` 唯一键）+ at-least-once，2PC 作为可选；DLQ 带原始 payload + 失败原因 + 重放工具 |
| P1-5 | 流处理只有难例回流，没有统一事件模型 | `L48-L50` | 无法支撑"batch + stream 统一底座"的 JD 要求 | §4.3 定义 8 类领域事件、topic 规划、Protobuf Schema、兼容性策略、分区/保留期 |
| P1-6 | 无多租户/优先级/配额 | 全文 | 病理与 OCSR 抢卡；批量任务挤掉交互 | §3.2 命名空间 + ResourceQuota + PriorityClass + 抢占；§7.10 多模型配额 |
| P1-7 | 安全合规空白 | 全文 | 镜像投毒、横向移动、密钥硬编码、病理数据合规风险 | §12 供应链签名、网络策略、密钥、桶策略、审计、数据分级 |
| P1-8 | 测试只到 pytest | `L120` | 没压测/影子/混沌，SLO 无法证明 | §14 五层测试 + shadow replay + chaos + 升级矩阵 |
| P1-9 | 指标口径与业务价值脱节 | `L119` | "准确率"未定义；无法判断模型是否值得上线 | §5.9 指标分层（字符级/分子级/业务级）+ 置信区间 + 切片 |
| P1-10 | 量化无校准/敏感度/门禁 | `L53` | INT8 掉点不可控，可能上线即事故 | §6.5 PTQ 校准集、逐层敏感度、混合精度、QAT 备选、门禁阈值 |
| P1-11 | 模型打包无规范 | `L52` | 权重/tokenizer/阈值/预处理版本错配 | §6.1 制品目录 + manifest + signature + 哈希 |
| P1-12 | 缓存 / 内核优化缺失（JD 明文） | `L16` | 无法回答 "caching / GPU kernel optimization" | §7.7 结果缓存/模型缓存/negative cache；§11.3 TRT tactic、CUDA graph、算子融合、KV cache |

---

## 4. P2 级问题（打磨项）

1. **术语不统一**：`dataset_commit` 与 `minio_dataset_commit` 混用；"4 阶段"与 DAG 里 4 个 task 的边界不一致（Stage 3 的"Graph Decoder"与 Stage 2 的检测职责重叠）。
2. **无 API 契约与版本化**（`/v1`、错误码、向后兼容）。
3. **无成本模型**：GPU 折旧、电费、存储、流量、$/千页、$/千次推理。
4. **无 on-call/runbook/事故复盘**流程。
5. **无 ADR**：关键选型（Airflow vs Flyte、Triton vs TorchServe、Iceberg vs LakeFS、Redpanda vs Kafka）没有 tradeoff 记录，无法体现"technical direction"。
6. **无数据保留/GC 策略**：原始 PDF、裁剪图、预测日志、trace 的 TTL。
7. **无许可与合规**：专利数据来源许可、病理图像脱敏与留存。
8. **监控自身成本**：Prometheus 高基数（model_version × tenant × endpoint）会打爆，需要 label 规范与 recording rules。
9. **`max_p99_ms=60` 作为 CLI 参数**：没有并发度、batch、数据集定义，参数无意义。
10. **"4 阶段拆分"与"端到端 60ms"矛盾**：4 次跨 Pod 调用 + 对象存储往返本身就超过 60ms，需要明确同步链路不落地对象存储。

---

## 5. 技术与事实性纠错清单（评审时最容易被抓）

| # | 原文表述 | 问题 | 正确表述 |
| :--- | :--- | :--- | :--- |
| F-1 | "双卡 2080 Ti NVLink 44GB（总显存 68GB）" | NVLink 不合并显存 | 仍是 2×22GB 独立设备；NVLink 100 GB/s 双向仅提供 P2P 带宽，要用满需模型并行/ZeRO，且收益受通信限制 |
| F-2 | "NVLink 44G 跑大 Batch 训练" | 双机跨节点 + 混合架构 | 训练只在 3090；跨节点 1/10GbE 不支持 DDP；未来双 2080 Ti NVLink 只适合**推理侧**模型并行或大 batch 单机实验 |
| F-3 | "HAMi vGPU + NVIDIA MPS 切分" | 两者机制冲突，且破坏 P99 | 二选一；在线推理独占 GPU；混跑用时间维度隔离 + PriorityClass 抢占 |
| F-4 | "Argo Rollouts + ingress-nginx 渐进放量 Triton 模型" | 层级错配 | 模型版本用双 model name + 应用层 key 路由；gRPC 用 Envoy/Istio；Rollouts 只管 Pod/运行时升级 |
| F-5 | "P99 < 60ms" | 无边界、不可验收 | 分模型/分阶段/分 batch 定义，并区分同步与异步链路 |
| F-6 | "Exact-Match 掉点 < 0.3%" | 生成式任务上过严且噪声大 | 分层：RDKit 合法率、InChIKey 匹配率、canonical SMILES 精确率、Tanimoto；用 bootstrap 95% CI 下界判定 |
| F-7 | "TRT engine 3090 导出 → 2080Ti 编译" | 表述对，但缺关键约束 | engine 与 **GPU 架构 + TRT 版本（+ 插件/驱动）** 绑定；每次升级必须重建并重跑门禁；3090 若也要服务必须单独编 sm_86 引擎 |
| F-8 | "WebDataset 128MB" | 拍脑袋，无计算 | 按"总样本 × 单样本大小 ÷ 目标 shard 数"计算；给出 256MB/2k shard 的示例与随机读放大分析 |
| F-9 | "Pandera 做 PSI/泄漏" | Pandera 只做 schema/统计约束 | PSI/KS/泄漏检测需独立统计组件（Spark 聚合 + 阈值服务） |
| F-10 | "KEDA 夜间缩容 2080Ti 推理" | 单卡无法水平缩容 | KEDA 扩的是 CPU 编排层与批处理 worker；GPU 侧是"实例组数量/模型常驻策略/时间窗开关"，并说明冷启动代价 |
| F-11 | "KubernetesPodOperator 跑 4 阶段" | 缺失败语义 | 补 `on_finish_action=delete_pod`、`reattach_on_restart=True`、`retries`、`active_deadline_seconds`、`pod_template_file` |
| F-12 | "单控制面 + local-path" | 无 HA，PV 节点绑定 | 明确 SPOF 与 RPO/RTO；etcd 每日快照；PV 用 nodeAffinity 固定；给出升级/恢复 runbook |

---

## 6. JD 覆盖度矩阵（逐条）

> 覆盖度 = 原方案对该条的可证明支撑程度（0-100%），括号内为 v2 目标。

| # | JD 要求 | 原方案对应内容 | 覆盖 | 差距 |
| :---: | :--- | :--- | :---: | :--- |
| 1 | batch + stream big data（Flink/Spark/Ray） | Redpanda/PyFlink/PySpark/KubeRay | 55% (90%) | 流只有难例回流；缺事件模型、Exactly-Once、背压、Ray 具体用法 |
| 2 | large-scale data pipelines → training datasets | Bronze/Silver/Gold、WebDataset、Scaffold Split | 60% (92%) | 缺数据模型 DDL、版本语义、增量策略、去重/负采样、标注 QC |
| 3 | orchestration（Flyte/Airflow） | Airflow KPO 4 阶段 | 50% (90%) | 选型无论证、失败处理缺失、fan-out 方案缺失、无数据感知调度 |
| 4 | reproducibility & observability & automated testing | 4 元组、Pandera、CI pytest | 35% (90%) | 无完整 manifest、无 SLO/告警/trace、无负载/影子/混沌测试 |
| 5 | performance & resource utilization | AQE、RocksDB、Ray 预取、HAMi | 45% (88%) | 无数字、无 profile 方法、GPU 共享策略与 SLO 冲突 |
| 6 | partner with ML engineers | MLflow + 1 行 SDK | 40% (90%) | 无制品规范、无自助发布、无实验对比、无交接 SLA |
| 7 | architectural improvements / scalable / reliable / cost-efficient | 增量计算、DLQ、KEDA、$/万页 | 45% (88%) | 无成本模型细节、无容灾、无 ADR |
| 8 | **online model inference platform** | 一段 Triton 部署 | **10% (92%)** | 主链路缺失（见 P0-1） |
| 9 | **serving frameworks（Triton/TorchServe/Ray Serve）** | 只提 Triton | **20% (90%)** | 无选型对比、无 ensemble/BLS、无 Python backend、无版本策略 |
| 10 | **inference optimization（batching/compile/quant/GPU kernels/caching/runtime tuning）** | INT8/FP16 一句 | **15% (90%)** | 无 batching 参数、无 CUDA graph、无 tactic、无 KV cache、无缓存层 |
| 11 | **distributed systems / K8s / autoscaling / reliability / observability** | K8s/KEDA/DCGM 名词 | **30% (88%)** | 无扩缩边界、无故障矩阵、无 SLO、无 trace |
| 12 | **strong Python** | 大量 Python 片段 | 70% (95%) | 缺工程化（类型、测试、打包、lint） |
| 13 | **PyTorch + deployment lifecycle** | 提到 PyTorch/TorchServe | **25% (92%)** | 无导出/打包/验证/serving lifecycle 细节 |
| 14 | **safe rollout / canary / A/B / rollback** | Argo 15% 权重 | **15% (90%)** | 机制错误、无实验框架、无自动回滚判据 |
| 15 | **latency/throughput/reliability/scalability/cost tradeoffs** | 无数字 | **10% (90%)** | 无容量模型、无压测、无成本核算 |
| 16 | **lead technical direction without authority** | 无 | **0% (85%)** | 无 ADR、无 roadmap、无跨团队接口契约、无评审机制 |

**结论**：原方案在 1/2/5 三条"离线侧"能拿 50-60 分，但在 8-16 这 9 条"在线侧"平均不到 20 分——而 JD 的重心恰恰在在线侧。

---

## 7. 与原方案相比，v2 的 10 个结构性变化

| # | 变化 | 原因 |
| :---: | :--- | :--- |
| 1 | 把"在线推理平台"提升为与"数据平台"并列的一等公民（§7，约 1.2 万字） | JD 岗位定义 |
| 2 | 训练从"一句话"扩成完整 recipe + 预算 + 评估协议（§5） | 原方案无法开工 |
| 3 | 新增"模型发布"独立章节（§6），三层层精度门禁 + 制品规范 | 训练→推理的真正交接点 |
| 4 | 模型版本与运行时版本解耦；双 model name + key 路由 | 修正 Argo/Triton 灰度机制 |
| 5 | GPU 策略改为"训练/推理物理分离，在线独占" | 修正 HAMi/MPS/P99 冲突 |
| 6 | 新增 SLO/容量模型/压测协议（§1.3、§7.9、§11） | JD 的 tradeoff 要求 |
| 7 | 新增故障矩阵 + 三级降级 + 备份恢复（§7.11、§10） | 可靠性 |
| 8 | 新增渐进发布与实验框架（§8）：shadow → canary → A/B | safe rollout 要求 |
| 9 | 新增 ADR、风险登记册、12 周/8 周双路径交付计划（§2.5、§15、§16） | technical direction |
| 10 | 补齐安全、成本、CI/CD、测试矩阵（§12-§14） | 产品化缺口 |

---

## 8. 建议的取舍（必须做，但别一次做完）

**MVP（8 周，单人可交付）——先证明主链路**

1. 单模型（detector + OCSR）、单卡（2080 Ti）Triton 服务；
2. 同步 API + 异步 job + 结果缓存；
3. 3090 训练 recipe + MLflow + 三层精度门禁；
4. 双 model name 的 canary（5%→100%）+ 一键回滚；
5. SLO 看板 + 3 条关键告警 + 压测报告；
6. 数据侧只做"PDF→裁剪→WebDataset→Scaffold Split"最小闭环。

**第二阶段（+4 周）——补齐 JD 的"平台感"**

7. Flink 难例回流 + 主动学习；
8. Iceberg 版本化 + 数据门禁；
9. 多模型（病理）与配额；
10. shadow + A/B + 漂移监控；
11. 故障演练 + 备份恢复；
12. 成本看板。

**明确不做（写进非目标）**：多机分布式训练、跨云 burst、实时视频流、在线学习（只做准实时再训练）、自研推理框架。

---

## 9. v2 的验收清单（Definition of Done）

- [ ] 任意一个线上请求，能在 Jaeger 里看到 gateway → orchestrator → Triton → 子模型的完整 span，且耗时之和 ≈ 端到端延迟。
- [ ] `perf_analyzer` 报告：batch=1/4/8 的 P50/P90/P99 与吞吐曲线，且满足分级 SLO。
- [ ] 模型 v2 以 5% 灰度上线，精度门禁不通过时**自动**在 10 秒内回滚到 v1（有演练记录）。
- [ ] 拔掉 MinIO / 杀掉 Triton / 触发 GPU XID，服务分别进入既定降级路径，无 5xx 雪崩（有 chaos 记录）。
- [ ] 用 `run_id` 能在 30 分钟内完整复现训练指标（同 manifest，指标在 ±容差内）。
- [ ] 任一数据集版本可回答：包含哪些样本、过滤条件、切分哈希、被哪些模型使用。
- [ ] 成本看板能给出 $/千页、$/千次推理、GPU 利用率与闲置时长。
- [ ] 新模型从注册到灰度平均耗时 < 2 小时，且全程无需人工改 YAML。

---

## 10. 给作者的 5 条写作建议

1. **每个方案后面加一句"为什么不是另一个"**——这是 senior/staff 信号，比堆技术名词有效。
2. **每个数字都要有出处或公式**（"128MB"、“60ms”、“0.3%”都要能算）。
3. **区分"已实现 / 已验证 / 计划中"**，不要用完成时写假设。
4. **画出请求路径与数据路径两张图**，评审时 80% 的追问都在这两张图上。
5. **把"失败时怎么办"当成一等公民**——在线系统的水平主要看故障路径。

---

> 配套文档：`docs/biopulse_backend_design_spec_v2.md`（完整方案）、`docs/03_train_to_serve_pipeline.md`（训练→在线推理发布管道）、`docs/04_multi_tenant_and_scheduling.md`（多用户/资源切割/抢占）、`docs/05_product_form_and_stack.md`（产品形态与技术栈）、`docs/06_product_vs_jd.md`（理解与 JD 对齐/多任务抽象）、`reference/`（Triton/API/DAG/门禁/发布控制器骨架）。

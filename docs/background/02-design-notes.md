# BioPulse ML Platform — 在线推理与批流一体数据平台设计 Spec v2

> **文档版本**：v2.0（2026-12-05）
> **替代**：`biopulse_backend_design_spec.md` v1（131 行）
> **审核意见**：见 `docs/00_review.md`
> **运行环境**：本地物理 Ubuntu Server 双机 + 原生 Kubernetes + 开源 Airflow + 容器版 MinIO
> **硬件底座**：Node-A `RTX 3090 24GB (sm_86)`；Node-B `RTX 2080 Ti 22GB 魔改 (sm_75)`；预留 Node-B 双 2080 Ti NVLink
> **核心业务**：OCSR（专利/文献分子图检测、拓扑重建、SMILES 校验），兼顾病理图像分类
> **本文重点**：把 v1 中"一句话带过"的**训练工程**与"几乎没有"的**在线推理平台**补成可施工、可验收、可运维的完整设计

---

## 阅读指南

| 你是 | 先读 | 再读 |
| :--- | :--- | :--- |
| 技术负责人 / 面试评审 | §0 变更摘要、§2 总体架构、§7 在线推理、§15 交付计划 | §5、§6、§10、§16 |
| ML 工程师 | §5 训练平台、§6 模型发布 | §4 数据平台、§9 可观测性 |
| 平台 / SRE | §3 基础设施、§7.11 降级、§10 可靠性、§14 CI/CD | §11 性能、§12 安全 |
| 产品 / 业务 | §1.1 场景、§1.3 SLO、§8 实验、§13 成本 | — |

**约定**：文中所有数字分三类——`【实测】`、`【估算，需校准】`、`【目标/SLO】`。v1 的问题之一就是把估算写成了结论，v2 全部显式标注。配置与代码为**可执行骨架**，完整实现见 `reference/`。

---

## 目录

| 章节 | 内容 | 适合谁 |
| :--- | :--- | :--- |
| §0 | 相对 v1 的 10 个结构性变更 | 所有人 |
| §1 | 业务场景、P0/P1 能力、SLO、非目标、术语 | 产品/负责人 |
| §2 | 分层架构、同步/异步/离线路径、8 个 ADR | 所有人 |
| §3 | 物理拓扑、K8s、GPU 资源模型、存储、镜像供应链 | SRE/平台 |
| §4 | 数据模型、Spark 批处理、Flink 流处理、版本化、数据门禁、主动学习 | 数据/ML |
| §5 | **训练平台**：模型结构、recipe、显存/吞吐预算、并行、评估、增量训练 | ML |
| §6 | **模型发布**：制品规范、ONNX、TRT、量化、三层精度门禁、性能门禁 | ML Infra |
| §7 | **在线推理**：API、Triton、batching、缓存、限流、降级、扩缩、容量模型 | 所有人 |
| §8 | Shadow / Canary / A/B / 回滚演练 | ML Infra/产品 |
| §9 | SLI/SLO、指标字典、日志、Trace、漂移、告警、看板 | SRE/ML |
| §10 | 单点分析、备份恢复、升级策略、事故响应 | SRE |
| §11 | 延迟预算、剖析方法、优化清单、权衡曲线 | 性能 |
| §12 | 威胁模型、供应链、网络、密钥、数据分级、审计 | 安全 |
| §13 | 成本构成、单位成本、FinOps 动作、成本看板 | 负责人 |
| §14 | CI/CD、测试矩阵、GitOps | 工程 |
| §15 | 12 周计划 / 8 周单人 MVP / 验收标准 | 负责人 |
| §16 | 风险登记册（14 项） | 负责人 |
| §17 | 参考实现索引、DoD、关键数字、JD 对照 | 所有人 |
| §18 | 下一步建议 | 负责人 |

---

## 0. 相对 v1 的变更摘要

| # | v1 | v2 | 原因 |
| :---: | :--- | :--- | :--- |
| 1 | 推理 = 一段"Triton 热加载 + Argo 灰度" | 独立 §7（约 1.2 万字）：API、batching、优先级、缓存、降级、扩缩、容量模型 | JD 主体是在线推理平台 |
| 2 | 训练 = "3090 增量训练" | 独立 §5：recipe、显存/吞吐预算、并行策略、评估协议、增量训练 | 无法开工 |
| 3 | 发布 = 4 个 bullet | 独立 §6：制品规范、导出策略、TRT、量化、三层门禁 | 训练→推理的真实交接点 |
| 4 | HAMi + MPS 同卡切分训练/推理 | 训练与推理**物理分离**，在线独占 GPU | 时间片共享破坏 P99；两套机制冲突 |
| 5 | 双 2080 Ti NVLink "44GB 可分配" | 仍是 2×22GB；NVLink 只提供 P2P 带宽 | 事实性错误 |
| 6 | Argo Rollouts 给 Triton 模型做权重灰度 | 模型版本 = Triton `model_version` + 应用层 key 路由；Rollouts 只管运行时升级 | 层级错配 |
| 7 | P99 < 60ms | 三级 SLO + 分阶段延迟预算 + 压测协议 | 不可验收 |
| 8 | 4 周 | 12 周（3 人）/ 8 周（单人 MVP）+ DoD | 不现实 |
| 9 | 无故障/降级/备份/安全/成本 | §7.11、§10、§12、§13 | 产品化缺口 |
| 10 | 无选型论证 | §2.5 ADR + §16 风险登记册 | staff 级"technical direction" |

---

## 1. 业务目标、SLO 与约束

### 1.1 业务场景与用户旅程

**主场景：专利/文献分子结构提取（OCSR）**

| 步骤 | 用户动作 | 系统行为 | 延迟期望 |
| :---: | :--- | :--- | :--- |
| 1 | 化学家上传单页截图 / 框选分子图 | 同步识别，返回 SMILES + 置信度 + bbox | 秒级（交互） |
| 2 | 上传整份 PDF（几十~几百页） | 返回 `202 + job_id`，后台流水线处理，webhook 通知 | 分钟级（异步） |
| 3 | 在标注工作台复核低置信度结果 | 人工修正 SMILES，写回 `feedback` | — |
| 4 | 批量回溯历史专利 | 夜间批任务，低优先级，可被在线流量抢占 | 小时级（批） |
| 5 | 管理员查看模型版本、指标、成本 | 看板 + 灰度控制台 | — |

**副场景：病理图像分类**——与 OCSR 共享平台，但**独立队列、独立配额**，避免互相挤占（§7.10）。

### 1.2 产品能力清单

| 优先级 | 能力 | 说明 |
| :---: | :--- | :--- |
| P0 | 单图同步识别 API | 返回 canonical SMILES、InChIKey、置信度、bbox、各阶段耗时 |
| P0 | PDF 异步任务 API | 上传→排队→分页处理→聚合结果→webhook/轮询 |
| P0 | 模型版本管理 + 灰度 + 一键回滚 | 双版本常驻、按 key 分流、guardrail 自动回滚 |
| P0 | 结果缓存与幂等 | 相同图片 + 模型版本秒回；重复提交不重复计费 |
| P0 | 训练→发布自动化流水线 | 数据门禁→训练→导出→编译→精度/性能门禁→注册→灰度 |
| P1 | 难例回流 + 主动学习 | 低置信度/非法结构自动入标注队列 |
| P1 | 在线质量与漂移监控 | RDKit 合法率、置信度分布、输入漂移 |
| P1 | A/B 实验 | 分流、曝光日志、代理指标、人工盲评 |
| P2 | 多租户配额与计费 | 按 tenant 限流、用量统计、成本分摊 |
| P2 | 病理模型接入 | 同一 Triton、独立 model + 队列 |

### 1.3 非功能需求（SLO / SLI）

**容量假设（需在 W1 与业务确认，标 `TBC`）**

| 项 | 假设值 | 备注 |
| :--- | :--- | :--- |
| 日处理页数 | 150,000 页/天 | 峰值系数 3× |
| 每页分子图数 | 5 个（均值） | 决定 decoder 调用量 |
| 日处理 crop 数 | 750,000 | 峰值 ~26 crop/s |
| 在线交互请求 | 5 QPS 均值，20 QPS 突发 | 与批任务共享 GPU |
| 原始 PDF 存量 | 50,000 份（约 250GB） | 年增 2× |
| 标注样本 | 180,000 crop（train 150k / val 15k / test 15k） | 另 40k 无标注 |

**SLO（按月统计，双机单卡现实值）**

| 层级 | SLI | 目标 | 测量点 |
| :--- | :--- | :--- | :--- |
| 服务可用性 | 非 5xx 请求占比 | **99.5%**（月停机 ≤ 3.6h） | Envoy access log |
| 交互延迟 | 单 crop API 端到端 P95 / P99 | **350ms / 800ms** | orchestrator histogram |
| 页面延迟 | 单页（含渲染+5 crop）P95 / P99 | **2.5s / 4.0s** | orchestrator |
| 模型延迟 | detector P99 | **≤ 10ms**（batch ≤ 8） | Triton `nv_inference_request_duration_us` |
| 模型延迟 | encoder P99 | **≤ 15ms**（batch ≤ 16） | 同上 |
| 模型延迟 | decoder P99 | **≤ 45ms**（batch ≤ 4，beam=3） | 同上 |
| 流水线 | 单 crop 模型级 P99 | **≤ 80ms** | 三个模型 + 前后处理 span 之和 |
| 异步任务 | 100 页 PDF 完成 P95 | **≤ 10min**（普通优先级） | job 表 |
| 排队 | 交互请求队列等待 P95 | **≤ 30ms** | orchestrator |
| 质量 | 线上 RDKit 合法率 | **≥ 99.5%** | 在线采样 |
| 质量 | 与人工复核一致率 | **≥ 96%** | 每周盲评 2k |
| 发布 | 灰度回滚生效时间 | **≤ 10s** | 演练 |
| 数据新鲜度 | 难例回流到标注队列 | **≤ 5min** | Flink lag |
| 冷启动 | Triton 重启到 ready | **≤ 90s** | probe 时间 |

> **口径说明**：模型级 P99（80ms）只统计 Triton 内部推理；API 级 P99（800ms）还包含上传、TLS、鉴权、排队与客户端网络，因此两者不可直接比较。异步任务按批处理优先级调度，单页预算可放宽到 ~6s（100 页 / 10min），不要用同步 SLO 去卡异步链路。

> **为什么是 99.5% 而不是 99.9%**：单控制面 + 单 GPU + 单 MinIO 的物理拓扑不具备 99.9% 的基础（年停机 8.7h 需要至少冗余控制面与双 GPU 热备）。写 99.9% 是不诚实的；99.5% 是这套硬件能承诺的上限，且需配合 §10 的降级路径。若要 99.9%，必须增加第三台节点/第二张推理卡（见 §13 成本）。

**错误预算策略**：月度预算 3.6h。1h 窗口燃烧率 > 14.4×（即 1h 内用掉 2% 月预算）→ 自动冻结所有发布；> 6× 持续 6h → 触发复盘。

### 1.4 约束与非目标

**约束**

- 只有 2 台物理机、2 张消费级 GPU，总显存 46GB，无 MIG、无 RDMA。
- 2080 Ti 为魔改 22GB，驱动稳定性风险高于常规卡（见 §16 R-1）。
- 无云上弹性；所有容量必须本地规划。
- 训练与推理必须共享同一套存储与镜像仓库。

**非目标（明确不做）**

| 不做 | 原因 |
| :--- | :--- |
| 多机分布式训练 | 1/10GbE 无 RDMA，all-reduce 不可行 |
| 跨架构（sm_86+sm_75）混合 DDP | 内核双份、最慢卡拖累、收益为负 |
| 在线学习 / 实时梯度更新 | 风险高、收益低；只做准实时再训练（小时级） |
| 自研推理框架 | 用 Triton，把精力放在编排与质量 |
| 跨云 burst / 多云 | 当前阶段无此需求 |
| 视频流实时识别 | 业务不存在 |
| 多模态大模型推理 | 显存与场景都不匹配 |

### 1.5 术语

| 术语 | 含义 |
| :--- | :--- |
| crop | 从页面裁出的单个分子图区域 |
| page | PDF 的一页渲染图 |
| golden set | 固定的 5,000 条人工确认样本，用于精度门禁与回归 |
| engine | TensorRT 序列化后的 `.plan` 文件，与 GPU 架构 + TRT 版本绑定 |
| artifact | 一次发布的完整模型制品（权重+配置+manifest+engine） |
| champion / challenger | 当前生产模型 / 待上线模型 |
| guardrail | 灰度期间自动判定是否回滚的指标规则 |
| skew | 训练与推理预处理/分布不一致 |
| PSI | Population Stability Index，分布漂移指标 |

---

## 2. 总体架构

### 2.1 分层架构

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 接入层      Envoy (TLS/mTLS, 限流, 路由, 超时)  ←  ingress / LB               │
├──────────────────────────────────────────────────────────────────────────────┤
│ 服务层      ocsr-api (FastAPI)          job-worker (Celery/Arq)              │
│             - 同步识别 / 异步任务         - 批量 PDF 分页 / 聚合 / webhook     │
│             - 幂等 / 缓存 / 优先级         - 重试 / 死信                       │
├──────────────────────────────────────────────────────────────────────────────┤
│ 模型执行层  Triton (独占 2080 Ti)                                            │
│             ├─ ocsr_detector  (TRT, sm75, FP16/INT8)                         │
│             ├─ ocsr_encoder   (TRT, sm75, FP16)                              │
│             ├─ ocsr_decoder   (PyTorch/Python backend, KV cache, beam=3)     │
│             └─ pathology_vit  (TRT, 夜间/低优先)                              │
├──────────────────────────────────────────────────────────────────────────────┤
│ 编排层      Airflow (阶段编排/门禁/定时)   Argo Workflows (per-doc fan-out)   │
│             Argo Rollouts (运行时升级)     KEDA (CPU worker 扩缩)             │
├──────────────────────────────────────────────────────────────────────────────┤
│ 数据层      MinIO (Bronze/Silver/Gold/Models)  PostgreSQL (元数据/实验/任务)  │
│             Iceberg on MinIO (表快照/版本)      Redis (缓存/队列/权重)        │
│             Redpanda (事件总线/Schema Registry)                              │
├──────────────────────────────────────────────────────────────────────────────┤
│ 计算层      Spark Operator (批)   Flink Operator (流)   Ray (Data/HPO)       │
├──────────────────────────────────────────────────────────────────────────────┤
│ 平台层      K8s / HAMi(仅离线) / DCGM / Prometheus / Grafana / Loki / Tempo  │
│             MLflow (Tracking/Registry) / Harbor / cosign / Trivy             │
└──────────────────────────────────────────────────────────────────────────────┘
```

**关键原则**

1. **数据面与控制面分离**：在线请求不经过 Airflow/Flink；Airflow 只做离线编排，Flink 只做异步事件处理。**绝不能让 Flink 在热路径上**。
2. **训练与推理物理分离**：3090 训练，2080 Ti 推理。跨节点只传制品（几十 MB），不传梯度。
3. **单一事实来源**：模型版本以 MLflow Registry 为准；部署状态以 Triton 仓库 + Redis 权重为准；数据版本以 Iceberg snapshot 为准。
4. **一切可回滚**：模型、配置、镜像、数据版本都有明确的回滚目标。

### 2.2 请求路径（同步）

```
Client
  │ HTTPS (Idempotency-Key, X-Priority, Authorization)
  ▼
Envoy ──► ocsr-api (FastAPI, 2~4 uvicorn workers)
             │ 1. 鉴权/配额/限流 (Redis token bucket)
             │ 2. 参数校验 (尺寸/格式/像素上限)
             │ 3. 结果缓存查询 (key = sha256(image)+model_version)
             │ 4. 优先级入队 (asyncio.Semaphore + 优先级队列)
             ▼
        tritonclient.grpc (共享 channel, keepalive)
             │ 5. detector.predict(page)         → bboxes
             │ 6. crop + 几何校正 (CPU/GPU)
             │ 7. encoder.predict(crops)          → features (batched)
             │ 8. decoder.predict(features)       → SMILES tokens (batched)
             │ 9. RDKit canonicalize + validate   (进程池, 超时保护)
             ▼
        10. 写缓存 / 写预测日志(异步) / 返回 JSON
```

**同步路径严禁做的事**：不落对象存储、不调 Airflow、不写 PG（预测日志走异步队列）、不做完整 PDF 渲染（只接受单页图像）。

### 2.3 请求路径（异步）

```
POST /v1/jobs (PDF, 100MB 上限)
  → 对象存储 bronze/uploads/{job_id}.pdf
  → PG jobs(status=queued)
  → Redpanda ocsr.job.created
  → job-worker 消费:
      拆分页 → 每页调用内部 /v1/internal/pages (低优先级)
      → 聚合 → gold/predictions/{job_id}.jsonl
      → 更新 job 状态 → webhook / 轮询
```

**背压**：worker 并发受令牌控制（`MAX_INFLIGHT_PAGES`）；队列深度 > 阈值时停止拉取，让 Redpanda 积压而不是打爆 GPU。

### 2.4 数据路径（离线）

```
专利 PDF ──► Spark 渲染(300DPI) ──► 版面分类 ──► 区域检测 ──► 裁剪 ──► 去重(phash)
   │                                                                     │
   └──► bronze/raw_pdf          silver/pages        silver/crops ────────┘
                                                          │
                                            Iceberg: page_index / crop_index / label
                                                          ▼
                              Scaffold Split + 专利族切分 + 泄漏检查
                                                          ▼
                              WebDataset shards (256MB) + wids index → gold/datasets/{version}
                                                          ▼
                                             训练 (3090) ──► MLflow ──► 制品
```

### 2.5 关键设计决策（ADR 索引）

| ADR | 决策 | 备选 | 结论与理由 |
| :--- | :--- | :--- | :--- |
| ADR-1 | 编排：**Airflow 管阶段，Argo Workflows 管 fan-out，Flink 管事件** | 全 Airflow；Flyte；全 Argo | Airflow 的调度/重试/回填/UI 生态成熟，但百万级 task instance 会压垮 scheduler；Argo 适合 per-document 扇出；Flyte 类型化好但团队学习成本高、与现有 Airflow 运维重复。**三者各司其职，边界清晰** |
| ADR-2 | 推理：**Triton** | TorchServe；Ray Serve；自研 | Triton 的 dynamic batching/多框架/ensemble/优先级/指标最完整；TorchServe 对多模型与 TRT 支持弱；Ray Serve 适合组合与 Python 编排，但 GPU 利用率与延迟不如 Triton，且引入第二套运行时。**Ray Serve 仅用于离线批量推理** |
| ADR-3 | 表版本：**Iceberg on MinIO** | LakeFS；Delta；Hudi | Iceberg 快照 + tag 可直接当 dataset version，Spark/Flink 双写支持好；LakeFS 对对象层更通用但会引入第二套版本语义；Delta 与 Flink 集成较弱 |
| ADR-4 | 事件总线：**Redpanda** | Kafka；NATS；RabbitMQ | 单二进制、无 ZK、运维成本低；Kafka 协议兼容，Flink 可直接消费；NATS 不适合持久化回放 |
| ADR-5 | GPU 共享：**在线独占 + 离线 HAMi** | 全部 MPS；全部 HAMi；时间片 | 在线 P99 要求独占；离线批任务用 HAMi 切分提高密度；**两者不混跑同一张卡** |
| ADR-6 | 服务编排：**FastAPI + per-stage Triton 调用** | Triton ensemble；BLS；Ray Serve | 分阶段调用让每个模型独立 batching（尤其 decoder 跨请求批处理），可观测性好；ensemble 少一跳但锁死 batching 与错误处理；**ensemble 仅用于无状态子链路优化** |
| ADR-7 | 解码：**Python backend 内批处理 + KV cache** | TRT 全图；ONNX step；iterative sequences | 自回归 + beam search 无法整体导出 TRT；Python backend 可跨请求批量解码；iterative sequences 作为 v2 优化（provisional） |
| ADR-8 | 量化：**PTQ 为主 + 敏感层回退 FP16** | 全 INT8；QAT | 检测器 INT8 收益大且鲁棒；decoder 对量化敏感，混合精度更稳；QAT 作为后续选项 |

---

## 3. 基础设施

### 3.1 物理拓扑与网络

| 节点 | GPU | CPU | 内存 | 存储 | 网络 | 角色 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Node-A `ubuntu-3090` | RTX 3090 24GB (sm_86) | ≥ 16C/32T | ≥ 64GB | 2TB NVMe | 10GbE（建议） | 控制面 + 存储 + 训练 + 离线 |
| Node-B `ubuntu-2080ti` | RTX 2080 Ti 22GB (sm_75) | ≥ 12C/24T | ≥ 48GB | 1TB NVMe | 10GbE | 在线推理 + 流处理 |

**带宽现实（决定架构）**

| 链路 | 带宽 | 对设计的影响 |
| :--- | :--- | :--- |
| 双机以太网（1GbE） | ~0.12 GB/s | **不能跨节点 DDP**；不能把数据集放 A 卡上给 B 训练 |
| 双机以太网（10GbE） | ~1.2 GB/s | 可传制品、日志、中间结果；仍不适合 all-reduce |
| PCIe 3.0 x16 | ~16 GB/s | 单机 GPU-CPU 传输上限 |
| 2080 Ti NVLink（双卡） | ~100 GB/s 双向 | 仅未来同机双卡推理/实验用；**不合并显存** |
| 3090 NVLink（若加第二张） | ~112.5 GB/s 双向 | 同上 |

> **必须纠正 v1 的表述**：`2×22GB NVLink = 44GB 可分配显存` 是不成立的。NVLink 让两张卡互相访问显存（peer access）并提供高带宽，但每张卡仍是 22GB 的独立地址空间。要用满 44GB 必须做模型并行/ZeRO，且通信开销会吃掉一部分收益。在推理侧，NVLink 的价值是 **tensor parallel 的 all-reduce 更快**，而不是"显存池"。

**网络规划**

- 建议升级到 10GbE（或 2.5GbE 起步），否则 MinIO 读取会成为训练数据加载瓶颈（§5.4 计算）。
- 存储流量与推理流量用 VLAN/QoS 隔离，避免大文件拉取打爆在线请求。
- 关闭 Node-B 的 Wi-Fi/节能，固定 CPU governor 为 `performance`，避免 P99 抖动。

### 3.2 Kubernetes 集群设计

| 项 | 选择 | 说明 |
| :--- | :--- | :--- |
| 版本 | 1.29+（containerd） | 选 LTS 相邻版本，锁定小版本 |
| CNI | Calico（NetworkPolicy） | 默认 deny，按需放行 |
| Ingress | ingress-nginx（HTTP）+ Envoy Gateway（gRPC/权重） | 模型灰度走 Envoy，不走 nginx |
| LB | MetalLB（L2） | 本地裸机 |
| 存储 | local-path-provisioner + MinIO PV | 节点绑定，需 nodeAffinity（见 §10.2） |
| GPU | NVIDIA device plugin（`driver.enabled=false`，复用宿主驱动） | 魔改卡必须禁用驱动重装 |
| 共享 | HAMi **仅离线命名空间** | 在线 Triton 请求整卡 |
| 镜像仓库 | Harbor（本地） | 与 CI 集成，Trivy 扫描 |

**命名空间与配额**

| Namespace | 用途 | ResourceQuota | PriorityClass |
| :--- | :--- | :--- | :--- |
| `bp-online` | API、Triton、Redis | GPU 1（整卡）、CPU 8、Mem 24Gi | `online-critical` (900000) |
| `bp-orchestration` | Airflow、Argo、MLflow、Release Controller | CPU 16、Mem 32Gi | `platform` (100000) |
| `bp-data` | Spark/Flink/Ray | CPU 24、Mem 64Gi、GPU 0（默认） | `batch` (2000) |
| `bp-training-ocsr` | OCSR 训练/评估/HPO | GPU 1（3090 整卡，排队）、CPU 24、Mem 64Gi | `training-full` (5000) |
| `bp-training-path` | 病理训练 | GPU 1（分时/排队）、CPU 16、Mem 48Gi | `training-full` (5000) |
| `bp-dev` | Notebook/调试 | HAMi `gpumem` 12Gi、`gpucores` 60%、CPU 8 | `dev` (1000) |
| `bp-observability` | Prometheus/Grafana/Loki | CPU 8、Mem 24Gi | `platform` (100000) |

> **多用户、GPU 切分、配额借贷、抢占与公平调度的完整设计见 [`docs/04_multi_tenant_and_scheduling.md`](04_multi_tenant_and_scheduling.md)。** 本节只保留与基础设施相关的硬约束。

**关键调度约束**

```yaml
# 在线 Triton：独占 GPU，禁止与训练共卡
nodeSelector: { kubernetes.io/hostname: ubuntu-2080ti, gpu-model: rtx-2080ti }
taints: [{key: "dedicated", value: "inference", effect: "NoSchedule"}]
tolerations: [{key: "dedicated", operator: "Equal", value: "inference", effect: "NoSchedule"}]
resources:
  limits: { nvidia.com/gpu: 1 }     # 整卡，不用 gpumem 切分
```

**为什么在线不用 HAMi 切分**

1. HAMi 对消费卡是"显存配额 + 时间片"，不是 MIG 的硬件隔离；同卡其它进程会抢 SM，P99 抖动可达 2-10×。
2. 2080 Ti 不支持 MIG；3090 也不支持（消费卡）。
3. MPS 需要独占 device，且与 HAMi 的 `libvgpu` 拦截层存在冲突风险。
4. 在线推理的显存需求约 11GB（§3.3），22GB 足够放 stable + canary + 预留，**没有切分必要**。

#### 3.2.1 多用户与抢占（摘要，详见 docs/04）

| 问题 | 结论 |
| :--- | :--- |
| 团队隔离 | 每团队一个 namespace + ResourceQuota + LimitRange + NetworkPolicy |
| GPU 切割 | 在线整卡独占；训练整卡互斥；dev/HPO/夜间批用 HAMi `gpumem/gpucores` |
| 抢占 | 在线/平台 `preemptionPolicy: Never`；训练可被抢占但必须 checkpoint |
| 队列 | 2 卡用 **GPU Lease + PriorityClass**；≥4 卡再上 Kueue/Volcano |
| Airflow | `KubernetesPodOperator` 是裸 Pod，队列系统接不上；可抢占训练必须提交 Job/JobSet |
| 计费 | 按 `tenant/project/run-id` 标签统计 GPU-H，先 showback 后 chargeback |

### 3.3 GPU 资源模型

**显存账本（在线，2080 Ti 22GB）**【估算，需实测】

| 组件 | 显存 |
| :--- | :--- |
| CUDA context + Triton 运行时 | 0.8 GB |
| detector (TRT FP16, 1024², batch 8) | 0.4 GB weights + 0.6 GB workspace |
| encoder (Swin-B FP16, 384², batch 16) | 0.4 GB weights + 1.2 GB activations/workspace |
| decoder (PyTorch FP16, batch 8×beam3) | 0.5 GB weights + 2.0 GB KV cache/activations |
| pathology_vit（夜间） | 1.0 GB |
| 预留（碎片/峰值/新版本） | 4.0 GB |
| **合计** | **≈ 10.9 GB（不含病理）/ 12 GB（含）** |

→ 22GB 有充足余量同时加载 **stable + canary 两套 decoder/encoder**（各 +1.5GB）并留 6GB 缓冲。这是"双版本常驻灰度"能成立的物理基础。

**3090 训练显存（24GB）**【估算】

| 配置 | batch | 显存【估算】 | 结论 |
| :--- | :---: | :---: | :--- |
| Swin-B 384² + decoder，AMP，无优化 | 16 | ~12.3GB | 舒适 |
| 同上 | 24 | ~17.9GB | 临界 |
| 同上 | 32 | ~23.5GB | 易 OOM |
| + gradient checkpointing | 24 | ~14.3GB | 舒适 |
| + gradient checkpointing | 32 | ~18.7GB | **推荐** |
| + checkpointing + 8bit Adam | 32 | ~14GB | 备选 |
| + gradient checkpointing | 48 | ~27.5GB | 超限 |

> 与 §5.4 使用同一套公式；误差 ±40%，必须以 `bench_train_step.py` 实测替换。

**GPU 时间分配（日）**

| 时段 | 2080 Ti（在线独占） | 3090（训练/离线） |
| :--- | :--- | :--- |
| 08:00-20:00 | 在线推理独占，不接受批任务 | 训练/评估；无训练时跑 HPO/批 |
| 20:00-08:00 | 在线推理独占 | 训练继续；空闲时跑批/HPO |
| 周末 | 在线推理独占 | HPO / 全量重训 |

> **在线卡不跑离线批任务**：跨租户的 Spark/Flink/批推理一律去 3090 或 CPU 池，避免时间片共享破坏 P99。Triton 的 `priority_levels` 只用于**在线服务内部**（交互 vs 异步任务），不是跨租户的资源隔离手段。

### 3.4 存储

**MinIO 桶规划**

| 桶 | 内容 | 版本/锁 | 生命周期 |
| :--- | :--- | :--- | :--- |
| `bronze` | 原始 PDF、上传原图 | 版本开启 | 永久（合规要求） |
| `silver-pages` | 渲染页 PNG/JPEG | 关闭 | 180 天（可再生） |
| `silver-crops` | 裁剪分子图 | 关闭 | 永久（训练依赖） |
| `gold-datasets` | WebDataset shards + index | 对象锁（WORM） | 永久 |
| `gold-predictions` | 预测结果 jsonl | 关闭 | 1 年 |
| `models` | 模型制品 + engine | 对象锁 | 永久（保留最近 20 版） |
| `mlflow` | MLflow artifacts | 关闭 | 1 年 |
| `backups` | PG/etcd/MinIO 备份 | 对象锁 | 90 天 |

**容量估算**【估算】

- 原始 PDF：50k × 5MB ≈ 250GB（年增 2×）
- 渲染页：150k/天 × 1.5MB × 180 天 ≈ 40TB → **不可接受**，改为 JPEG q=90 + 30 天保留 ≈ 6.7TB，或按需重渲染（推荐：只保留 day-7 热数据，冷数据删）
- crop：750k/天 × 120KB × 365 ≈ 33TB/年 → **必须只保留"被数据集引用"的 crop**，其余 30 天删除
- WebDataset：180k × 120KB ≈ 22GB（可忽略）

> **结论**：以 2TB NVMe 的假设，必须做**引用计数 + 生命周期**，不能无脑全留。这是 v1 完全没提的运维现实。若磁盘实际更大（TBC），可放宽。

### 3.5 镜像与供应链

| 项 | 方案 |
| :--- | :--- |
| 基础镜像 | `nvidia/cuda:12.2.x-runtime-ubuntu22.04`（与宿主驱动匹配） |
| 训练镜像 | 固定 `torch==2.3.x+cu121`、`cudnn`、`nccl`，`pip-compile` 锁版本 |
| 推理镜像 | `nvcr.io/nvidia/tritonserver:24.xx-py3`（TRT 版本必须与编译镜像一致） |
| 编译镜像 | `nvcr.io/nvidia/tensorrt:24.xx-py3`，**只允许在 2080 Ti 节点跑** |
| 签名 | cosign keyless（CI OIDC）+ Kyverno 验签 |
| 扫描 | Trivy（HIGH/CRITICAL 阻断） |
| SBOM | syft 生成，随镜像存档 |
| 标签 | 禁止 `latest`；`{service}:{git_sha}-{build_no}` |

### 3.6 安全基线（详见 §12）

- 默认 deny 的 NetworkPolicy；仅放行 DNS、MinIO、PG、Redis、Redpanda、Triton。
- Secret 用 Sealed Secrets / External Secrets，禁止明文进 Git。
- 容器 `runAsNonRoot`、`readOnlyRootFilesystem`、drop ALL capabilities。
- MinIO 桶策略按 tenant 前缀隔离；开启 SSE-S3 与服务端访问日志。
- 审计日志（K8s audit + MinIO audit）保留 180 天。

---

## 4. 数据平台（批 + 流）

### 4.1 数据模型与分层

**对象布局**

```
s3://biopulse/
  bronze/raw_pdf/{source}/{yyyy}/{mm}/{doc_sha256}.pdf
  bronze/uploads/{tenant}/{job_id}.pdf
  silver/pages/{yyyy}/{mm}/{dd}/{page_id}.jpg
  silver/crops/{yyyy}/{mm}/{dd}/{crop_id}.jpg
  gold/datasets/ocsr/{dataset_version}/shards/shard-{00000..01999}.tar
  gold/datasets/ocsr/{dataset_version}/index.wids.json
  gold/datasets/ocsr/{dataset_version}/manifest.json
  gold/predictions/{yyyy}/{mm}/{dd}/{hour}/*.jsonl
  models/ocsr/{model_version}/...
```

**表设计（Iceberg，落 MinIO；元数据同步到 PG 供 API 查询）**

```sql
-- 文档
CREATE TABLE docs (
  doc_id        STRING,          -- ULID
  sha256        STRING,
  source        STRING,          -- uspto / epo / literature / internal
  family_id     STRING,          -- 专利族，切分时必须整族同侧
  publish_date  DATE,
  license       STRING,
  page_count    INT,
  ingested_at   TIMESTAMP
) PARTITIONED BY (days(ingested_at));

-- 页面
CREATE TABLE pages (
  page_id       STRING,
  doc_id        STRING,
  page_no       INT,
  dpi           INT,
  width         INT, height INT,
  phash         STRING,
  laplacian_var DOUBLE,          -- 模糊度
  ink_ratio     DOUBLE,
  page_type     STRING,          -- molecule / table / text / figure / blank
  s3_key        STRING,
  render_ver    STRING,          -- 渲染管线版本，重渲染时递增
  quality_score DOUBLE,
  status        STRING           -- ok / rejected / quarantine
) PARTITIONED BY (days(ingested_at), bucket(doc_id, 16));

-- 裁剪图
CREATE TABLE crops (
  crop_id       STRING,
  page_id       STRING,
  bbox          ARRAY<DOUBLE>,   -- x1,y1,x2,y2 归一化
  phash         STRING,
  s3_key        STRING,
  detector_ver  STRING,
  margin_pct    DOUBLE,
  status        STRING
) PARTITIONED BY (bucket(page_id, 32));

-- 标签（多版本，人工优先）
CREATE TABLE labels (
  crop_id       STRING,
  label_version INT,
  smiles_raw    STRING,
  smiles_canon  STRING,
  inchikey      STRING,
  source        STRING,          -- human / model / rule / imported
  annotator_id  STRING,
  confidence    DOUBLE,          -- 人工：1.0；模型：模型置信度
  review_status STRING,          -- pending / accepted / rejected / adjudicated
  created_at    TIMESTAMP
) PARTITIONED BY (bucket(crop_id, 32));

-- 切分（可复现：记录算法版本与种子）
CREATE TABLE splits (
  crop_id       STRING,
  split         STRING,          -- train / val / test
  split_version STRING,
  scaffold_hash STRING,
  family_id     STRING,
  reason        STRING           -- scaffold_group / family_holdout / time_holdout
) PARTITIONED BY (split_version);

-- 数据集版本
CREATE TABLE dataset_versions (
  dataset_version STRING,
  iceberg_snapshot BIGINT,
  created_at      TIMESTAMP,
  stats_json      STRING,        -- 样本数/去重率/合法率/分布
  manifest_s3     STRING,
  git_sha         STRING,
  pipeline_ver    STRING
);
```

### 4.2 批处理管线（Spark）

**阶段与实现**

| 阶段 | 实现 | 输入 → 输出 | 幂等键 | 质量检查 |
| :--- | :--- | :--- | :--- | :--- |
| 1 接入 | Python + PyMuPDF | PDF → `docs` + bronze | `doc_sha256` | 文件完整性、页数、加密/损坏 |
| 2 渲染 | Spark mapPartitions + PyMuPDF | PDF → 300DPI JPEG | `(sha256, dpi, render_ver)` | 空白页、模糊、倾斜角 |
| 3 版面 | 轻量分类模型（ResNet18/规则） | page → `page_type` | `(page_id, model_ver)` | 分子图页召回 ≥ 99% |
| 4 检测 | Ray Data + Triton client（批量） | page → bbox | `(page_id, detector_ver)` | 漏检抽检、框面积分布 |
| 5 裁剪 | Spark/Ray | bbox → crop 384² | `(page_id, bbox, margin)` | 边长、留白比例、分辨率 |
| 6 去重 | Spark + phash/InChIKey | crop → 唯一集 | `phash` | 重复率、误删抽检 |
| 7 切分 | Spark + RDKit | crop → split | `(split_version)` | 零泄漏（§4.5） |
| 8 打包 | Ray Data | split → WebDataset | `(shard_id, content_hash)` | 可读性、样本数守恒 |
| 9 发布 | Python | manifest + Iceberg tag | `dataset_version` | 全部 gate 通过 |

**Spark 关键配置**

```properties
spark.sql.adaptive.enabled=true
spark.sql.adaptive.skewJoin.enabled=true
spark.sql.adaptive.coalescePartitions.enabled=true
spark.sql.shuffle.partitions=256            # 按数据量调，非固定
spark.serializer=org.apache.spark.serializer.KryoSerializer
spark.sql.parquet.compression.codec=zstd
spark.sql.files.maxPartitionBytes=256m
spark.executor.memory=4g                    # 双机小内存，禁止 16g
spark.executor.memoryOverhead=1g
spark.task.maxFailures=4
```

**防倾斜**：专利文档页数差异极大（5 页 vs 800 页），按 `doc_id` 分区会造成长尾。做法：先按页展开（`explode(pages)`），再按 `page_id` 前缀 salting 到 64 个桶；渲染任务以"页"为粒度而非"文档"。

**WebDataset 打包计算（替代 v1 的"128MB 拍脑袋"）**

```
总样本 N = 180,000
单样本 ≈ 120 KB（JPEG q=92, 384²）
总大小 ≈ 21.6 GB
目标 shard 数 = ceil(N / samples_per_shard)
若 shard=256MB，samples_per_shard ≈ 2,180 → shards = 83
若 shard=64MB，shards = 332（随机读放大更低，但元数据更多）
```

**选择建议**：`shard ≈ 128–256MB`、`samples_per_shard ≈ 1,000–2,000`、`shuffle_buffer = 5,000`。判据不是"128MB 最佳"，而是：

- shard 数 ≥ DataLoader worker 数的 10 倍（避免 worker 抢同一 shard）；
- 单 shard 解压后不超过节点内存的 1/20；
- 顺序读带宽 ≥ 训练消费带宽（§5.4）。

**确定性**：`shard_id = crc32(crop_id) % num_shards`，保证增量重建时旧样本不换 shard；`wids` 索引单独生成，支持随机访问与断点。

### 4.3 流处理管线（Flink）

**事件模型（Protobuf + Schema Registry，兼容性 BACKWARD）**

```protobuf
syntax = "proto3";
package biopulse.v1;

message PredictionEvent {
  string event_id     = 1;   // UUID，幂等键
  string request_id   = 2;
  string tenant       = 3;
  string doc_id       = 4;
  string crop_id      = 5;
  string model_name   = 6;
  int32  model_version= 7;
  string smiles       = 8;
  string inchikey     = 9;
  float  confidence   = 10;
  bool   rdkit_valid  = 11;
  int32  latency_ms   = 12;
  int64  ts_ms        = 13;
  string error_code   = 14;
  string trace_id     = 15;
}

message FeedbackEvent {
  string event_id   = 1;
  string crop_id    = 2;
  string smiles_human = 3;
  string verdict    = 4;     // correct / corrected / rejected
  string annotator  = 5;
  int64  ts_ms      = 6;
}
```

**Topic 规划**

| Topic | 分区 | 保留 | Key | 生产者 |
| :--- | :---: | :--- | :--- | :--- |
| `ocsr.prediction.v1` | 12 | 7d | crop_id | orchestrator |
| `ocsr.feedback.v1` | 6 | 30d | crop_id | 标注工作台 |
| `ocsr.job.created` | 6 | 7d | job_id | API |
| `ocsr.exposure.v1` | 6 | 30d | experiment_id | orchestrator |
| `ocsr.drift.v1` | 3 | 30d | window | Flink |
| `ocsr.dlq.v1` | 3 | 14d | 原 key | 所有 Flink 作业 |

**Flink 作业**

| 作业 | 逻辑 | 状态 | 输出 |
| :--- | :--- | :--- | :--- |
| `HardExampleMiner` | 过滤 `confidence < 0.85` 或 `rdkit_valid=false`；`keyBy(crop_id)` 去重 24h；按 scaffold 聚合 | RocksDB，TTL 24h | PG `labeling_queue`（去重后） |
| `FeedbackJoiner` | `feedback` ⋈ `prediction` on crop_id，interval join 7d | RocksDB | `labels` 表 + Iceberg |
| `DriftStats` | 1h 窗口，t-digest 累积置信度/长度/embedding 投影 | 增量聚合 | Redis（供 exporter）+ `ocsr.drift.v1` |
| `MetricAggregator` | 1min 窗口：QPS、错误、P99、合法率（按 model_version/tenant） | 无 | PG 物化表 → Grafana |
| `LakeSink` | 预测流 → Iceberg（60s 提交） | checkpoint | `gold/predictions` |
| `DlqReplayer`（工具） | 从 DLQ 读 → 修数据 → 重放 | 无 | 原 topic |

**Checkpoint 与语义**

```yaml
execution.checkpointing.interval: 60s
execution.checkpointing.mode: EXACTLY_ONCE
state.backend: rocksdb
state.backend.incremental: true
state.checkpoints.dir: s3://biopulse/flink/checkpoints
execution.checkpointing.min-pause: 30s
execution.checkpointing.timeout: 10min
restart-strategy: exponential-delay
```

> **诚实说明**：Flink → PG 的 exactly-once 需要两阶段提交（JDBC sink + XA），运维复杂度高。本方案选择 **at-least-once + 幂等 upsert**（`event_id` 唯一索引），把"不重"的责任放在存储层，而不是分布式事务层。理由：重放成本低、PG XA 在单实例上收益有限、故障恢复更简单。这是有意的取舍，不是遗漏。

**水位与迟到数据**：事件时间 = `ts_ms`，watermark = `max(event_time) - 30s`；迟到 > 5min 的事件进 DLQ 而不是静默丢弃，便于事后补算。

**背压**：监控 `flink_taskmanager_job_task_backPressuredTimeMsPerSecond`；> 500ms/s 持续 5min 告警；Kafka lag > 100k 时降级为批量拉取。

### 4.4 数据版本化与血缘

**版本语义**

| 版本对象 | 标识 | 不可变性 | 用途 |
| :--- | :--- | :--- | :--- |
| 原始数据 | `doc_sha256` | 对象锁 | 永远可回溯 |
| 表数据 | Iceberg `snapshot_id` | 快照不可变 | 查询/复现 |
| 数据集 | `dataset_version = ocsr-v{major}.{minor}` + Iceberg tag | 不可变 | 训练输入 |
| 切分 | `split_version` + 算法版本 + 种子 | 不可变 | 对比实验 |
| 模型 | MLflow `model_version` | 不可变 | 部署 |

**`dataset_version` 的完整定义**

```json
{
  "dataset_version": "ocsr-v1.3",
  "iceberg_snapshot": 8421337,
  "split_version": "scaffold-v2",
  "split_seed": 42,
  "filters": {
    "min_laplacian_var": 80,
    "min_side_px": 48,
    "max_dup_phash_hamming": 6,
    "exclude_sources": ["synthetic-v0"],
    "label_source": ["human", "model_conf_ge_0.95"]
  },
  "counts": {"train": 150000, "val": 15000, "test": 15000},
  "hashes": {
    "crop_id_set_sha256": "…",
    "label_map_sha256": "…",
    "manifest_sha256": "…"
  },
  "pipeline": {"git_sha": "…", "image_digest": "sha256:…"}
}
```

**血缘查询**：给定 `model_version` → MLflow run → `dataset_version` → Iceberg snapshot → `crop_id` 集合 → `page_id` → `doc_id`。反向：给定 `doc_id` → 被哪些数据集/模型使用。用 PG 的 `model_dataset_link` 表 + Iceberg 元数据实现，不依赖外部 catalog。

### 4.5 数据质量门禁

**硬门禁（阻断，任一失败即停止）**

| 规则 | 阈值 | 实现 |
| :--- | :--- | :--- |
| Schema 完整性 | 100% | Pandera |
| `crop_id` 唯一 | 100% | SQL |
| SMILES 可解析 | ≥ 99.5% | RDKit |
| InChIKey 可生成 | ≥ 99.5% | RDKit |
| Train/Val/Test `InChIKey` 交集 | **0** | SQL join |
| Train/Val/Test `scaffold_hash` 交集 | **0** | SQL join |
| Train/Val/Test `family_id` 交集 | **0** | SQL join |
| 每 split 样本数 | ≥ 1,000 | SQL |
| 图像最小边 | ≥ 48px | 元数据 |
| 重复率（phash hamming ≤ 6） | ≤ 1% | 近似去重 |
| 标签冲突（同 crop 多标签不一致） | ≤ 0.5% | 规则 |

**软门禁（告警 + 隔离，不阻断）**

| 规则 | 阈值 | 动作 |
| :--- | :--- | :--- |
| 模糊率（Laplacian < 80） | ≤ 3% | 记录，超阈值抽检 |
| 骨架分布 PSI（vs 上一版） | ≤ 0.15 | 告警，人工确认 |
| 来源分布 PSI | ≤ 0.20 | 告警 |
| 类别/长度分布 KS | p > 0.01 | 告警 |
| 人工复核一致率 | ≥ 96% | 阻断（数据质量事故） |
| 标注 kappa（双盲 10%） | ≥ 0.85 | 阻断 |

**Pandera 契约（节选，完整见 `reference/contracts/dataset_contract.py`）**

```python
import pandera.pandas as pa
from pandera.engines import pandas_engine

crop_schema = pa.DataFrameSchema(
    {
        "crop_id": pa.Column(str, checks=pa.Check.str_matches(r"^[0-9A-HJKMNP-TV-Z]{26}$")),
        "page_id": pa.Column(str, nullable=False),
        "width": pa.Column(int, checks=[pa.Check.ge(48), pa.Check.le(4096)]),
        "height": pa.Column(int, checks=[pa.Check.ge(48), pa.Check.le(4096)]),
        "aspect_ratio": pa.Column(float, checks=pa.Check.in_range(0.2, 5.0)),
        "laplacian_var": pa.Column(float, checks=pa.Check.ge(0)),
        "phash": pa.Column(str, checks=pa.Check.str_length(16, 16)),
        "s3_key": pa.Column(str, checks=pa.Check.str_startswith("silver/crops/")),
        "status": pa.Column(str, checks=pa.Check.isin(["ok", "quarantine", "rejected"])),
    },
    strict=True,
    coerce=True,
)
```

> 注意：Pandera 只做**结构与取值**校验，PSI/KS/泄漏必须用 SQL/Spark 统计（v1 把这两类混为一谈）。

**门禁输出**：`validation_report.json`（机器可读）+ `validation_report.html`（人可读），作为 Airflow task artifact 上传，并写入 `dataset_versions.stats_json`。任何硬门禁失败 → task fail → 不允许打包。

### 4.6 增量计算与成本

| 场景 | 策略 | 收益 |
| :--- | :--- | :--- |
| 同一 PDF 重新上传 | `doc_sha256` 命中，跳过渲染 | ~100% |
| 页面重新渲染 | `(sha256, dpi, render_ver)` 命中 | ~100% |
| 检测结果复用 | `(page_id, detector_ver)` 命中 | ~90% |
| 裁剪复用 | `(page_id, bbox, margin)` 命中 | ~100% |
| 标签变更 | 只重算受影响 crop 的 split 与 shard | 局部 |
| 新增数据 | 只处理 delta，shard 按 `crc32` 追加 | 60%+ 时间节省 |

**成本核算**（详见 §13）：离线 Spark 以 CPU 为主，GPU 只用于检测/教师模型打标；夜间运行，避免与在线争抢。

### 4.7 标注与主动学习闭环

**标注队列来源**

1. 在线低置信度（< 0.85）或 RDKit 非法；
2. 与人工历史标签不一致；
3. 漂移检测发现的新版式/新来源；
4. 主动学习选样（见下）；
5. 审计随机抽样（1%，用于估计线上真实准确率）。

**主动学习选样（每周 2,000 条）**

```
score = 0.5 * uncertainty + 0.3 * diversity + 0.2 * novelty
uncertainty = 1 - mean(token_prob) 或 beam 方差
diversity    = 1 - max_cosine_sim(embedding, 已标注集)
novelty      = 1 - 历史 scaffold 频次归一化
```

**标注质量控制**

- 双盲复核 10%，Cohen's κ ≥ 0.85；
- 冲突进入 adjudication（资深化学家裁决）；
- 标注员校准：每月 200 条黄金样本，错误率 > 5% 需复训；
- 所有修改留痕（谁、何时、原值、新值），可审计。

**工作台集成**

- bbox 标注：Label Studio（或 CVAT）；
- SMILES 编辑：Ketcher / RDKit.js，实时显示分子与价态错误；
- 导出：`feedback.v1` 事件 → Redpanda → 入 `labels` 表；
- 权限：标注员只看分配给自己的任务，看不到模型版本（盲评）。

---

## 5. 训练平台（v1 仅一句话，本节为完整扩写）

### 5.1 任务拆解与模型结构

OCSR 不是"一个模型"，而是**检测 + 编码 + 自回归解码**三段式。三段分别训练、分别评估、分别导出，最后在 Triton 里组合。

| 子任务 | 模型 | 输入 | 输出 | 参数量 | 训练数据 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| 区域检测 | YOLOv8s（或 RT-DETR-S） | 页面 1024×1024×3 | bbox + class（molecule/diagram/table） | 11M | 60k 页，人工框 |
| 结构编码 | Swin-B（384²，patch 4） | crop 384×384×3 | 12×12×1024 特征 + 全局池化 | 88M | 150k 标注 crop |
| 序列解码 | Transformer decoder（6 层，d=512，8 头） | 特征 + BOS | SMILES token 序列（≤256） | 31M | 同上 |
| 后处理 | RDKit（非模型） | SMILES | canonical SMILES / InChIKey | — | — |

**为什么不用端到端单模型**：检测需要高分辨率全页，解码只需要 crop；拆开后检测可跑 1024² 且批量小，解码可批量大；任一段可独立替换/降级；显存与延迟可分别优化。代价是阶段间需要传递 bbox 与特征，增加编排复杂度（§7.3 解决）。

**解码器输出词表（示例，600 维）**

```
特殊符: <pad> <bos> <eos> <unk>
原子:   C N O S P F Cl Br I B Si Se 及常见同位素
键:     - = # : /\ (双键立体) 等
分支/环: ( ) 数字 1-9 %10
电荷/手性: + - @@ @ H
```

**损失函数**

```
L = CE(token, label, label_smoothing=0.1)
  + 0.2 * BCE(atom_head, atom_label)
  + 0.2 * BCE(bond_head, bond_label)
  + 0.1 * SmoothL1(coord_head, coord_label)   # 可选，提升拓扑
```

三项辅助头只在训练时使用，推理不需要。

**训练/推理一致性要求**：解码必须使用 **teacher forcing 训练 + 自回归推理**，并在验证时用"自由运行"（free-running）指标，否则会高估准确率（exposure bias）。这是 v1 完全没提但会导致"离线 98%、线上 85%"的经典坑。

### 5.2 数据与采样

| 项 | 设定 |
| :--- | :--- |
| 样本量 | 150k train / 15k val / 15k test（人工确认） |
| 长尾 | 单骨架样本数上限 500，超出做下采样；稀有骨架（< 50）过采样 ×2 |
| 类别 | 单分子 78%、多片段/盐 12%、反应式 10%（v1 标记为 out-of-scope，单独 head 后续支持） |
| 增强 | 旋转 ±3°、透视 ±2%、JPEG 质量 60–95、高斯模糊 σ≤1.0、对比度/亮度 ±15%、椒盐噪声、纸张色偏；**禁止水平翻转**（会破坏手性/文字） |
| 分辨率 | 短边 resize 到 384，保持长宽比，右侧/下侧 pad 到 384×384（pad 值 255） |
| 归一化 | `(x/255 - mean) / std`，mean/std 固定为 ImageNet 值并写入 `preprocess.yaml` |
| 采样器 | `WeightedRandomSampler` 按骨架频率倒数加权，温度 0.5 |
| Collator | 动态 pad 到 batch 内最大长度，`attention_mask` + `label_mask` |

> **数据泄漏三道防线**：① InChIKey 去重；② Bemis-Murcko 骨架分组切分；③ **专利族整族同侧**（同一专利的多个变体不能跨 train/test）。v1 只做了第②项，第③项是 OCSR 场景最容易被忽略的泄漏源。

### 5.3 训练 Recipe（可直接执行）

```yaml
# configs/train/ocsr_swinb_384.yaml
model:
  encoder: swin_base_patch4_window12_384
  decoder: {layers: 6, d_model: 512, heads: 8, ffn: 2048, dropout: 0.1}
  max_len: 256
  vocab: artifacts/vocab/ocsr_v3.json

optim:
  optimizer: adamw
  betas: [0.9, 0.999]
  weight_decay: 0.05
  lr: {encoder: 2.0e-5, decoder: 3.0e-4, heads: 1.0e-3}
  layer_decay: 0.75
  scheduler: cosine
  warmup_ratio: 0.05
  grad_clip: 1.0
  ema_decay: 0.9995

train:
  epochs: 40
  batch_size: 32
  grad_accum: 2                 # 等效 batch 64
  amp: bf16                     # 3090；2080Ti 分支自动降级 fp16 + GradScaler
  grad_checkpointing: true
  num_workers: 8
  prefetch_factor: 4
  persistent_workers: true
  seed: 42
  deterministic: true           # 见 §5.6 的代价说明
  val_every_n_epoch: 1
  early_stop_patience: 6
  monitor: val/inchikey_match

loss:
  label_smoothing: 0.1
  aux_atom: 0.2
  aux_bond: 0.2
  aux_coord: 0.1
```

**AMP 分支（必须显式处理，否则 2080 Ti 上会炸）**

```python
def amp_context(device):
    if torch.cuda.get_device_capability(device)[0] >= 8:   # sm_80+
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cuda", dtype=torch.float16)     # sm_75: 必须配 GradScaler
```

- 2080 Ti 不支持 BF16/TF32，`torch.autocast(bfloat16)` 会静默降级或报错；
- FlashAttention-2 需要 sm_80+，2080 Ti 上只能走 PyTorch SDPA 的 memory-efficient 实现；
- 混合架构训练时代码路径会分叉，**这是不推荐跨架构 DDP 的另一个原因**。

**关键超参的由来（不是拍脑袋）**

| 超参 | 取值 | 依据 |
| :--- | :--- | :--- |
| encoder lr 2e-5 | 预训练权重微调常规量级 | 太大破坏特征，太小收敛慢 |
| decoder lr 3e-4 | 随机初始化，需更大步长 | 与 encoder 解耦（layer decay） |
| wd 0.05 | ViT 类常用 | 过高欠拟合，过低过拟合 |
| batch 64 等效 | 24GB 显存约束 | §5.4 计算 |
| epochs 40 | 150k 样本、收敛曲线 | 需以 early stop 为准 |
| EMA 0.9995 | 稳定验证指标 | 训练后期收益明显 |

### 5.4 显存与吞吐预算（公式 + 校准方法）

**显存**

```
M_total ≈ M_fixed + M_act
M_fixed = 权重 0.18 + AdamW 状态 0.72 + 梯度 0.18 ≈ 1.1 GB
M_act   ≈ batch * 0.70 GB   （384²，Swin-B + 6 层 decoder，无 checkpoint）
M_act   ≈ batch * 0.55 GB   （gradient checkpointing 后）

注意：该公式是**规划用经验值**，误差可达 ±40%，必须以 bench_train_step.py 实测为准。
```

| batch | checkpoint | 估算显存 | 结论 |
| :---: | :---: | :---: | :--- |
| 16 | 否 | ~12.3 GB | 舒适 |
| 24 | 否 | ~17.9 GB | 临界 |
| 32 | 否 | ~23.5 GB | 易 OOM |
| 24 | 是 | ~14.3 GB | 舒适 |
| 32 | 是 | ~18.7 GB | **推荐** |
| 48 | 是 | ~27.5 GB | 超限 |
| 32 | 是 + 8bit Adam | ~14 GB | 备选 |

**吞吐**

```
step_time = FLOPs_per_sample * batch * 3 / (peak_FLOPS * MFU)
3090 FP16 peak ≈ 142 TFLOPS；视觉 Transformer 训练 MFU 典型 25–35%
Swin-B 384² fwd ≈ 45 GFLOPs → 训练 ≈ 135 GFLOPs/sample

batch=32: 4.32 TFLOPs/step
MFU=30% → 42.6 TFLOPS → 0.101 s/step → ~316 img/s（理论上限）
实际受数据加载/解码/通信影响，经验值 80–150 img/s
```

**结论（估算，必须用 `bench_train_step.py` 校准）**

| 项 | 估算 |
| :--- | :--- |
| 单 epoch（150k，100 img/s） | ~25 min |
| 40 epoch | ~17 GPU-H |
| 验证（15k，每 epoch） | +2 min/epoch → +1.5h |
| 总（含早停） | **18–24 GPU-H** |
| 检测器训练（60k 页，100 epoch） | **6–8 GPU-H** |
| 导出/编译/门禁 | 2–4 GPU-H |
| HPO（12 trial × 4h，早停） | 20–48 GPU-H |
| **首版合计** | **~50–80 GPU-H** |
| 3 轮迭代 | **~150–200 GPU-H ≈ 1.5–2 周（夜间为主）** |

> **校准方法**：`python tools/bench_train_step.py --batch 8,16,24,32 --ckpt on,off`，输出 img/s、峰值显存、GPU 利用率。**任何预算数字在实测前都只是假设**，v2 要求 W3 结束前用实测替换本表。

**数据加载带宽检查**

```
100 img/s × 384²×3×1B（解码后）≈ 44 MB/s
100 img/s × 120 KB（JPEG）    ≈ 12 MB/s
```

远低于 NVMe（3 GB/s）与 10GbE（1.2 GB/s），**瓶颈不在存储，在 CPU 解码**。因此：

- 用 `turbojpeg`/`nvJPEG` 解码，`num_workers=8`；
- 开启 `pin_memory` + `prefetch_factor=4`；
- WebDataset 顺序读 + shuffle buffer，避免随机 seek；
- 若 GPU 利用率 < 70%，先查 DataLoader 而不是模型。

### 5.5 并行策略

| 场景 | 策略 | 说明 |
| :--- | :--- | :--- |
| **默认（v1）** | **单卡 3090** | 模型 90M，单卡完全够；DDP 收益不足以抵消复杂度 |
| 未来第二张 3090 | DDP + NVLink | `NCCL_P2P_LEVEL=NVL`，同架构，线性度 ~1.7× |
| 模型超显存 | FSDP / ZeRO-2 | 分片优化器状态；通信走 NVLink |
| 多机 | **不做** | 1/10GbE 无 RDMA，all-reduce 会成为瓶颈 |
| 3090 + 2080 Ti | **不推荐** | ① 两种 sm 架构，内核编译两份；② 2080Ti 无 BF16；③ 最慢卡决定全局步速；④ 调试成本 > 收益 |

**为什么"跨架构 DDP 能跑"但不要做**：PyTorch 允许不同算力的卡参与 DDP，但每个 rank 的 step time 不同，梯度同步会等待最慢者；2080 Ti 的 FP16 吞吐约为 3090 的 60–70%，混合后整体吞吐接近"两张 2080 Ti"，还不如单 3090 干净。**训练的可复现性也会被破坏**（同一 seed 在不同卡数下结果不同）。

**有效 batch 的调整**：batch 64 是用梯度累积拿到的，不是单步 64。若显存允许，优先增大单步 batch（BN/优化器行为更稳定）；否则累积时注意 `loss / accum_steps` 与 `optimizer.step()` 的边界。

### 5.6 执行环境、确定性与容错

**容器**

```dockerfile
FROM nvcr.io/nvidia/pytorch:24.05-py3
RUN pip install --no-cache-dir \
    "rdkit==2024.3.3" "webdataset==0.2.100" "mlflow==2.14.1" \
    "pandera==0.20.4" "optuna==3.6.1" "timm==1.0.7"
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir -r /tmp/requirements.lock
```

**确定性开关（有代价，必须知情）**

```python
torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
torch.use_deterministic_algorithms(True, warn_only=False)
torch.backends.cudnn.benchmark = False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
```

- 代价：训练慢 5–15%，部分算子无确定性实现会报错（需 `warn_only=True` 并记录）。
- AMP 下梯度缩放是随机的，**严格 bit-level 不可复现**；目标定为"指标在 ±0.2pp 内可复现"，并在 manifest 里标注 `determinism: best_effort`。

**checkpoint 与恢复**

| 项 | 策略 |
| :--- | :--- |
| 频率 | 每 1,000 step 或 30 min，取先到者 |
| 保留 | 最近 3 个 + best 1 个 |
| 位置 | `s3://biopulse/checkpoints/{run_id}/step_{n}.pt` |
| 内容 | model / optimizer / scheduler / scaler / epoch / global_step / rng_state / data_epoch_seed |
| 恢复 | Airflow 重跑时 `--resume auto`，从 MLflow run 读取最新 checkpoint |
| 优雅退出 | 捕获 SIGTERM，60s 内保存；Pod `terminationGracePeriodSeconds: 120` |
| 节点故障 | 新 Pod 调度到同型号 GPU，自动 resume；损失最多 30 min |

**故障注入测试（季度）**：训练中 kill -9 → 重启 → 验证 loss 曲线连续、指标不回退。

### 5.7 实验管理与可复现

**MLflow 组织**

```
Experiment: ocsr/encoder-decoder
  Run: 3f9a2c1-<config_hash>
    params:   全部 yaml + 命令行覆盖项
    metrics:  train/loss, val/loss, val/token_acc, val/exact, val/inchikey,
              val/rdkit_valid, val/tanimoto, lr, grad_norm, gpu_mem, img_per_s
    artifacts: config.yaml, preprocess.yaml, vocab.json, dataset_manifest.json,
               val_predictions.jsonl, confusion_by_slice.json, train_log.txt
    tags:     dataset_version, split_version, base_model, purpose, git_dirty
    model:    MLflow Model（signature + 示例输入）
```

**复现清单（替代 v1 的 4 元组）**

```yaml
reproduction_manifest:
  run_id: ...
  code: {git_sha: ..., git_dirty: false, image_digest: "sha256:..."}
  data: {dataset_version: ocsr-v1.3, iceberg_snapshot: 8421337,
         split_version: scaffold-v2, manifest_sha256: ...}
  preprocessing: {chem_ops_version: 1.4.2, preprocess_yaml_sha256: ...}
  env: {cuda: 12.2, driver: 535.161, cudnn: 8.9.2, nccl: 2.20.5,
        torch: 2.3.1, tensorrt: 8.6.1, triton_server: 24.05}
  hardware: {gpu: RTX3090, count: 1, cpu: ..., ram_gb: ...}
  seed: 42
  determinism: best_effort
  hyperparams: {…完整 yaml…}
  protocol: {epochs: 40, early_stop: 6, eval_script: eval_ocsr.py@sha}
```

**一键复现**

```bash
make reproduce RUN_ID=3f9a2c1
# 1) 校验镜像 digest 与代码 sha
# 2) 拉取 dataset_version 对应的 iceberg snapshot
# 3) 重建 dataloader 并校验 crop_id_set_sha256
# 4) 训练/或直接加载 checkpoint 跑 eval
# 5) 输出与 MLflow 记录的指标对比表，差异 > 容差则 FAIL
```

**验收标准**：同一 manifest 在任意时间重跑 eval，`val/inchikey` 差异 ≤ 0.2pp；训练重跑（从 scratch）差异 ≤ 0.5pp。

### 5.8 超参搜索

| 项 | 设定 |
| :--- | :--- |
| 框架 | Optuna + ASHA 早停（或 Ray Tune） |
| 预算 | 12 trials × 4h，夜间/周末 |
| 搜索空间 | lr（5e-5~5e-4）、wd（0.01~0.1）、dropout（0~0.2）、aug 强度（0.5~1.5）、辅助损失权重（0~0.5） |
| 不搜 | 模型结构、分辨率（成本太高，人工决策） |
| 早停 | 3 epoch 无提升 |
| 记录 | 每个 trial 一个 MLflow child run |
| 采纳 | 验证集 InChIKey 提升 ≥ 0.3pp 且 CI 下界 > 0 |

### 5.9 评估协议（定义清楚"准确率"）

**指标分层**

| 层级 | 指标 | 定义 | 用途 |
| :--- | :--- | :--- | :--- |
| token | token accuracy | 预测 token 与标签一致率 | 训练监控 |
| 序列 | exact match | canonical SMILES 完全相等 | 严格指标 |
| 分子 | InChIKey match | 27 位 InChIKey 完全相等（含立体层） | **主指标** |
| 分子 | skeleton match | InChIKey 前 14 位相等 | 容错指标 |
| 结构 | Tanimoto | Morgan ECFP4，阈值 0.9 | 近失分析 |
| 合法 | RDKit valid rate | 可解析且价态合理 | 上线硬门禁 |
| 校准 | ECE | 置信度与准确率偏差 | 决定阈值/路由 |

**切片分析（必须逐项报告）**

- 骨架频次：head（≥100）/ mid（10–99）/ tail（<10）
- 来源：uspto / epo / literature / internal
- 图像质量：清晰 / 轻微模糊 / 严重模糊
- 结构类型：单分子 / 多片段 / 盐 / 含立体 / 含电荷 / 反应式
- 页面版式：单栏 / 双栏 / 表格内 / 附图
- 分子大小：原子数 <20 / 20–50 / >50

**统计显著性**

```python
# 配对 bootstrap，1000 次，比较 champion 与 challenger 在同一 test set 上的逐样本结果
diff = acc_challenger - acc_champion
ci_low, ci_high = bootstrap_ci(diff, n=1000, alpha=0.05)
promote = ci_low > -0.005 and diff > 0.003   # 非劣 + 有实际提升
```

**为什么不用"掉点 < 0.3%"**：生成式任务的逐样本结果是 0/1，0.3pp 在 15k 测试集上约 45 个样本；按 p≈0.96 计算，二项分布标准差 ≈ √(0.96×0.04/15000) ≈ 0.16pp，**0.3pp 仅约 1.9σ，本身就在噪声内**。必须用配对 bootstrap 的置信区间，而不是点估计阈值。

**错误分类（人工 100 条）**

| 类别 | 说明 |
| :--- | :--- |
| 漏原子 | 检测框裁掉了边缘原子 |
| 键级错误 | 单/双/芳香键误判 |
| 立体丢失 | 楔形键/手性未识别 |
| 环闭合错误 | 数字编号错乱 |
| 文本污染 | 把图注/页码识别成原子 |
| 电荷/盐 | 离子与反离子处理错误 |

分类结果进入 `docs/model_card.md`，作为下一轮数据采集的依据。

### 5.10 增量训练与灾难性遗忘

**触发条件**

- 新增标注 ≥ 5,000 条；
- 漂移告警（PSI > 0.2）持续 7 天；
- 线上合法率下降 ≥ 0.5pp；
- 固定节奏：每 4 周一次。

**策略**

| 手段 | 设定 |
| :--- | :--- |
| 数据混合 | 新数据 100% + 旧数据 replay 30%（按骨架分层抽样） |
| 初始化 | 从 champion 权重开始，而非从头训练 |
| 分层学习率 | encoder 1e-5（更小），decoder 1e-4 |
| 蒸馏 | champion 作为 teacher，KL(logits/T) 权重 0.3，T=2 |
| 冻结 | 前 2 epoch 冻结 encoder，只训 decoder（防漂移） |
| 回归门禁 | 旧 test set 任一主要切片下降 > 1pp → 拒绝 |
| 双测试集 | `test_old`（历史）+ `test_new`（新增）都需达标 |

**验收**：`test_new` 提升 ≥ 1pp，`test_old` 下降 ≤ 0.5pp，否则回到全量重训。

### 5.11 蒸馏与量化感知训练（可选，非首版）

| 技术 | 何时用 | 收益 | 成本 |
| :--- | :--- | :--- | :--- |
| 知识蒸馏（Swin-L → Swin-B） | 需要更高精度但 2080Ti 跑不动 L | +0.5~1.5pp | 教师训练 + 蒸馏 2× 时间 |
| 量化感知训练（QAT） | PTQ 掉点 > 门禁 | 恢复 0.3~1pp | 5 epoch，代码改动 |
| 结构化剪枝 | 延迟仍不达标 | 20–30% 加速 | 精度风险，需重训 |

**首版不做**，先把 PTQ + 混合精度跑通（§6.5）。

### 5.12 训练成本与人力

| 项 | 量 | 说明 |
| :--- | :--- | :--- |
| GPU-H（首版） | 50–80 | 夜间/周末跑，不占在线卡 |
| GPU-H（3 轮迭代） | 150–200 | 含 HPO |
| 标注人力 | 24k 条 / 12 周 | 2,000/周，30s/条 ≈ 200 人时 |
| 双盲复核 | 2.4k 条 | 10% |
| 工程人力 | 1.5 FTE | 数据 0.5 + 训练 1 |
| 电费 | 3090 满载 350W × 200h ≈ 70 kWh ≈ ¥50 | 可忽略 |

---

## 6. 模型发布：训练 → 推理的交接（v1 只有 4 个 bullet）

> 这一节回答一个具体问题：**ML 工程师点完"训练完成"之后，到他能在线上看到新模型，中间到底发生了什么？** 每一步的输入、输出、失败处理、验收标准都必须写死。

### 6.1 制品规范（Artifact Contract）

一次发布 = 一个不可变目录 + 一个 manifest。**禁止"把 checkpoint 拷到服务器"这种操作。**

```
models/ocsr/1.7.3/
├── manifest.yaml                 # 唯一入口，记录所有哈希与版本
├── model_card.md                 # 训练数据、指标、已知缺陷、适用边界
├── preprocess.yaml               # 与训练完全一致的预处理参数
├── postprocess.yaml              # 阈值、beam、最大长度、RDKit 选项
├── tokenizer/vocab.json          # 词表 + hash
├── detector/
│   ├── model.onnx
│   ├── model_sm75_fp16.plan
│   └── model_sm86_fp16.plan
├── encoder/
│   ├── model.onnx
│   ├── model_sm75_fp16.plan
│   ├── model_sm75_int8.plan
│   └── model_sm86_fp16.plan
├── decoder/
│   ├── model.pt                  # state_dict + config
│   └── decode_config.yaml
├── calibration/calib_manifest.json   # 校准集 ID/hash（数据本身在 gold）
├── metrics.json                  # 离线 + 门禁结果
├── signatures.json               # 输入输出名/形状/dtype
└── triton/                       # 生成的 config.pbtxt 模板
```

**`manifest.yaml`**

```yaml
schema_version: 2
model: ocsr
version: 1.7.3
created_at: "2026-12-05T10:00:00Z"
created_by: "mlflow-run:3f9a2c1"
git_sha: "a1b2c3d"
triton_versions:            # Triton 只认数字版本
  detector: 2026120501
  encoder:  2026120501
  decoder:  2026120501
image_digest: "sha256:..."
dataset:
  version: ocsr-v1.3
  iceberg_snapshot: 8421337
  split_version: scaffold-v2
  manifest_sha256: "..."
preprocess:
  chem_ops_version: "1.4.2"
  preprocess_yaml_sha256: "..."
env:
  cuda: "12.2"
  driver: "535.161"
  tensorrt: "8.6.1"
  triton: "24.05"
  torch: "2.3.1"
  cudnn: "8.9.2"
engines:
  - file: encoder/model_sm75_fp16.plan
    arch: sm_75
    precision: fp16
    trtexec_version: "8.6.1"
    build_profile: {min: [1,3,384,384], opt: [8,3,384,384], max: [16,3,384,384]}
    sha256: "..."
    build_log_sha256: "..."
metrics:
  golden_exact: 0.9412
  golden_inchikey: 0.9685
  golden_valid: 0.9971
  latency_p99_ms: 41.3
  throughput_rps: 186
signatures:
  encoder:
    inputs:  [{name: image, dtype: fp16, shape: [-1,3,384,384]}]
    outputs: [{name: features, dtype: fp16, shape: [-1,144,1024]}]
signature: "cosign:..."
```

**哈希规则**

- 文件级 sha256 写入 manifest；
- manifest 本身由 cosign 签名；
- 部署时校验：manifest 签名 + 每个文件 hash + engine arch 与节点匹配；任一不符拒绝启动。

### 6.2 注册与审批

| 阶段 | 动作 | 自动化 | 人工 |
| :--- | :--- | :--- | :--- |
| 1 训练完成 | MLflow run 记录指标/artifact | ✅ | — |
| 2 自动评估 | 跑 golden set + 切片 + 校准 | ✅ | — |
| 3 门禁 | 精度/性能/安全三项 | ✅（不过则阻断） | — |
| 4 注册 | `mlflow.register_model` + alias `staging` + tag `release_state=staging` | ✅ | — |
| 5 审批 | 填 model card，确认适用边界 | — | ✅ 1 人 |
| 6 灰度 | 触发 `promote`，进入 shadow | ✅ | 可选 |
| 7 转正 | guardrail 通过，权重 100% | ✅ | 可选 |
| 8 归档 | 移除 `staging` alias，tag `release_state=archived`，保留 20 版 | ✅ | — |

> **小团队现实**：不做复杂的四级审批流，用"自动门禁 + 一份 model card + 一人签字"即可。关键是**门禁不可绕过**（CI 里是硬失败，不是警告）。

**模型生命周期状态（平台 release 状态，不是 MLflow stage）**

| 状态 | 含义 | 可被路由 | 保留策略 | MLflow 侧 |
| :--- | :--- | :---: | :--- | :--- |
| `None` | 刚注册，未评估 | 否 | 30 天 | 无 alias |
| `Staging` | 通过门禁，待灰度 | 否（仅 shadow） | 90 天 | alias `staging` |
| `Production` | 线上稳定版本 | 是 | 永久（保留最近 20 版） | alias `champion` |
| `Canary` | 灰度中 | 是（按权重） | 灰度结束即转 Production 或 Archived | alias `challenger` |
| `Archived` | 下线 | 否 | 1 年后 GC（保留 manifest 与指标） | 移除 alias，tag `release_state=archived` |

> 状态机由发布流水线驱动，审计写在平台的 `release_events` 表；**不要把 MLflow stage 当状态机**（见下文）。

**MLflow 的定位与部署（开源、自托管）**

- **许可证**：Apache 2.0，开源；默认**不是 SaaS**，需要自己部署。Databricks 提供托管版 MLflow，但本项目用自托管。
- **组成**：Tracking（run/params/metrics/artifacts/UI）+ Model Registry（版本/alias/tag）+ Models（flavor/signature）+ Projects（打包，本项目不用）。它既是 Python 库，也是 REST 服务 + Web UI。
- **部署**：`Deployment` + `Service`，`--backend-store-uri postgresql://...`、`--default-artifact-root s3://biopulse/mlflow/`；服务无状态，可 2 副本；OIDC 由 `oauth2-proxy` 挡在前面。
- **不是什么**：不是模型服务器（不跑推理）、不是编排器、不是多租户系统（无原生 tenant/RBAC）、不是 WORM 制品库。
- **边界**：MLflow 只做"实验记录 + 模型版本元数据"；**Triton 运行时绝不查 MLflow**；部署以 release DB + 签名 manifest 为准。
- **版本注意**：MLflow 2.x/3.x 已**废弃 Model Registry stage**（`transition_model_version_stage`），改用 **alias**（`champion`/`challenger`/`staging`）与 tag；新代码不要再用 stage API。

### 6.3 导出策略（ONNX / TorchScript）

| 模型 | 导出方式 | 关键点 |
| :--- | :--- | :--- |
| detector | `ultralytics` 自带 export → ONNX opset 17 | NMS **不导出**，留在 CPU/编排层做（< 1ms，避免 TRT 插件版本绑定） |
| encoder | `torch.onnx.export`，dynamic_axes `{batch: -1}` | 固定 384×384；输出 `[B,144,1024]` + `[B,1024]` 池化向量 |
| decoder | **不整体导出** | 自回归 + beam search 无法静态化 |

**decoder 的四个方案（ADR-7）**

| 方案 | 做法 | 延迟 | 批量能力 | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| A Python backend + PyTorch + KV cache | Triton Python backend 内实现 batch 化解码循环 | 中 | **强**（跨请求批量） | **v1 采用** |
| B A + `torch.compile` + CUDA Graph | 静态 batch bucket + graph capture | 低 | 强 | v1.5 优化 |
| C ONNX step 函数 + Python 循环 | 每步一次 ONNX 调用 | 高（每步开销） | 弱 | 仅作 fallback |
| D Triton iterative sequences | 调度器逐步批处理 | 最低 | 最强 | v2 试验（provisional API） |

**方案 A 的实现要点**

```python
# reference/triton/model_repository/ocsr_decoder/1/model.py（骨架）
class TritonPythonModel:
    def initialize(self, args):
        self.model = load_decoder(...)          # FP16, eval, cuda
        self.model = torch.compile(self.model)  # 可选
        self.kv_cache = KVPagePool(max_batch=8, max_len=256, beam=3)

    def execute(self, requests):
        # 1. 收集 batch 内所有请求的 encoder features
        # 2. 一次性预填充 KV cache
        # 3. for t in range(max_len):
        #       logits = self.model.decode_step(tokens[:, t:t+1], kv_cache)
        #       更新 beam / 终止条件（整 batch 向量化）
        # 4. 返回 padded tokens + length + score
```

**为什么必须批量化解码**：如果每条请求单独跑 150 步 × 0.2ms 的 Python 循环，单条就是 30ms，且 GPU 利用率 < 10%。批量后 8 条共享 150 步，摊薄到 ~4ms/条。**这是 decoder 延迟能否达标的关键**，v1 完全没有涉及。

### 6.4 TensorRT 构建

**强制规则**

1. **在目标架构的机器上构建**：sm_75 在 2080 Ti 上编，sm_86 在 3090 上编。交叉编译不可行。
2. **TRT 版本必须与 Triton 运行时一致**（镜像同 tag），否则可能加载失败或行为不一致。
3. **构建可复现**：固定 `trtexec` 版本、timing cache、profile、随机种子；记录 build log 与 engine hash。
4. **每次驱动/CUDA/TRT 升级，全部 engine 重建并重跑门禁**。engine 不是"一次编译永久可用"。

> **单卡约束（必须提前决策）**：2080 Ti 被 Triton 整卡占用，K8s 不会把同一张 GPU 再分给编译 Job，所以"零停机 + 每次重建 TRT"在单卡上不成立。常规发布建议走 **ONNX Runtime CUDA**（热加载、零停机，延迟约为 TRT 的 1.2–1.6×），TRT 大版本走维护窗口（10–15min），或增加第二张同型号 2080 Ti 专用于构建。详见 [`docs/03_train_to_serve_pipeline.md`](03_train_to_serve_pipeline.md) §7.10。

```bash
# 在 2080 Ti 节点执行（reference/tools/build_trt.sh）
trtexec \
  --onnx=encoder/model.onnx \
  --fp16 \
  --minShapes=image:1x3x384x384 \
  --optShapes=image:8x3x384x384 \
  --maxShapes=image:16x3x384x384 \
  --builderOptimizationLevel=5 \
  --timingCacheFile=build/sm75.timing.cache \
  --saveEngine=encoder/model_sm75_fp16.plan \
  --useCudaGraph \
  --verbose 2>&1 | tee build/encoder_sm75_fp16.log
```

**INT8 校准（detector / encoder）**

```bash
trtexec --onnx=detector/model.onnx --int8 \
  --calib=calibration/calib.cache \
  --minShapes=image:1x3x1024x1024 ... \
  --saveEngine=detector/model_sm75_int8.plan
```

校准集要求：

- 2,000 张，按来源/质量/分子大小分层，**不得与 test 重叠**；
- 校准集 hash 写入 manifest；
- 校准算法 `IInt8EntropyCalibrator2`（默认），对比 `MinMax`；
- 逐层敏感度：用 `polygraphy` 逐层跑 FP16 vs INT8，找出掉点层，回退 FP16。

**构建耗时与缓存**

| engine | 构建时间【估算】 | 缓存键 |
| :--- | :--- | :--- |
| detector sm75 fp16 | 5–10 min | `(onnx_hash, profile, trt_ver, arch)` |
| detector sm75 int8 | 10–20 min | + `calib_hash` |
| encoder sm75 fp16 | 10–25 min | 同上 |
| encoder sm86 fp16 | 10–25 min | 同上 |
| decoder | 不编译 | — |

**缓存**：`s3://biopulse/models/_build_cache/{key}.plan`，命中则跳过（节省 30–60 min/次）。

### 6.5 量化策略

| 模型 | 精度 | 理由 |
| :--- | :--- | :--- |
| detector | FP16 或 INT8 | 卷积对量化鲁棒，INT8 提速 1.5–2× |
| encoder | FP16；INT8 需逐层验证 | Swin 的 attention 对量化敏感，收益可能 < 1.2× |
| decoder | **FP16**（不做 INT8） | 自回归误差累积，INT8 易导致非法 SMILES |

**门禁（量化后 vs FP16）**

| 指标 | 阈值 |
| :--- | :--- |
| InChIKey match 下降 | ≤ 0.5pp（95% CI 下界 ≥ -0.8pp） |
| RDKit valid 下降 | ≤ 0.2pp |
| 任一切片下降 | ≤ 1.0pp |
| 延迟收益 | ≥ 1.3×（否则不值得引入风险） |
| 显存收益 | ≥ 20% |

**QAT 触发条件**：PTQ 无法满足上表且 INT8 收益 > 1.5×。QAT 只对 detector 做（5 epoch，fake quant），decoder 不做。

### 6.6 精度等价门禁（三层，缺一不可）

> v1 只写了"Exact-Match 掉点 < 0.3%"，既没有分层，也没有统计口径。三层门禁是"训练→推理"最关键的质量闸门。

**第一层：ONNX vs PyTorch（导出正确性）**

| 检查 | 阈值 |
| :--- | :--- |
| 输出张量余弦相似度 | ≥ 0.9995 |
| 最大绝对误差 | ≤ 1e-4（logits，FP32） |
| 5k golden 的 SMILES 完全一致 | 100% |
| 动态 batch（1/8/16）形状正确 | 100% |

**第二层：TRT vs ONNX（编译正确性）**

| 检查 | 阈值 |
| :--- | :--- |
| encoder 特征余弦 | ≥ 0.999 |
| 端到端 exact SMILES | ≥ 99.5% |
| 端到端 InChIKey | ≥ 99.0% |
| RDKit valid | ≥ 99.7% |
| 逐切片（模糊/低 DPI/小分子） | 下降 ≤ 1pp |

> **关键**：encoder 的余弦相似度达标**不代表**端到端达标。特征微小误差会被自回归解码放大，所以第二层必须以最终 SMILES 为准。

**第三层：Triton 端到端 vs 离线参考（serving 一致性）**

| 检查 | 阈值 |
| :--- | :--- |
| 同一 5k golden 输入，API 输出与离线脚本一致 | ≥ 99.5% |
| 预处理像素级差异（解码后） | 平均 ≤ 1/255，最大 ≤ 2/255 |
| 不同 batch size 下输出一致 | 100% |
| 冷启动后首次请求输出正确 | 100% |

**为什么需要第三层**：离线用 PIL/cv2 解码、在线用 nvJPEG 解码，像素可能差 1–2 个灰度；缩放插值算法不同会导致边缘原子丢失。**这是 Training-Serving Skew 最常见的来源**，必须用同一批 golden 图做端到端比对。

### 6.7 性能门禁

**perf_analyzer 协议（固定，避免"各测各的"）**

```bash
perf_analyzer -m ocsr_pipeline \
  --input-data=golden_inputs.json \
  --concurrency-range 1:32:2 \
  --measurement-interval 10000 \
  --percentile=50,90,99 \
  --shape image:1x3x384x384 \
  -f perf_report.csv
```

| 检查 | 阈值 |
| :--- | :--- |
| 单 crop P99（batch ≤ 8） | ≤ 80ms |
| 吞吐（P99 约束下） | ≥ 150 crop/s |
| 显存峰值 | ≤ 18GB（留 4GB 余量） |
| 冷启动（加载到 ready） | ≤ 90s |
| 2h soak 显存增长 | ≤ 5% |
| 不同 batch 下 P99 抖动 | ≤ 20% |

**通过条件**：满足 SLO 且**保留 20% 余量**（即实测 P99 ≤ 0.8 × SLO），否则不发布。

### 6.8 打包进 Triton 仓库

```
model_repository/
├── ocsr_detector/
│   ├── config.pbtxt
│   └── 1/model.plan -> /models/ocsr/1.7.3/detector/model_sm75_fp16.plan
├── ocsr_encoder/
│   ├── config.pbtxt
│   └── 1/model.plan -> ...
├── ocsr_decoder/
│   ├── config.pbtxt
│   └── 1/
│       ├── model.py
│       ├── model.pt
│       └── decode_config.yaml
└── pathology_vit/...
```

**架构适配与热加载**：Triton 的 `config.pbtxt` 不能按 GPU 架构选文件，因此：

- Triton 直接挂载**可写的共享 PVC** `/models`（不是 emptyDir）；sync Job 与 Triton 同节点、挂同一个 PVC（见 `reference/k8s/model-sync-job.yaml`）；
- sync Job 读节点 `compute_cap`，把 `arch/sm_75/model_fp16.plan` 落到 `ocsr_encoder/{version}/model.plan`；`config.pbtxt` 只在首次写入，不在发布时改；
- initContainer **只在 registry 为空时灌种子并 chown**，不参与每次发布；如果每次启动都从 seed 拷贝，会把线上模型覆盖回旧版本；
- 校验 manifest 中的 arch 与节点一致，不一致则 sync Job 失败（fail fast）。

> 详细流程（sync → 显存预算 → 三模型 saga load → warmup → 切流）见 [`docs/03_train_to_serve_pipeline.md`](03_train_to_serve_pipeline.md) §7。

**版本策略**

```protobuf
# 必须是 latest/all，不能是 specific：specific 会把未列出的新版本挡在门外
version_policy: { latest { num_versions: 3 } }   # stable + canary + previous
```

- 新版本先 `load`，ready 后再导流；
- 回滚 = 权重归零 + 保留旧版本（见 §8）；
- 最多同时驻留 **3** 个版本（stable / canary / previous），超出按 LRU unload；`specific` 是常见的"新版本加载不了"根因。

### 6.9 签名与不可变

- CI 构建制品 → `cosign sign-blob manifest.yaml`（OIDC keyless）；
- sync Job 落位前调 `cosign verify-blob`，失败则不落位；initContainer 只校验种子仓库；
- MLflow 记录 manifest 的 sha256 与签名；
- 任何"手工改配置"都会导致 hash 不匹配，被拒绝——**强制所有变更走流水线**。

---

## 7. 在线推理平台（v1 缺失的主链路）

### 7.1 请求模型与 API 契约

**三种请求形态**

| 形态 | 入口 | 延迟目标 | 适用 |
| :--- | :--- | :--- | :--- |
| 同步单图 | `POST /v1/ocr/structure` | P95 350ms | 交互式框选/截图 |
| 异步任务 | `POST /v1/jobs` + 轮询/webhook | P95 10min/100 页 | 整份 PDF |
| 批量离线 | 内部 gRPC / Ray Data | 无 SLA | 历史数据回溯 |

**同步接口**

```http
POST /v1/ocr/structure
Authorization: Bearer <token>
Idempotency-Key: 7f3c...
X-Request-Priority: interactive | batch
Content-Type: multipart/form-data

image=<binary>; options={"return_bbox":true,"beam":3,"max_len":256}
```

```json
{
  "request_id": "01HQ...",
  "model": {"name": "ocsr", "version": "1.7.3"},
  "cached": false,
  "results": [
    {
      "smiles": "CC(=O)Oc1ccccc1C(=O)O",
      "smiles_canonical": "CC(=O)Oc1ccccc1C(=O)O",
      "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
      "confidence": 0.973,
      "valid": true,
      "bbox": [0.12, 0.33, 0.48, 0.61],
      "warnings": []
    }
  ],
  "timings_ms": {
    "auth": 2, "queue": 3, "decode": 7, "detect": 6,
    "crop": 2, "encode": 4, "decode_seq": 31, "post": 4, "total": 61
  }
}
```

**错误码（客户端可据此决策）**

| HTTP | code | 含义 | 可重试 |
| :---: | :--- | :--- | :---: |
| 400 | `invalid_image` | 无法解码/格式错误 | 否 |
| 413 | `payload_too_large` | > 20MB | 否 |
| 422 | `image_too_small` | 短边 < 48px | 否 |
| 429 | `rate_limited` | 超配额，带 `Retry-After` | 是（退避） |
| 503 | `model_unavailable` | 模型未加载/熔断 | 是（1s 后） |
| 504 | `inference_timeout` | 超过 deadline | 是（幂等） |
| 500 | `internal_error` | 未知 | 视情况 |

**响应头**：`X-Request-Id`、`X-Model-Version`、`X-Cache: hit|miss`、`Retry-After`、`X-Elapsed-Ms`。

**异步接口**

```
POST   /v1/jobs           → 202 {job_id, status:"queued", poll_url}
GET    /v1/jobs/{id}      → {status, progress, results_url, error}
DELETE /v1/jobs/{id}      → 取消（仅 queued/running）
POST   /v1/webhooks       → 注册回调（HMAC 签名）
```

**版本化**：URL 带 `/v1`；字段只增不删；破坏性变更升 `/v2` 并并行 6 个月。

### 7.2 服务拓扑

```
                    ┌──────────────┐
   Client ────────► │ Envoy Gateway│  TLS / 限流 / 权重路由 / 超时
                    └──────┬───────┘
                           ▼
                 ┌─────────────────────┐
                 │ ocsr-api (2~4 pod)  │  FastAPI + uvicorn
                 │  - 鉴权/配额/幂等    │
                 │  - 缓存/优先级队列   │
                 │  - 编排 Triton 调用  │
                 └───┬─────────┬───────┘
                     │         │
              ┌──────▼──┐  ┌───▼────────┐
              │ Redis   │  │ PG (元数据) │
              │ 缓存/队列│  └────────────┘
              └─────────┘
                     │ gRPC (HTTP/2, keepalive, 共享 channel)
                     ▼
        ┌────────────────────────────────────┐
        │ Triton (1 pod, 独占 2080 Ti)       │
        │  detector / encoder / decoder      │
        │  pathology_vit (低优先)            │
        └────────────────────────────────────┘
```

**为什么 orchestrator 不放进 Triton（BLS/ensemble）**：
- 需要 RDKit（Python，可能 segfault，需进程隔离）；
- 需要缓存、限流、幂等、审计；
- 需要 per-stage 超时与降级；
- ensemble 的错误传播是"一错全错"，无法局部降级。

**代价**：多 2 次 gRPC 往返（各 ~0.2–0.5ms），可接受；用 UDS/共享内存可进一步降低（v1.5）。

### 7.3 Triton 设计（核心）

#### 7.3.1 为什么是 Triton（与 TorchServe / Ray Serve / TF Serving 的取舍）

| 框架 | 优势 | 短板 | 适用判断 |
| :--- | :--- | :--- | :--- |
| **NVIDIA Triton** | 多后端（TRT/ONNX/PyTorch/Python）、动态批处理、优先级队列、模型版本、ensemble/BLS、原生 Prometheus、响应缓存、显存池 | 配置复杂；ensemble 调试成本高；Python backend 需要自己管 GIL/批处理 | **主选**：模型异构 + 延迟敏感 + 需要 TRT |
| TorchServe | PyTorch 原生、上手快、支持自定义 handler | 多框架/TRT 支持弱；批处理与版本管理不如 Triton；K8s 集成需自建 | 快速验证、纯 PyTorch 小模型 |
| Ray Serve | Python 组合能力强、按请求自动扩缩、支持 fractional GPU、适合多模型编排 | 每请求 Python 开销高；批处理/优先级不如 Triton；引入第二套运行时 | 离线批量推理、复杂 Python 编排 |
| TF Serving | TensorFlow 生态成熟、gRPC/版本管理稳定 | 只支持 TF；与 PyTorch/TRT 工作流不匹配 | 不适用本项目 |
| 自研 FastAPI + torch | 完全可控、最少依赖 | 要自己实现 batching、队列、版本、指标、GPU 共享——重复造轮子 | 仅做 orchestrator（本项目做法） |

**结论**：Triton 负责"模型执行"，FastAPI 负责"业务编排"，Ray Serve 只用于离线批量推理。三者边界清晰，避免"一个框架干所有事"。

**模型仓库与配置要点**

| 模型 | max_batch | queue delay | instances | 精度 | 说明 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `ocsr_detector` | 8 | 1,000µs | 1 | FP16/INT8 | 页面级，返回 bbox |
| `ocsr_encoder` | 16 | 2,000µs | 1 | FP16 | crop 级，返回特征 |
| `ocsr_decoder` | 8 | 3,000µs | 1（可调 2） | FP16 | 自回归，批量收益最大 |
| `pathology_vit` | 32 | 5,000µs | 1 | FP16 | 夜间/低优先 |

**`ocsr_decoder/config.pbtxt`（节选）**

```protobuf
name: "ocsr_decoder"
platform: "python"
max_batch_size: 8

input [
  { name: "features" data_type: TYPE_FP16 dims: [144, 1024] },
  { name: "beam"     data_type: TYPE_INT32 dims: [1] }
]
output [
  { name: "tokens" data_type: TYPE_INT32 dims: [256] },
  { name: "length" data_type: TYPE_INT32 dims: [1] },
  { name: "score"  data_type: TYPE_FP32 dims: [1] }
]

dynamic_batching {
  max_queue_delay_microseconds: 3000
  priority_levels: 2
  default_priority_level: 1
  priority_queue_policy {
    key: 0
    value: {
      timeout_action: REJECT
      default_timeout_microseconds: 5000
      max_queue_size: 64
    }
  }
  priority_queue_policy {
    key: 1
    value: { timeout_action: REJECT max_queue_size: 128 }
  }
}

instance_group [{ count: 1 kind: KIND_GPU }]
```

**优先级语义**

- 交互请求：`parameters: {"priority": "1"}`；
- 批处理：`priority: "0"`；
- 低优先级队列满 → 直接 `REJECT`（客户端收到 503，转异步），**绝不排队到尾延迟爆炸**；
- 防饿死：orchestrator 对等待 > 30s 的批请求自动提升（客户端侧 aging）。

**为什么不全部用 ensemble**

| 维度 | ensemble | 分阶段调用（本方案） |
| :--- | :--- | :--- |
| 跳数 | 1 次 | 3 次（+0.6ms） |
| batching | 整条链统一 batch，受最慢阶段限制 | 每阶段独立 batch，decoder 可跨请求批量 |
| 局部降级 | 难 | 易（只关 beam / 换 engine） |
| 错误定位 | 难（一个 ensemble 一个错误） | 易（span 分阶段） |
| 预处理灵活性 | 需固定 shape | 高（bbox 数可变） |

→ **主链路分阶段**；若未来某条子链（如 detector→crop）稳定，再用 ensemble 省一跳。

**Decoder 批量化解码（性能关键）**

```
单条串行: 150 步 × 0.2ms = 30ms，GPU 利用率 < 10%
8 条批量: 150 步共享，摊薄 ≈ 4ms/条，GPU 利用率 30–40%
```

实现见 §6.3 与 `reference/triton/model_repository/ocsr_decoder/1/model.py`。要点：

- 预填充（prefill）一次完成，KV cache 按 batch 分配；
- beam=3 时内部 batch = 8×3=24，需控制显存；
- 用静态 shape bucket（1/2/4/8）配合 CUDA Graph，避免动态 shape 重捕获；
- 终止条件整 batch 检查，避免逐条同步；
- 超时保护：`max_len` 硬上限 + 每步检查 deadline。

### 7.4 预处理/后处理一致性（Training-Serving Skew 的真正解法）

v1 只说"复用同一份算子代码"，这不够。必须做到**同一输入 → 同一像素 → 同一输出**。

| 环节 | 离线训练 | 在线推理 | 一致性措施 |
| :--- | :--- | :--- | :--- |
| 解码 | PIL/cv2 | nvJPEG/TurboJPEG | 统一用 `biopulse-chem-ops.decode_image`，nvJPEG 结果与 CPU 参考比对（≤ 2/255） |
| 色彩 | RGB | RGB | 显式 `convert("RGB")`，禁用 ICC 自动转换 |
| 缩放 | `INTER_AREA` | `INTER_AREA` | 同一函数、同一版本 |
| 归一化 | `(x/255-mean)/std` | 同 | 参数写入 `preprocess.yaml`，随模型版本锁定 |
| 检测后处理 | NMS 0.45/0.5 | 同 | 同一实现，阈值进 config |
| 分词 | vocab v3 | 同 | vocab hash 校验，不匹配则拒绝加载 |
| RDKit | 2024.3.3 | 同 | 版本钉死；在线用进程池隔离 |

**一致性测试（进 CI）**

```python
def test_offline_online_parity(golden_batch):
    offline = run_offline_pipeline(golden_batch)      # 训练侧代码
    online  = run_online_pipeline(golden_batch)       # API 调用
    assert pixel_diff(offline.decoded, online.decoded) <= 2
    assert exact_match_rate(offline.smiles, online.smiles) >= 0.995
```

**RDKit 隔离（必须）**：RDKit 对畸形 SMILES 偶发崩溃/超时。用 `concurrent.futures.ProcessPoolExecutor` + `timeout=50ms`，崩溃不影响主进程；超时返回 `valid=false` 而不是 500。

### 7.5 并发与内存

| 资源 | 配置 | 原因 |
| :--- | :--- | :--- |
| gRPC channel | 每 worker 1 个复用 channel | 避免每次建连 |
| `max_inflight` | 128（交互）/ 32（批） | 防止排队无限增长 |
| uvicorn workers | 2（4C 以上） | Python GIL；I/O 密集 |
| `/dev/shm` | 2Gi | PyTorch/Triton 共享内存 |
| `pinned_memory_pool_byte_size` | 256MB | 减少 H2D 拷贝开销 |
| `cuda_memory_pool_byte_size` | 512MB | 抑制碎片 |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | 长跑防碎片 |
| 文件描述符 | 65536 | 高并发连接 |
| 连接池 | PG 20、Redis 50 | 避免打爆 |

**请求体限制**：单图 ≤ 20MB，像素 ≤ 40MP；超过直接 413，防止解码 OOM（这是最常见的攻击面）。

**背压链路**：Envoy 并发限制 → API `Semaphore` → Redis 队列深度 → Triton 队列 → `REJECT` → 429。每一层都要有上限，不能只靠最底层。

### 7.6 缓存设计

| 层 | 键 | 存储 | TTL | 预期命中率 |
| :--- | :--- | :--- | :--- | :---: |
| L1 进程内 | `sha256(image)+model_ver` | LRU 10k | 10min | 5–10% |
| L2 Redis | 同上 + `preprocess_hash` | Redis | 7d | 30–60%（重复上传专利） |
| 负缓存 | `sha256(image)` 非法 | Redis | 1h | — |
| 模型缓存 | 制品 digest | 本地 NVMe | 永久 | 100% |
| RDKit 结果 | `smiles → inchikey` | LRU 50k | 1d | 20–40% |

**缓存正确性**：key 必须包含 `model_version + preprocess_version`；模型切换时**不清空缓存**（旧 key 自然失效），避免缓存击穿。灰度期间 stable 与 canary 的缓存互不污染。

**不缓存**：含 `X-No-Cache: true` 的请求；租户隔离场景（key 加 tenant）。

### 7.7 准入、流控与降级

**超时预算（逐级递减）**

| 层 | 预算 |
| :--- | :--- |
| Envoy | 3,000ms |
| API 总 deadline | 2,800ms |
| 排队 | 300ms |
| detector | 200ms |
| encoder | 300ms |
| decoder | 1,500ms |
| 后处理 | 100ms |
| 序列化/网络 | 200ms |

**限流**

```yaml
# Envoy local rate limit（每实例）
token_bucket: { max_tokens: 100, tokens_per_fill: 50, fill_interval: 1s }
# 每 API key（Redis 实现，跨实例一致）
tenant_quota: { interactive_rps: 20, batch_rps: 5, daily_pages: 200000 }
```

**重试策略**

| 场景 | 策略 |
| :--- | :--- |
| 客户端 429/503 | 指数退避 + jitter，最多 3 次 |
| 推理超时 | **不自动重试**（可能重复计费/放大负载），返回 504 由客户端决定 |
| 幂等 GET | 可重试 |
| 内部 gRPC `UNAVAILABLE` | 1 次快速重试（连接重建） |

**熔断**

- Triton 错误率 > 5%（30s 窗口）→ 熔断 15s；
- 半开：放 5 个探针，成功则恢复；
- 熔断期间：返回 503 + `Retry-After: 5`，同时告警。

**三级降级**

| 级别 | 触发 | 动作 | 质量影响 |
| :---: | :--- | :--- | :--- |
| L1 | P99 超 SLO 20% | decoder 从 beam=3 降到 greedy；`max_len` 256→192 | InChIKey -0.3~0.8pp |
| L2 | GPU 显存紧张/OOM | encoder 切 INT8；关闭非必要日志 | -0.2~0.5pp |
| L3 | 模型不可用/持续 5xx | 转异步队列，稍后重试；或返回缓存结果 | 延迟换可用性 |
| L4 | 全部失败 | 503 + Retry-After，页面提示"稍后重试" | 不可用 |

> **降级必须可观测**：每次降级打点 `ocsr_degraded_total{level}`，并在响应头 `X-Degraded: L1` 告知调用方。

### 7.8 自动扩缩的现实

**必须承认的约束**：只有一张推理卡，**Triton 副本数无法 > 1**。所以"K8s HPA 扩 Triton"在本环境是伪需求。

| 组件 | 扩缩方式 | 指标 | 边界 |
| :--- | :--- | :--- | :--- |
| `ocsr-api` | KEDA → HPA | CPU 60% 或 inflight > 64 | 2–6 副本 |
| `job-worker` | KEDA | Redis 队列深度 | 1–8 副本 |
| Triton | **不扩副本**；调 `instance_group` / batch | 队列深度、GPU 利用率 | 1 副本，实例 1–2 |
| `pathology_vit` | 定时（cron）加载/卸载 | 时间窗 | 夜间加载，日间卸载 |
| 未来第二张卡 | HPA + 自定义指标 | `nv_inference_queue_duration_us` | 2 副本 |

**冷启动**

| 阶段 | 耗时【估算】 |
| :--- | :--- |
| 拉镜像（本地 Harbor） | 10–30s |
| 加载 engine（3 个） | 20–40s |
| Python backend 初始化 + CUDA warmup | 10–20s |
| **合计** | **40–90s** |

对策：`minReplicas=1` 常驻；启动探针 `initialDelaySeconds=30, failureThreshold=10`；就绪前不接流量；预热请求（warmup 100 条）后才 ready；避免频繁重启（`PodDisruptionBudget` 注意：单副本 PDB 会阻塞节点 drain，需维护窗口）。

### 7.9 容量模型与压测

**基础服务时间（2080 Ti，FP16，batch 8）**【估算，需压测校准】

| 阶段 | 单次时间 | 备注 |
| :--- | :---: | :--- |
| detector（每页 1024²） | 8ms | batch 4 |
| encoder（每 crop 384²） | 1.5ms | batch 8 → 12ms |
| decoder（每 crop，beam=3） | 3.1ms | batch 8 → 25ms |
| 后处理（RDKit） | 3–8ms | CPU，进程池 |
| 预处理（解码+裁剪） | 5–10ms | CPU |

**单页成本**：8ms（detector）+ 5×3.1ms（decoder）+ 5×1.5ms（encoder）= 31ms GPU；CPU 侧约 40–60ms。

**容量公式**

```
pages_per_sec_peak = (daily_pages / 86400) * peak_factor
gpu_seconds_per_page = detector + n_crops * (encoder + decoder)
required_gpu = pages_per_sec_peak * gpu_seconds_per_page / target_utilization

日 150k 页, peak 3×:
  pages/s = 150000/86400*3 = 5.2
  gpu_s/page = 0.008 + 5*(0.0015+0.0031) = 0.031
  required_gpu = 5.2 * 0.031 / 0.6 = 0.27 GPU
```

**结论（重要）**：按 15 万页/天的假设，**GPU 只需 0.27 张**，真正的瓶颈在 **CPU（PDF 渲染 + RDKit + 图像解码）与编排**。这与"堆 GPU"的直觉相反，也是容量规划的价值所在。

**敏感性分析**

| 日页数 | 峰值 pages/s | 需要 GPU（60% 利用率） | 结论 |
| :---: | :---: | :---: | :--- |
| 150k | 5.2 | 0.27 | 单卡富余，可跑 canary + 病理 |
| 500k | 17.4 | 0.90 | 单卡接近上限 |
| 1M | 34.7 | 1.80 | 需第二张推理卡 |
| 2M | 69.4 | 3.60 | 需 4 卡或专用推理节点 |

**所以扩容策略应该是**：先加 CPU（渲染/后处理），GPU 到 1M 页/天再加卡；不要盲目上多卡。

**压测协议**

```bash
# 1) 模型级
perf_analyzer -m ocsr_decoder --concurrency-range 1:32:1 \
  --measurement-interval 10000 -f decoder_perf.csv

# 2) API 级（k6）
k6 run -e RATE=20 -e DURATION=10m loadtest/ocsr_sync.js

# 3) 混合负载（交互 + 批处理）
k6 run -e INTERACTIVE_RPS=15 -e BATCH_RPS=10 loadtest/mixed.js

# 4) soak
k6 run -e RATE=10 -e DURATION=4h loadtest/soak.js
```

**验收**：在 peak × 1.5 的负载下，P99 满足 SLO、错误率 < 0.5%、无显存增长、无队列雪崩。

### 7.10 多模型与多租户

| 机制 | 做法 |
| :--- | :--- |
| 租户隔离 | API key → tenant；Redis key 前缀；配额独立；日志带 tenant |
| 模型隔离 | 病理模型独立 model + 独立队列；夜间加载 |
| 优先级 | 交互 > 在线批 > 离线批 > 训练（训练不在此卡） |
| 显存配额 | 每个模型 manifest 声明峰值显存，加载前校验剩余 |
| 公平性 | 每租户令牌桶；单租户突发不影响他人 |
| 计费 | 按页/按 crop 记录用量，日聚合 |

**病理模型与 OCSR 抢卡的处理**：病理推理是长批量、低延迟敏感；OCSR 是短请求、高延迟敏感。方案：

1. 病理模型只在 20:00–08:00 加载（`cron` 控制 `load/unload`）；
2. 加载时预留 4GB 给 OCSR 峰值；
3. 病理请求 batch 32、chunk 化，单次不超过 200ms，避免长时间占用 SM；
4. 若白天必须跑，走低优先级队列，超时即拒绝。

### 7.11 故障与降级矩阵（在线）

| 故障 | 检测信号 | 影响 | 自动动作 | 人工 |
| :--- | :--- | :--- | :--- | :--- |
| GPU XID 79/48/94 | DCGM `XID_ERRORS` | 推理全挂 | 标记节点 unschedulable，重启 Triton；若反复 → 停止调度 | 换卡/降频 |
| GPU OOM | Triton log + `nv_inference_errors` | 部分请求 500 | 降 batch / 卸载病理模型 / 重启 | 分析峰值 |
| Triton 崩溃 | readiness 失败 | 全挂 40–90s | K8s 重启；启动期间 503 | 查 core dump |
| 模型加载失败 | startup probe | 新版本不可用 | **保留旧版本**，不切流 | 查 manifest/hash |
| engine 不兼容 | 加载日志 | 同上 | 回滚上一 engine | 重建 |
| MinIO 不可用 | 健康检查 | 异步任务失败；在线不受影响（不落盘） | 任务重试 + 暂停消费 | 恢复 |
| PG 不可用 | 连接失败 | 任务状态/审计受影响；在线可降级为无状态 | 缓存兜底；只读模式 | 恢复 |
| Redis 不可用 | 连接失败 | 缓存失效、限流失效 | 本地 LRU 兜底；限流切 Envoy | 恢复 |
| Redpanda 不可用 | lag/健康 | 日志与回流延迟 | 本地 spool 到磁盘，恢复后重放 | 恢复 |
| 请求洪峰 | 队列深度 | 延迟上升 | 限流 429 + 批请求转异步 | 扩容/沟通 |
| 毒请求（超大图） | 413/解码超时 | 单请求 | 拒绝 + 负缓存 | — |
| 证书过期 | 探针 | 全站不可用 | 告警 | 轮换 |

---

## 8. 渐进发布与实验

### 8.1 版本与路由模型

**三个独立的版本维度（v1 混为一谈）**

| 维度 | 标识 | 发布方式 | 回滚方式 |
| :--- | :--- | :--- | :--- |
| 模型版本 | Triton `model_version` + manifest | 双版本常驻 + 权重路由 | 权重归零 + unload |
| 服务运行时 | Triton 镜像 / 配置 | Argo Rollouts 蓝绿（短暂双实例） | 切回旧 ReplicaSet |
| 业务配置 | 阈值/beam/超时 | ConfigMap/Redis 热更新 | 改回旧值 |

**路由配置（PG/Redis，热加载）**

```json
{
  "model": "ocsr_encoder",
  "stable_version": 1,
  "canary_version": 2,
  "canary_weight": 5,
  "hash_key": "doc_id",
  "experiment_id": "exp-2026-12-ocsr-v2",
  "guardrails": {
    "max_error_rate": 0.01,
    "max_p99_ms": 90,
    "min_rdkit_valid": 0.995,
    "max_degraded_ratio": 0.02
  }
}
```

**分流**：`bucket = crc32(doc_id) % 100`；`bucket < canary_weight` → canary。用 `doc_id` 而非 `request_id`，保证同一文档多次请求命中间一版本（用户体验一致，指标可比）。无 `doc_id` 时用 `tenant + image_sha256`。

### 8.2 Shadow（影子）

```
请求 ──► stable（正常返回）
   └──► canary（异步复制，200ms 超时，丢弃结果）
```

- 影子流量**不参与**限流与配额（单独预算），避免影响主路径；
- 但影子**消耗真实 GPU**：默认按 10–20% 采样（或仅在夜间 100% 镜像），避免高峰期把利用率翻倍；
- 只比对、不返回；记录 `smiles_stable`、`smiles_canary`、`latency`、`valid`；
- 差异分析：exact match 率、InChIKey 差异、长度分布、方向性（谁更长/更短）；
- 影子运行 ≥ 24h 且覆盖 ≥ 10k crop 才允许进入 canary。

**影子不能替代 canary**：影子没有真实用户反馈，且可能因缓存/顺序不同产生偏差。

### 8.3 Canary

| 阶段 | 权重 | 最短时长 | 最小样本 | 进入下一阶段条件 |
| :---: | :---: | :--- | :---: | :--- |
| shadow | 0%（镜像） | 24h | 10k | 差异率 < 2%，无系统性错误 |
| canary-1 | 1% | 30min | 2k | guardrail 全绿 |
| canary-2 | 5% | 1h | 10k | 全绿 + 人工抽检 100 条 |
| canary-3 | 25% | 2h | 40k | 全绿 |
| canary-4 | 50% | 2h | 80k | 全绿 |
| promote | 100% | — | — | 观察 24h |

**Guardrail（每 30s 评估，连续 3 个窗口违反 → 回滚）**

| 指标 | 阈值 | 比较方式 |
| :--- | :--- | :--- |
| 5xx 率 | canary ≤ stable + 0.5pp | 绝对值 |
| P99 延迟 | canary ≤ stable × 1.2 | 相对 |
| RDKit 合法率 | canary ≥ 99.5% 且 ≥ stable − 0.2pp | 绝对 + 相对 |
| 空输出/超长率 | ≤ 0.5% | 绝对 |
| OOM/重启 | 0 | 绝对 |
| 降级比例 | ≤ 2% | 绝对 |

**自动回滚控制器**（`reference/tools/guardrail_controller.py` 骨架）

```python
while True:
    m = query_prometheus(canary_sli)
    if violations(m) >= 3:
        set_weight(0)
        unload_model(canary_version)      # 释放显存
        page_oncall("canary rolled back", m)
        break
    sleep(30)
```

回滚是**改权重 + unload**，不涉及 Pod，10 秒内生效（v1 的 Argo 方案做不到这一点）。

### 8.4 A/B 实验

**与 canary 的区别**：canary 验证"不出错"，A/B 验证"更好"。

| 项 | 设计 |
| :--- | :--- |
| 实验单元 | 文档（doc_id） |
| 分流 | 50/50，hash 固定 |
| 主指标 | 人工复核一致率（每周 2k 盲评） |
| 代理指标 | RDKit 合法率、InChIKey 匹配率（有参考答案的子集）、用户编辑率、重试率 |
| 护栏 | 延迟、错误率、成本/页 |
| 样本量 | 基线 96%，MDE 1pp，α=0.05，power=0.8 → 每臂 ≈ 5,300（保守取 6,000） |
| 时长 | 2–3 周（受人工复核速度限制） |
| 统计 | 两比例 z 检验 + 序贯监控（O'Brien-Fleming） |
| 决策 | 主指标显著 + 无护栏违反 + 人工定性评审通过 |

**曝光日志**（每个请求一条，异步）：

```json
{"experiment_id":"exp-2026-12-ocsr-v2","arm":"canary","doc_id":"...","request_id":"...","ts":...}
```

**为什么不能只看延迟**：模型"更快但更差"是典型的负向优化。OCSR 的业务价值是"化学家少改一个结构"，必须用人工复核做主指标。

### 8.5 回滚演练（月度）

| 场景 | 操作 | 目标 |
| :--- | :--- | :--- |
| 模型回滚 | 权重 100→0 + unload | ≤ 10s |
| 运行时回滚 | 切回旧 ReplicaSet | ≤ 120s |
| 配置回滚 | ConfigMap 回滚 + 热加载 | ≤ 30s |
| 数据回滚 | 数据集 tag 切回 + 重训（不即时） | 记录 RTO |
| 全链路 | 模拟 canary 指标恶化 | 自动回滚成功且告警 |

---

## 9. 可观测性

### 9.1 SLI / SLO / 错误预算

见 §1.3。落地方式：

- **SLI 由 Envoy + orchestrator 指标计算**，不依赖日志抽样；
- **错误预算**用 Prometheus recording rule 计算，Grafana 展示"本月剩余预算"；
- **发布冻结**由 CI 读取预算接口决定（预算 < 20% 时禁止非紧急发布）。

### 9.2 指标字典（节选）

| 指标 | 类型 | 标签 | 来源 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `ocsr_requests_total` | counter | endpoint, status, tenant, model_version, arm | API | RED / 灰度 |
| `ocsr_request_duration_seconds` | histogram | endpoint, model_version, arm | API | P50/P95/P99 |
| `ocsr_queue_wait_seconds` | histogram | priority | API | 排队 |
| `ocsr_cache_hits_total` | counter | layer | API | 缓存命中 |
| `ocsr_degraded_total` | counter | level, arm | API | 降级 |
| `ocsr_rdkit_valid_total` | counter | model_version, arm, result | API | 质量 / 灰度 |
| `ocsr_confidence_bucket` | histogram | model_version | API | 分布漂移 |
| `nv_inference_request_duration_us` | histogram | model, version | Triton | 模型延迟 |
| `nv_inference_queue_duration_us` | histogram | model, version | Triton | 排队 |
| `nv_inference_count` | counter | model, version | Triton | 吞吐 |
| `nv_inference_exec_count` | counter | model, version | Triton | batch 大小推断 |
| `DCGM_FI_DEV_GPU_UTIL` | gauge | gpu, instance | DCGM | 利用率 |
| `DCGM_FI_DEV_FB_USED` | gauge | gpu, instance | DCGM | 显存 |
| `DCGM_FI_DEV_XID_ERRORS` | gauge | gpu | DCGM | 故障 |
| `DCGM_FI_DEV_POWER_USAGE` | gauge | gpu | DCGM | 功耗/成本 |
| `flink_taskmanager_job_task_backPressuredTimeMsPerSecond` | gauge | job | Flink | 背压 |
| `spark_stage_duration_seconds` | histogram | app, stage | Spark | 批处理 |
| `ocsr_dataset_freshness_seconds` | gauge | dataset | 自定义 exporter | 数据新鲜度 |
| `ocsr_drift_psi` | gauge | feature, window | Flink | 漂移 |
| `ocsr_labeling_queue_depth` | gauge | — | PG exporter | 标注积压 |
| `ocsr_job_duration_seconds` | histogram | status | worker | 异步任务 |
| `ocsr_cost_per_1k_pages` | gauge | — | 成本 exporter | FinOps |

**基数控制**：禁止把 `request_id`、`doc_id`、`user_id` 作为 label；`model_version` 只保留当前 2 个；高基数维度放日志/trace，不进指标。

### 9.3 日志规范

```json
{
  "ts": "2026-12-05T10:00:00.123Z",
  "level": "INFO",
  "service": "ocsr-api",
  "trace_id": "4bf92f...",
  "span_id": "a3ce...",
  "request_id": "01HQ...",
  "tenant": "acme",
  "route": "/v1/ocr/structure",
  "status": 200,
  "elapsed_ms": 61,
  "model_version": "1.7.3",
  "cached": false,
  "degraded": null,
  "error_code": null
}
```

- **不记录**：原始图像、SMILES 全文（可选脱敏）、token、内网地址；
- 错误日志必须带 `error_code` 与 `stack_hash`（用于聚合）；
- 日志采样：INFO 1%，WARN/ERROR 100%；
- 保留 30 天（Loki），审计日志 180 天。

### 9.4 链路追踪（OpenTelemetry）

```
trace: POST /v1/ocr/structure
├─ http.server (61ms)
│  ├─ auth.verify (2ms)
│  ├─ cache.lookup (1ms)
│  ├─ queue.wait (3ms)
│  ├─ triton.detector (6ms)  attrs: batch=1, boxes=5
│  ├─ preprocess.crop (2ms)
│  ├─ triton.encoder (4ms)   attrs: batch=5
│  ├─ triton.decoder (31ms)  attrs: batch=5, beam=3, steps=142
│  ├─ postprocess.rdkit (4ms)
│  └─ persist.async (0ms, fire-and-forget)
```

- 采样：头部 1% + 尾部（错误/慢请求 100%）；
- `traceparent` 从 Envoy 透传到 gRPC metadata；
- Triton 侧开启 `--trace-config` 或由 orchestrator 手动埋点（推荐后者，避免 Triton trace 文件 IO）；
- 存储：Tempo + MinIO，保留 7 天。

### 9.5 模型质量与漂移监控

| 监控 | 方法 | 频率 | 阈值 |
| :--- | :--- | :--- | :--- |
| 在线合法率 | 每次预测 RDKit 校验 | 实时 | < 99.5% 告警 |
| 置信度分布 | 1h 窗口 histogram | 每小时 | PSI > 0.2 |
| SMILES 长度分布 | 1h 窗口 | 每小时 | KS p < 0.01 |
| 输入图像质量 | 模糊/DPI/尺寸分布 | 每天 | PSI > 0.2 |
| 来源分布 | doc source 占比 | 每天 | PSI > 0.2 |
| 嵌入漂移 | encoder 池化向量 → 32 维投影 → MMD | 每天 | 相对基线 > 阈值 |
| 人工反馈一致率 | feedback join | 每周 | < 96% |
| 冷启动/缓存 | 命中率、平均延迟 | 实时 | 命中率 < 20% 告警（可能 key 错） |

**漂移告警分级**：`warn`（PSI 0.2–0.25）→ 观察；`critical`（> 0.25 持续 3 天）→ 触发再训练评估，不一定立即重训。

**闭环**：漂移 → 主动学习选样 → 标注 → 增量训练 → 回归门禁 → 灰度。每一步都有负责人和 SLA（选样 3 天、标注 5 天、训练 3 天）。

### 9.6 告警规则（PromQL 节选）

```yaml
- alert: OcsrHighErrorRate
  expr: |
    sum(rate(ocsr_requests_total{status=~"5.."}[5m]))
    / sum(rate(ocsr_requests_total[5m])) > 0.01
  for: 5m
  severity: critical

- alert: OcsrP99Latency
  expr: |
    histogram_quantile(0.99,
      sum(rate(ocsr_request_duration_seconds_bucket[5m])) by (le)) > 0.8
  for: 10m
  severity: warning

- alert: TritonQueueBacklog
  expr: |
    sum(rate(nv_inference_queue_duration_us_sum[5m]))
    / sum(rate(nv_inference_queue_duration_us_count[5m])) > 30000
  for: 5m
  severity: warning

- alert: GpuXidError
  expr: DCGM_FI_DEV_XID_ERRORS > 0
  for: 1m
  severity: critical

- alert: GpuMemoryHigh
  expr: DCGM_FI_DEV_FB_USED / DCGM_FI_DEV_FB_TOTAL > 0.92
  for: 10m
  severity: warning

- alert: RdkitValidRateDrop
  expr: |
    sum(rate(ocsr_rdkit_valid_total{result="valid"}[30m]))
    / sum(rate(ocsr_rdkit_valid_total[30m])) < 0.995
  for: 15m
  severity: critical

- alert: ErrorBudgetBurn
  expr: |
    (1 - (sum(rate(ocsr_requests_total{status!~"5.."}[1h]))
          / sum(rate(ocsr_requests_total[1h])))) > 14.4 * 0.005
  for: 5m
  severity: critical
  annotations:
    action: "冻结发布，检查 §10.4 事故流程"
```

### 9.7 Dashboard 与 On-call

| Dashboard | 内容 | 受众 |
| :--- | :--- | :--- |
| 服务健康 | RED、SLO、错误预算、依赖状态 | SRE/值班 |
| 模型质量 | 合法率、置信度、漂移、人工一致率、灰度对比 | ML |
| 数据管道 | 各阶段吞吐、失败、DLQ、新鲜度、门禁结果 | 数据 |
| 成本与容量 | GPU 利用率、显存、功耗、$/千页、队列深度 | 负责人 |

**On-call**：1 人轮值；P1（全站不可用）5 分钟响应；P2（质量下降）30 分钟；所有 P1/P2 必须 48h 内出复盘（模板见 `reference/runbooks/incident.md`）。

---

## 10. 可靠性与容灾

### 10.1 单点与 HA 分析（必须诚实）

| 组件 | 现状 | 风险 | 缓解 | 可接受的停机 |
| :--- | :--- | :--- | :--- | :--- |
| K8s 控制面 | 1 台（Node-A） | 控制面挂 → 不能调度/改配置，**运行中 Pod 不受影响** | etcd 每日快照 + 季度恢复演练；关键变更避开单点期 | 30min |
| etcd | 与控制面同机 | 数据丢失 | 快照到 MinIO + 异地 | RPO 24h（可接受） |
| 推理 GPU | 1 张 | 全站不可用 | 备卡（冷备）+ 降级到 CPU/异步 + 维护窗口 | 2h |
| MinIO | 单实例 | 异步任务失败、模型拉取失败 | 对象锁 + 每日备份；在线路径不依赖 MinIO | 4h |
| PostgreSQL | 单实例 | 任务/审计受损 | WAL 归档 + 每日全量；在线可无状态降级 | 2h |
| Redis | 单实例 | 缓存/限流失效 | 本地 LRU 兜底；重启后预热 | 5min |
| Redpanda | 单实例 | 回流延迟 | 本地 spool + 重放 | 1h |
| local-path PV | 节点绑定 | Pod 漂移后数据不可用 | stateful 组件 nodeAffinity + 不做自动漂移 | — |

> **结论**：这套拓扑能承诺 99.5%，不能承诺 99.9%。若业务要求 99.9%，必须加第三台节点（控制面 quorum）+ 第二张推理卡 + MinIO 纠删码，成本见 §13。

### 10.2 备份与恢复

| 对象 | 方式 | 频率 | RPO | RTO | 验证 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| etcd | `etcdctl snapshot save` → MinIO | 每日 + 变更前 | 24h | 1h | 季度恢复演练 |
| PostgreSQL | pgBackRest 全量 + WAL 归档 | 全量每日，WAL 持续 | 15min | 2h | 月度恢复 |
| MinIO 元数据/配置 | `mc mirror` 到备份桶 | 每日 | 24h | 4h | 季度 |
| MinIO 数据 | 对象锁 + 跨盘/异地 copy | 每日增量 | 24h | 视量 | 季度抽检 |
| MLflow | PG + MinIO | 随上述 | 15min | 2h | 月度 |
| 模型制品 | MinIO 版本 + 保留 20 版 | 每次发布 | 0 | 10min | 每次发布 |
| K8s 清单 | Git（GitOps） | 每次变更 | 0 | 30min | 每次 |

**恢复演练脚本**（季度）：在隔离命名空间恢复 PG → 启动 MLflow → 拉取最近制品 → Triton 加载 → 跑 100 条 golden → 对比指标。

### 10.3 升级策略（最容易翻车的地方）

**升级顺序与门禁**

```
K8s 小版本 → 驱动 → CUDA → Triton → TensorRT → 模型 engine 重建 → 门禁 → 灰度
```

| 升级 | 风险 | 必须做的事 |
| :--- | :--- | :--- |
| 驱动 | 2080 Ti 魔改卡可能不兼容 | 先在 Node-B 单机验证 48h；保留旧驱动包；`nvidia-smi -q` + DCGM 全绿 |
| CUDA | PyTorch/TRT 版本矩阵 | 锁版本组合，跑 golden 推理 |
| TensorRT | engine 全部失效 | 重建 sm75/sm86，重跑三层门禁 |
| Triton | 模型配置兼容性 | 蓝绿部署，双实例短暂共存（显存足够） |
| K8s | API 废弃、CNI 变更 | 先在 Node-B 排空验证；控制面快照 |
| 模型 | 精度回退 | shadow → canary → 全量 |

**禁止**：在同一维护窗口同时升级驱动 + TRT + 模型（无法归因）。

**维护窗口**：每周日 02:00–04:00；紧急变更走 break-glass 流程（双人确认 + 事后复盘）。

### 10.4 事故响应

| 级别 | 定义 | 响应 | 沟通 |
| :---: | :--- | :--- | :--- |
| P1 | 全站不可用 / 数据泄露 | 5min | 立即通知 + 状态页 |
| P2 | 质量显著下降 / 部分租户不可用 | 30min | 1h 内更新 |
| P3 | 单功能异常 | 4h | 日报 |
| P4 | 无用户影响 | 下个迭代 | — |

**流程**：发现 → 止血（回滚/降级/限流）→ 定位 → 修复 → 复盘（5 Whys）→ 行动项（有 owner 和 deadline）。

---

## 11. 性能工程（JD 的 latency / throughput / cost tradeoff）

### 11.1 延迟预算（同步单 crop，batch=1，2080 Ti）

| 阶段 | P50 | P99 | 优化手段 | 可压缩空间 |
| :--- | ---: | ---: | :--- | :--- |
| 网络 + TLS | 3ms | 8ms | keep-alive、HTTP/2、同区域 | 小 |
| 鉴权 + 限流 | 1ms | 3ms | 本地缓存 token | 小 |
| 缓存查询 | 0.5ms | 2ms | 本地 LRU 优先 | 小 |
| 图像解码 | 5ms | 12ms | nvJPEG/TurboJPEG | **3–5×** |
| 检测 | 4ms | 8ms | TRT FP16/INT8 | 1.5–2× |
| 裁剪/校正 | 1ms | 3ms | 预分配、避免拷贝 | 小 |
| 编码 | 3ms | 7ms | TRT + CUDA Graph | 1.2–1.5× |
| 解码（自回归） | 22ms | 45ms | 批量、KV cache、greedy 降级 | **2–4×** |
| RDKit 后处理 | 2ms | 6ms | 进程池、缓存、C++ API | 1.5× |
| 序列化 | 0.5ms | 2ms | orjson | 小 |
| **合计** | **42ms** | **96ms** | — | — |

> P99 96ms 略高于 SLO 80ms 的原因：P99 包含 GC/调度抖动。通过 CUDA Graph、预热、CPU 绑核把 P99 压到 80ms 以内；若压不下去，把 SLO 改为 100ms 并说明依据，**不要写一个自己都测不到的数字**。

### 11.2 性能剖析方法（先测量，再优化）

| 工具 | 用途 | 命令/说明 |
| :--- | :--- | :--- |
| `nsys profile` | 端到端 GPU/CPU 时间线，找气泡 | `nsys profile -t cuda,nvtx,osrt python ...` |
| `ncu` | 单 kernel 瓶颈（带宽/占用率） | `ncu --set full -o report ...` |
| `trtexec --dumpProfile` | 逐层耗时 | 找异常层 |
| `perf_analyzer` | 服务级 batch/并发曲线 | 见 §6.7 |
| `py-spy` | Python 侧热点（解码循环） | `py-spy record -o flame.svg` |
| DCGM | 利用率/显存/功耗/温度 | Grafana |
| `torch.profiler` | 训练侧算子耗时 | `with profile(...)` |
| `iostat`/`pidstat` | 数据加载瓶颈 | 判断是否 CPU 饿死 GPU |

**测量纪律**：固定时钟（`nvidia-smi -lgc`）、关闭其他负载、预热 100 次、报告 P50/P90/P99 而非均值、记录 batch 与并发。

### 11.3 优化清单（按收益排序）

| # | 优化 | 预期收益 | 风险/成本 | 状态 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | TRT FP16（vs PyTorch eager） | 2–3× | 精度需门禁 | P0 |
| 2 | decoder 跨请求批量 | 2–4× | 实现复杂 | P0 |
| 3 | KV cache | 1.5–2× | 显存 | P0 |
| 4 | nvJPEG 解码 | 3–5×（解码段） | 像素一致性 | P0 |
| 5 | CUDA Graph（固定 batch bucket） | 10–20% | 动态 shape 受限 | P1 |
| 6 | TRT `--useCudaGraph` | 5–15% | 同上 | P1 |
| 7 | `torch.compile(mode="max-autotune")` | 10–20% | 编译时间/兼容 | P1 |
| 8 | 算子融合（QKV/RMSNorm/RoPE） | 5–15% | 代码复杂度 | P2 |
| 9 | pinned memory + 共享内存 | 5–10% | 配置 | P1 |
| 10 | 静态 shape + 去动态轴 | 5–10% | 灵活性 | P1 |
| 11 | timing cache 复用 | 构建时间 -50% | 无 | P1 |
| 12 | 减少 per-token 同步（CPU/GPU overlap） | 10–30% | 需重构 | P2 |
| 13 | 结果缓存 | 命中即 0 延迟 | 一致性 | P0 |
| 14 | CPU 绑核 + NUMA | 3–8% | 运维 | P2 |

**GPU kernel 层面的具体动作**（对应 JD 的 "GPU kernel optimization"）：

- TRT tactic 选择：`--builderOptimizationLevel=5`，对 attention 层尝试不同 tactic，记录逐层耗时；
- 自定义 plugin：Turing 不支持 FlashAttention-2，若 attention 成为瓶颈，可接 xFormers 的 memory-efficient attention 或手写 fused softmax；
- 精度：FP16 累加在 decoder 上可能导致 logits 溢出，使用 FP32 accumulate（TRT 默认）并验证；
- 显存：预分配 KV cache 池，避免每请求 `torch.empty`；
- 避免 `.item()`/`.cpu()` 在解码循环内，改为整 batch 判断终止；
- 用小 batch bucket（1/2/4/8）分别 capture CUDA Graph，避免 padding 浪费。

### 11.4 权衡曲线（必须能画出来）

| 维度 | 曲线 | 决策点 |
| :--- | :--- | :--- |
| batch vs 延迟 | batch↑ → 吞吐↑、P99↑ | 用 SLO 反推 max batch |
| beam vs 精度/延迟 | beam 3→1：延迟 -30%，InChIKey -0.5pp | 默认 3，降级时 1 |
| 分辨率 vs 精度/延迟 | 384→512：精度 +0.5pp，延迟 +70% | 维持 384 |
| INT8 vs 精度/速度 | 1.5–2× 速度，-0.3pp | 仅 detector |
| 缓存 TTL vs 新鲜度 | TTL↑ 命中↑，陈旧风险 | 7d + 版本隔离 |
| 副本/实例 vs 成本 | 实例↑ 吞吐↑、显存↑ | 1 实例起步 |

> **面试/评审要点**：不要只给"最优解"，要给"曲线 + 约束 + 选择的理由"。例如"我们选 beam=3 而不是 5，因为 InChIKey 只差 0.1pp 但延迟增加 60%"。

---

## 12. 安全、合规与数据治理

### 12.1 威胁模型（STRIDE 简版）

| 威胁 | 场景 | 缓解 |
| :--- | :--- | :--- |
| Spoofing | 伪造 API key | OIDC/JWT + mTLS（内部） |
| Tampering | 篡改模型制品 | cosign 签名 + hash 校验 |
| Repudiation | 否认操作 | 审计日志（谁在何时改了权重/模型） |
| Information disclosure | 病理图像泄露 | 加密、最小权限、访问审计 |
| DoS | 超大图/高频请求 | 体积限制、限流、并发上限 |
| Elevation | 容器逃逸 | 非 root、只读根、drop capabilities、seccomp |
| SSRF | 通过 URL 拉取图片 | **不接受远程 URL**，只接受上传或对象存储内引用 |

### 12.2 供应链

| 环节 | 措施 |
| :--- | :--- |
| 基础镜像 | 只用 NVIDIA/Harbor 可信源，digest 固定 |
| 依赖 | `pip-compile` 锁版本 + `pip-audit` |
| 构建 | 多阶段、最小运行时、非 root |
| 扫描 | Trivy（HIGH/CRITICAL 阻断）+ SBOM |
| 签名 | cosign keyless，Kyverno 验签 |
| 部署 | 只允许签名镜像；禁止 `kubectl exec` 改文件（审计告警） |
| 模型 | manifest 签名；engine hash 校验 |

### 12.3 网络与访问

```yaml
# 默认拒绝，按需放行（示例）
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: default-deny, namespace: bp-online}
spec:
  podSelector: {}
  policyTypes: [Ingress, Egress]
---
# ocsr-api 只允许: Envoy 入站; Triton/Redis/PG/Redpanda 出站; DNS
```

- 数据库只允许同命名空间访问；
- Triton 只允许 `ocsr-api` 访问；
- MinIO 只允许 API/worker/Airflow/Spark；
- 管理端口（Triton 8002、DCGM 9400）不对公网暴露。

### 12.4 密钥与身份

| 项 | 方案 |
| :--- | :--- |
| K8s Secret | Sealed Secrets（Git 可存密文）或 External Secrets + Vault |
| 数据库密码 | 自动轮换（每 90 天） |
| MinIO | STS 临时凭证，按桶/前缀授权 |
| API key | 哈希存储，前缀可识别，支持吊销 |
| 内部服务 | mTLS（cert-manager） |
| 人工访问 | SSO + RBAC + 会话录制（生产） |

### 12.5 数据分级与合规

| 级别 | 数据 | 要求 |
| :--- | :--- | :--- |
| L1 公开 | 专利 PDF、公开文献 | 正常存储，注意来源许可 |
| L2 内部 | 预测结果、实验数据 | 访问控制、审计 |
| L3 敏感 | 病理图像（可能含患者信息）、标注员信息 | 加密、脱敏、最小化、留存策略、访问审批 |
| L4 机密 | 密钥、凭证 | Vault、不落盘、不日志 |

**合规动作**

- 专利数据：核对来源许可（USPTO 公共领域、EPO 条款），记录 `license` 字段；
- 病理数据：去标识化（DICOM 头清理）、单独存储桶、访问审计、按项目保留期删除；
- 个人信息（标注员/用户）：最小化收集，支持删除请求；
- 数据出境：本地部署，默认不出境；
- 审计：谁访问了 L3 数据、谁改了模型权重、谁导出了结果。

### 12.6 审计

| 事件 | 记录 | 保留 |
| :--- | :--- | :--- |
| 模型发布/回滚 | 操作人、版本、时间、原因 | 永久 |
| 权重变更 | 前后值、操作人 | 1 年 |
| L3 数据访问 | 用户、对象、动作 | 1 年 |
| 权限变更 | 主体、角色、操作人 | 1 年 |
| API key 创建/吊销 | 主体、时间 | 1 年 |

---

## 13. 成本与 FinOps

### 13.1 成本构成

| 项 | 金额【估算】 | 说明 |
| :--- | ---: | :--- |
| 3090 主机 | ¥20,000 | GPU ¥12k + 主机 ¥8k |
| 2080 Ti 22G 主机 | ¥14,000 | GPU ¥6k + 主机 ¥8k |
| 存储（2TB+1TB NVMe） | ¥2,000 | — |
| 网络（10GbE 网卡/交换机） | ¥2,000 | 可选但强烈建议 |
| **一次性合计** | **¥38,000** | — |
| 电费 | ¥350/月 | 0.6kW × 24h × 0.7 元/kWh |
| 折旧 | ¥1,056/月 | 3 年直线 |
| **月度固定** | **≈ ¥1,400** | 不含人力 |

### 13.2 单位成本

```
月度固定成本 ≈ ¥1,406（折旧 38,000/36 = ¥1,056 + 电费 ¥350）
每月可用 GPU 时间 = 2 张 × 730h = 1,460 GPU-H
→ ¥1,406 / 1,460 ≈ ¥0.96/GPU-H

单页 GPU 时间 ≈ 31ms = 31/3600 ≈ 8.6e-6 GPU-H
按 15 万页/天（450 万页/月）：
  月 GPU 时间 = 4.5e6 × 8.6e-6 ≈ 38.7 GPU-H（约占可用时间 2.6%）
  边际算力成本 = 38.7 × 0.96 ≈ ¥37/月
  完全分摊成本 = ¥1,406 / 4,500 千页 ≈ ¥0.31/千页
```

> 注意区分两个口径：**边际成本**（只算实际消耗的 GPU-H，约 ¥0.008/千页）与**完全分摊成本**（把闲置容量也摊到页上，约 ¥0.31/千页）。对外报价用后者，做扩容决策用前者。

**加入人力后的真实成本**（更重要）：

| 项 | 月度 | 分摊到 450 万页/月 |
| :--- | ---: | ---: |
| 基础设施 | ¥1,400 | ¥0.31/千页 |
| 标注（24k/12 周 ≈ 8k/月 × ¥0.5） | ¥4,000 | ¥0.89/千页 |
| 工程人力（1.5 FTE，¥40k/月） | ¥60,000 | ¥13.3/千页 |
| **合计** | **¥65,400** | **≈ ¥14.5/千页** |

> **结论**：**算力成本可以忽略，人力（工程 + 标注）才是主要成本**。所以优化方向不是"省 GPU"，而是"减少人工返工"——提高精度、减少标注量、自动化门禁。这是 FinOps 在本场景的正确结论，与"堆 GPU 省钱"的直觉相反。

### 13.3 成本优化动作

| 动作 | 收益 | 风险 |
| :--- | :--- | :--- |
| 夜间批处理填谷 | GPU 利用率 +20% | 与在线争抢（用优先级） |
| 功耗上限（`nvidia-smi -pl 250`） | 电费 -15%，性能 -5% | 延迟略升 |
| 结果缓存 | 重复请求成本 -30~60% | 一致性 |
| 数据生命周期 | 存储 -50%+ | 重算成本 |
| INT8 detector | 推理成本 -30% | 精度门禁 |
| 标注主动学习 | 标注量 -50% | 需评估 |
| 关闭闲置模型 | 显存/功耗 | 冷启动 |

### 13.4 成本看板

- `$/千页`、`$/千次推理`、`GPU-H/天`、`GPU 利用率`、`闲置时长`、`存储增长`；
- 按 tenant 分摊；
- 异常检测：单页 GPU 时间突增 30% → 可能是模型退化或输入变化。

---

## 14. CI/CD、测试与质量体系

### 14.1 流水线

```
PR:
  lint (ruff) + type (mypy) + unit (pytest, 5min)
  → 数据契约测试（schema, 100 条样本）
  → 构建镜像（多阶段）
  → 容器扫描（Trivy）
  → 模型单元测试（CPU ONNX，5 条 golden）

Merge to main:
  → 构建并推送（签名）
  → 部署 staging（GitOps/Argo CD）
  → 集成测试（MiniCluster + Triton CPU + 100 条 golden）
  → 端到端（API → Triton → 结果校验）

Nightly:
  → GPU 集成测试（Node-B 维护窗口或独立 runner）
  → perf_analyzer 回归（>10% 退化阻断）
  → 数据门禁全量（抽样 10%）
  → 影子回放 10k 历史请求

Release:
  → 训练 → 导出 → 编译 → 三层门禁 → 注册 → shadow → canary
```

### 14.2 测试矩阵

| 层 | 对象 | 工具 | 数量/频率 | 阻断 |
| :--- | :--- | :--- | :--- | :---: |
| 单元 | chem-ops、后处理、schema | pytest + hypothesis | 300+，每次 PR | ✅ |
| 契约 | API OpenAPI、Triton config | schemathesis / 自定义 lint | 每次 PR | ✅ |
| 集成 | Spark/Flink 本地 | MiniCluster + local[2] | 50 条，每次 PR | ✅ |
| 模型回归 | golden 5k | pytest + ONNX CPU | 每日 | ✅ |
| 精度门禁 | ONNX/TRT/线上 | 自定义 | 每次发布 | ✅ |
| 性能 | 延迟/吞吐 | perf_analyzer | 每晚 | ✅（>10%） |
| 负载 | API 混合 | k6 | 每周 | 告警 |
| 影子 | 真实流量回放 | 自定义 | 每次发布前 | ✅ |
| 混沌 | 故障注入 | chaos-mesh | 每月 | 告警 |
| 升级 | 驱动/TRT/Triton | 矩阵 | 每季度 | ✅ |

**关键测试示例**

```python
# 1) 预处理一致性
def test_preprocess_parity(golden):
    for img in golden:
        a = chem_ops.decode_cpu(img)      # 训练侧
        b = chem_ops.decode_gpu(img)      # 推理侧
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 2

# 2) 输出稳定性（同输入同版本）
def test_deterministic_inference(api, image):
    r1, r2 = api.predict(image), api.predict(image)
    assert r1.smiles == r2.smiles

# 3) 降级路径
def test_degraded_greedy(monkeypatch):
    monkeypatch.setenv("DECODER_BEAM", "1")
    assert api.health()["degraded"] is None
    assert api.predict(img).warnings == ["beam_reduced"]

# 4) 熔断
def test_circuit_breaker(triton_stub):
    triton_stub.fail_next(10)
    for _ in range(10): api.predict(img)
    assert api.predict(img).status_code == 503
```

### 14.3 数据与模型测试

| 测试 | 说明 |
| :--- | :--- |
| 属性测试 | canonical SMILES 幂等；round-trip（SMILES→mol→SMILES） |
| 不变性 | 轻微旋转/JPEG 压缩后结果不变（±容差） |
| 鲁棒性 | 低 DPI、模糊、反色、水印 |
| 切片回归 | 每个切片单独门禁，防止"总体达标、长尾崩" |
| 校准 | ECE < 0.05；置信度分桶准确率单调 |
| 泄漏 | InChIKey/scaffold/family 三重零交集 |

### 14.4 GitOps 与环境

| 环境 | 用途 | 数据 | 模型 |
| :--- | :--- | :--- | :--- |
| dev | 开发 | 100 条样本 | 最新 |
| staging | 集成/验收 | 5k golden | 候选 |
| prod | 生产 | 全量 | stable + canary |

- 所有 K8s 清单在 Git；Argo CD 同步；禁止 `kubectl apply` 手工改；
- 配置与镜像分离，配置用 ConfigMap/Secret + 版本号；
- 数据库迁移向前兼容（先加列后用，删除分两步）。

---

## 15. 交付计划（v1 的 4 周改为可执行的双路径）

### 15.1 人力假设

| 角色 | 投入 | 职责 |
| :--- | :---: | :--- |
| 平台/Infra | 0.5 FTE | K8s、存储、网络、可观测、CI/CD、安全 |
| ML Infra | 1.0 FTE | 数据管线、训练框架、Triton、发布流水线 |
| ML Engineer | 1.0 FTE | 模型、训练、评估、精度 |
| 数据/标注运营 | 0.5 FTE | 标注队列、质检、外包管理 |
| 产品/QA | 0.25 FTE | 需求、验收、用户反馈 |

**3 人 × 12 周**是完整版；**单人 8 周**是 MVP（见 §15.3）。v1 的"4 周"在 2 人投入下不成立。

### 15.2 12 周计划（完整版）

| 周 | 里程碑 | 交付物 | DoD（可验收） | 主责 |
| :---: | :--- | :--- | :--- | :--- |
| W1 | 底座与护栏 | K8s 加固、MinIO/PG/Redis/Redpanda、Prometheus/Grafana/DCGM、Harbor、GitOps、NetworkPolicy | 一次 push 自动部署 staging；DCGM 指标可见；备份脚本跑通 | Infra |
| W2 | 数据契约与批处理 MVP | Iceberg 表、Spark 渲染/检测/裁剪、去重、切分、WebDataset、门禁 | 产出 `ocsr-v0.1`（20k 页）；门禁全绿；训练可读 | 数据 |
| W3 | 训练基线 + 实验管理 | detector + encoder-decoder 基线、MLflow、复现 manifest、bench 脚本 | val InChIKey ≥ 90%；复现差异 ≤ 0.5pp；预算表被实测替换 | ML |
| W4 | 精度攻坚 + 评估协议 | 错误分类、增强调优、切片评估、校准 | InChIKey ≥ 96%、valid ≥ 99.5%；切片报告完整 | ML |
| W5 | 制品与导出 | 制品规范、ONNX、TRT sm75/sm86、L1/L2 门禁 | 三层门禁脚本可跑；engine 可被 Triton 加载 | ML Infra |
| W6 | 服务 MVP | Triton 部署、model repo、API（同步+异步）、缓存、降级、基础看板 | 单图 P95 < 350ms；100 页 < 10min；缓存命中 > 30% | ML Infra |
| W7 | 性能与容量 | batching 调优、CUDA Graph、nvJPEG、perf_analyzer、压测 | SLO 达标 + 20% 余量；压测报告；容量结论 | ML Infra |
| W8 | 灰度与回滚 | 路由、shadow、canary、guardrail controller、回滚演练 | 5% canary 自动回滚 < 10s（有录像/日志） | ML Infra |
| W9 | 流与主动学习 | Redpanda、Flink 难例挖掘、标注队列、feedback join | 低置信度 5min 内入队；标注回写可触发新数据集 | 数据 |
| W10 | 实验与质量闭环 | A/B 框架、曝光日志、人工盲评、漂移看板 | 完整跑通一个实验并出结论文档 | ML |
| W11 | 可靠性与容灾 | chaos、备份恢复、升级矩阵、runbook、on-call | 杀 Triton/断 MinIO/GPU 故障三类演练通过；RTO 达标 | Infra |
| W12 | 硬化与移交 | 文档、model card、SLO review、成本看板、roadmap | §17 验收清单全绿；新人 1 天跑通 | 全员 |

**关键路径**：数据（W2）→ 训练（W3-4）→ 导出/门禁（W5）→ 服务（W6-7）→ 灰度（W8）。W9-10 可与 W6-8 部分并行。

**缓冲**：每周留 0.5 天；W5 与 W8 各留 1 周缓冲（最易超期）。

### 15.3 8 周单人 MVP（先证明主链路）

| 周 | 目标 | 砍掉什么 |
| :---: | :--- | :--- |
| W1 | 单机 K8s + MinIO + PG + 1 GPU Triton 跑通 | 控制面 HA、HAMi、Argo |
| W2 | 10k crop 数据集 + 简单切分 + 训练可读 | Iceberg（用 Parquet + PG 元数据）、Flink |
| W3 | 训练基线 + MLflow | HPO、主动学习 |
| W4 | 导出 ONNX + 单卡 TRT + L1/L2 门禁 | sm86 引擎（只服务 2080Ti） |
| W5 | API + Triton + 缓存 + 异步任务 | 多租户、A/B |
| W6 | 压测 + 调优 + 看板 | 病理模型 |
| W7 | shadow + canary + 回滚 | Flink 回流（用定时扫 PG 代替） |
| W8 | 文档 + 故障演练 + 成本表 | — |

**MVP 的验收**：单图 P95 < 500ms、100 页 < 15min、灰度回滚 < 30s、复现差异 < 1pp、一条命令拉起全栈。**先证明"能端到端跑"，再补"平台感"**。

### 15.4 里程碑风险与决策点

| 决策点 | 时间 | 如果失败 |
| :--- | :--- | :--- |
| 数据量/标注是否到位 | W2 末 | 缩小范围到 30k 样本，先做单栏专利 |
| 基线精度是否达标 | W4 末 | 换 backbone（ConvNeXt/Donut）、增加合成数据、降低目标 |
| TRT 是否支持 decoder | W5 初 | 走 Python backend FP16（本方案默认已选） |
| 延迟是否达标 | W7 中 | 降级 beam、缩小分辨率、加卡 |
| 灰度是否安全 | W8 末 | 延长 shadow、缩小白名单 |

---

## 16. 风险登记册

| ID | 风险 | 概率 | 影响 | 触发信号 | 缓解 | 负责人 |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| R-1 | 2080 Ti 魔改 22G 驱动不稳定/掉卡 | 高 | 高 | XID、花屏、掉驱动 | 固定驱动版本；memtest 48h；降功耗；备卡；监控 XID | Infra |
| R-2 | decoder 无法 TRT 化/精度不达标 | 高 | 中 | ONNX 导出失败/掉点 | 默认 Python backend FP16；保留 eager 回退 | ML Infra |
| R-3 | 专利数据许可/来源受限 | 中 | 高 | 法务反馈 | 优先 USPTO 公共数据；记录 license；可替换数据源 | 产品 |
| R-4 | 标注产能不足（24k/12 周） | 中 | 高 | 队列积压 > 5k | 外包 + 主动学习减量；先做高价值切片 | 数据 |
| R-5 | 单 GPU 无冗余，故障即全站不可用 | 中 | 高 | 无备卡 | 备卡 + 降级 + 维护窗口；接受 99.5% | Infra |
| R-6 | 范围蔓延（病理/多模态/多租户一起上） | 高 | 中 | 需求增加 | 非目标清单 + MVP 冻结 | 负责人 |
| R-7 | 双架构 engine 矩阵维护成本 | 中 | 中 | 每次发布 2 套构建 | 缓存 + 自动化；只对 2080Ti 做 INT8 | ML Infra |
| R-8 | 训练 OOM / 收敛慢 | 中 | 中 | loss NaN、显存峰值 | checkpointing、梯度累积、8bit Adam、降分辨率 | ML |
| R-9 | 存储增长超预期 | 中 | 中 | 磁盘 > 80% | 生命周期、引用计数、压缩、冷数据删除 | Infra |
| R-10 | Airflow 在大 fan-out 下不稳 | 中 | 中 | scheduler 延迟、任务堆积 | fan-out 交 Argo；Airflow 只做阶段 | Infra |
| R-11 | 电网/散热/噪音（家用环境） | 中 | 低 | 温度 > 85°C、降频 | 功耗上限、风道、温度告警 | Infra |
| R-12 | 关键人依赖（1 人懂全部） | 高 | 中 | 请假即停滞 | 文档、runbook、配对、录屏 | 负责人 |
| R-13 | 精度在真实专利上低于测试集 | 高 | 高 | 线上合法率/一致率下降 | 真实分布测试集、按来源切片、持续标注 | ML |
| R-14 | 安全事件（镜像/密钥/数据） | 低 | 高 | 扫描告警、异常访问 | 签名、扫描、最小权限、审计 | Infra |

---

## 17. 附录与验收清单

### 17.1 参考实现索引

| 文件 | 内容 |
| :--- | :--- |
| `docs/03_train_to_serve_pipeline.md` | **训练完成 → 在线推理的无缝发布管道**（契约/状态机/热加载/切流/回滚） |
| `docs/04_multi_tenant_and_scheduling.md` | **多用户、资源切割、抢占与公平调度** |
| `docs/05_product_form_and_stack.md` | **产品形态（服务 vs 前后端产品）与技术栈选型** |
| `docs/06_product_vs_jd.md` | **你的理解 vs JD 三张图；多任务 TaskSpec 抽象** |
| `reference/tasks/taskspec.yaml` | TaskSpec CRD + OCSR/图像分类示例 |
| `reference/api/openapi.yaml` | 同步/异步 API 契约 |
| `reference/triton/model_repository/ocsr_encoder/config.pbtxt` | TRT 模型配置（batching/优先级/实例） |
| `reference/triton/model_repository/ocsr_decoder/config.pbtxt` | Python backend 配置 |
| `reference/triton/model_repository/ocsr_decoder/1/model.py` | 批量化解码骨架（KV cache + beam） |
| `reference/k8s/triton-deployment.yaml` | 独占 GPU、探针、资源、拓扑 |
| `reference/k8s/keda-scaledobject.yaml` | API/worker 扩缩 |
| `reference/k8s/networkpolicy.yaml` | 默认拒绝 |
| `reference/dags/ocsr_train_to_serve.py` | Airflow 编排（KPO + 门禁 + 注册） |
| `reference/tools/export_onnx.py` | 导出 + L1 门禁 |
| `reference/tools/build_trt.sh` | sm75/sm86 构建 + 缓存 |
| `reference/tools/parity_gate.py` | 三层精度门禁 |
| `reference/tools/guardrail_controller.py` | 灰度自动回滚 |
| `reference/release/controller.py` | 发布状态机 + 对账循环 |
| `reference/release/triton_admin.py` | Triton load/unload/ready + saga |
| `reference/release/route.py` | Redis 路由原子切换 |
| `reference/k8s/tenancy/*` | 配额/优先级/Kueue/Kyverno/HAMi/JobSet |
| `reference/tools/gpu_lease.py` | 2 卡现状的工作负载级互斥/抢占 |
| `reference/tools/quota_report.py` | 团队 GPU-Hour 报表 |
| `reference/contracts/dataset_contract.py` | Pandera 契约 |
| `reference/runbooks/` | 故障处理手册 |

### 17.2 交付验收清单（Definition of Done）

**功能**

- [ ] 单图同步：返回 canonical SMILES / InChIKey / 置信度 / bbox / 分阶段耗时
- [ ] PDF 异步：上传 → 排队 → 分页 → 聚合 → webhook
- [ ] 幂等：同一 `Idempotency-Key` 不重复计费/重复计算
- [ ] 缓存：相同图片 + 模型版本命中；模型切换不脏读
- [ ] 灰度：1%→5%→25%→100% 可配置；回滚 ≤ 10s
- [ ] 标注回流：低置信度 5min 内入队；人工修正可进入下一轮训练

**性能**

- [ ] 单 crop P99 ≤ 80ms（batch ≤ 8）
- [ ] 单图 API P95 ≤ 350ms
- [ ] 100 页 PDF P95 ≤ 10min
- [ ] 峰值 1.5× 负载下错误率 < 0.5%、无队列雪崩
- [ ] 2h soak 显存增长 ≤ 5%

**质量**

- [ ] golden InChIKey ≥ 96%、RDKit valid ≥ 99.5%
- [ ] 三层精度门禁全部通过（ONNX/TRT/Triton）
- [ ] 切片报告完整（骨架/来源/质量/结构类型）
- [ ] 复现：同 manifest 指标差异 ≤ 0.2pp

**可靠性**

- [ ] 杀 Triton / 断 MinIO / GPU XID 三类演练通过
- [ ] 备份恢复演练：PG ≤ 2h、etcd ≤ 1h
- [ ] 回滚演练：模型 ≤ 10s、运行时 ≤ 120s
- [ ] 告警覆盖：错误率、P99、合法率、GPU、队列、预算

**工程**

- [ ] 一键拉起 dev 环境（`make up`）
- [ ] 一键复现训练（`make reproduce RUN_ID=...`）
- [ ] 一键发布（`make release MODEL_VERSION=...`）
- [ ] 所有 K8s 清单在 Git，Argo CD 同步
- [ ] 镜像签名、扫描、SBOM 齐全
- [ ] runbook 覆盖 10 个高频故障

**成本**

- [ ] 看板显示 $/千页、GPU 利用率、闲置时长
- [ ] 月度成本报告可出

### 17.3 关键数字速查

| 项 | 值 |
| :--- | :--- |
| 总显存 | 24 + 22 = 46GB（不是 68GB） |
| 2080 Ti NVLink | 100 GB/s 双向（双卡时） |
| 双机网络 | 1GbE ≈ 0.12 GB/s / 10GbE ≈ 1.2 GB/s |
| 训练吞吐 | 80–150 img/s（3090，384²，Swin-B）【估算】 |
| 单 epoch | ~25 min（150k）【估算】 |
| 首版训练 | 50–80 GPU-H |
| 单页 GPU 时间 | ~31ms |
| 单卡容量 | ~32 pages/s（100% GPU） |
| 15 万页/天所需 GPU | 0.27 张（60% 利用率） |
| 单 crop P99 | ≤ 80ms |
| 单图 API P95 | ≤ 350ms |
| 月度基础设施成本 | ≈ ¥1,400 |
| 真实单页成本（含人力） | ≈ ¥14.5/千页 |

### 17.4 与 JD 的逐条对应（最终检查）

| JD 要求 | 本文对应 |
| :--- | :--- |
| batch + stream（Flink/Spark/Ray） | §4.2 / §4.3 / §5.4 |
| large-scale data pipelines → training datasets | §4.1–§4.6 |
| orchestration（Flyte/Airflow） | §2.5 ADR-1、§4.2、§15、`reference/dags` |
| reproducibility / observability / automated testing | §5.7、§9、§14 |
| performance & resource utilization | §5.4、§7.9、§11 |
| partner with ML engineers | §6、§7.1、§8 |
| architectural improvements / cost-efficient | §2.5、§10、§13、§16 |
| online inference platform | §7（全章） |
| serving frameworks | §2.5 ADR-2、§7.3、§6.3 |
| inference optimization（batching/compile/quant/kernel/cache） | §6.4、§6.5、§7.6、§11.3 |
| K8s / autoscaling / reliability / observability | §3、§7.8、§9、§10 |
| Python | 全文代码 + `reference/` |
| PyTorch deployment lifecycle | §5、§6.2、§6.8 |
| safe rollout / canary / A/B / rollback | §8 |
| latency/throughput/reliability/cost tradeoffs | §1.3、§7.9、§11.4、§13 |
| technical direction without authority | §2.5 ADR、§15、§16、§17 |

---

## 18. 下一步（建议顺序）

1. **本周**：确认 §1.3 的容量假设（页数/峰值/标注预算），这是所有设计的输入；不确认就只能写"假设"，不能写"结论"。
2. **下周**：跑 `bench_train_step.py`，用实测替换 §5.4 的吞吐/显存表；同时跑 `perf_analyzer` 基线，替换 §7.9 的服务时间表。
3. **两周内**：把 `reference/` 的骨架跑通一条最短链路（单图 → Triton → SMILES），哪怕模型是随机权重。
4. **一个月内**：完成 W1–W6，拿到第一份"端到端可演示 + 有数字"的报告；此时再决定是否投入 Flink/A-B/病理。

> **最后一句**：这份方案的价值不在于技术栈有多全，而在于**每个选择都有对照、每个数字都有来源、每条失败路径都有兜底**。评审问的从来不是"你用了什么"，而是"为什么是它、坏了怎么办、代价是多少"。

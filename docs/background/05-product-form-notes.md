# 产品形态与技术栈：是"一个服务"，还是"前后端产品"？

> 配套：`docs/biopulse_backend_design_spec_v2.md`、`docs/03_train_to_serve_pipeline.md`、`docs/04_multi_tenant_and_scheduling.md`
> 结论：**API-first 的平台型产品**。后端是多服务组成的平台；前端是薄工作台；API 是主产品，Web 是采纳层。

---

## 0. 一句话结论

| 如果理解成 | 为什么不对 |
| :--- | :--- |
| **一个推理服务** | 只覆盖 Triton + API，缺训练、数据、发布、标注、反馈闭环；模型不会持续变好 |
| **传统前后端 CRUD 产品** | 核心价值是模型质量与数据/发布管道，不是表单和列表；把 UI 当主战场会本末倒置 |
| **一堆微服务** | 2 台机器撑不起；5–7 个可部署单元足够，不要为了"架构感"拆细 |

**正确形态**：

```
                 ┌─────────────────────────────────────────────┐
                 │  Web 工作台（薄）                            │
                 │  化学家工作区 / 标注复核 / 发布与配额控制台   │
                 └──────────────────┬──────────────────────────┘
                                    │ HTTPS / OIDC / OpenAPI
                 ┌──────────────────▼──────────────────────────┐
                 │  产品 API（主产品）                          │
                 │  同步识别 / 异步任务 / 反馈 / 模型管理        │
                 └──────────────────┬──────────────────────────┘
                                    │
     ┌──────────────────────────────┼──────────────────────────────┐
     ▼                              ▼                              ▼
 模型服务                      控制面服务                      数据平台
 Triton                    release-controller              Spark/Flink/Ray
 detector/encoder/decoder  Airflow/Argo                    MinIO/Iceberg
                           MLflow/配额                      Redpanda/PG/Redis
```

**三个交付面**：

| 面 | 用户 | 形态 | 是否核心 |
| :--- | :--- | :--- | :---: |
| API / SDK | 业务系统（ELN/LIMS/专利平台）、ML 工程师 | REST + gRPC + CLI | ✅ 核心 |
| Web 工作台 | 化学家、标注员、平台管理员 | SPA | ✅ 必需（人机闭环） |
| 运维界面 | SRE/平台 | Grafana/Argo/MLflow 嵌入 + 薄页面 | ⚠️ 尽量复用 |

---

## 1. 为什么不能只做"一个服务"

| 关注点 | 推理 API | 训练/数据 | 发布控制 | UI |
| :--- | :--- | :--- | :--- | :--- |
| 扩缩容 | 跟随 QPS | 跟随 GPU/时段 | 几乎无负载 | 静态/CDN |
| 生命周期 | 7×24 | 小时级 Job | 事件驱动 | 随版本 |
| 故障影响 | 全站 | 离线 | 发布暂停 | 可降级 |
| 技术栈 | Python/Triton | PyTorch/Spark/Flink | Go/Python | TS/React |

把它们塞进一个进程/一个 Deployment，会导致：

- 训练 OOM 拖垮在线 API；
- 发布要重启整个服务；
- UI 发版影响推理；
- 无法分别做配额、优先级、灰度。

但也不要拆成 20 个微服务。**5–7 个可部署单元**是当前规模的甜点：

1. `gateway`（Envoy，可选）
2. `ocsr-api`（FastAPI，同步/异步门面）
3. `job-worker`（PDF 拆分/聚合）
4. `release-controller`（发布状态机）
5. `triton`（模型执行）
6. 数据/编排组件（Airflow、Spark、Flink、MinIO、PG、Redis、Redpanda）
7. `web`（静态站点）

---

## 2. 为什么不能只做后端 API

OCSR 的模型质量依赖**人在环**：

- 低置信度结果需要化学家复核；
- 复核产生的修正是最有价值的训练数据；
- 没有复核界面，就没有 `feedback` 事件，主动学习闭环断掉；
- 客户验收时，看的是"化学家能不能用"，不是 `/v1/ocr/structure` 返回什么。

所以 Web 不是"可选的展示层"，而是**数据飞轮的一部分**。但它必须是"薄"的：

- 不做完整 ELN/结构编辑器；
- 不做通用 BI；
- 不自研标注平台的全部能力（bbox 用 Label Studio，分子编辑用 Ketcher）。

---

## 3. 产品边界：建什么、接什么、不做什么

| 类别 | 内容 |
| :--- | :--- |
| **自建** | OCSR 推理 API、异步任务、结果缓存/降级、发布控制器、化学家工作台、复核队列、发布/配额控制台、反馈事件 |
| **集成** | OIDC（Authentik/Keycloak）、Label Studio（bbox）、Ketcher/RDKit.js（分子编辑/渲染）、MLflow、Airflow、Grafana、Argo CD |
| **不做** | 完整 ELN、化学反应编辑器、合成路线规划、通用 BI、移动端、自研推理框架 |

> 判断标准：**与"分子结构识别质量/交付速度"直接相关的自建；通用能力一律集成。**

---

## 4. 前端：三块工作台，不是一个大后台

### 4.1 页面地图

| 优先级 | 页面 | 功能 | 关键交互 |
| :---: | :--- | :--- | :--- |
| P0 | `/workspace` | 上传单图/PDF、最近任务 | 拖拽上传、进度、失败重试 |
| P0 | `/jobs/{id}` | 页面列表、分子列表、结果详情 | 缩放/平移、bbox 高亮、分页 |
| P0 | `/review/{crop_id}` | 单分子复核 | 原图 vs 模型、SMILES 编辑、接受/修正/拒绝 |
| P0 | `/queue` | 低置信度/非法结构队列 | 筛选、批量领取、键盘快捷键 |
| P1 | `/admin/releases` | 模型版本、灰度权重、回滚 | 一键 promote/rollback、变更审计 |
| P1 | `/admin/datasets` | 数据集版本、门禁报告 | 版本对比、下载 manifest |
| P1 | `/admin/usage` | 配额、GPU-H、成本 | 按团队/项目筛选、导出 CSV |
| P2 | `/admin/models` | Triton 已加载版本、健康 | 查看 ready/显存、卸载 |
| P2 | `/settings` | 租户、API Key、Webhook | 创建/吊销、回调测试 |

### 4.2 化学家工作区的关键设计

- **左图右构**：左侧页面图（canvas，bbox 可点选），右侧分子卡片列表；
- **结构渲染**：RDKit.js（WASM）画分子，Ketcher 做编辑；
- **置信度可视化**：颜色分级 + `valid=false` 红标；
- **差异视图**：模型 SMILES vs 人工修正，InChIKey 变化；
- **键盘流**：`J/K` 切换、`A` 接受、`E` 编辑、`R` 拒绝、`Enter` 保存；
- **批量导出**：CSV / SDF / JSONL；
- **审计**：谁在什么时候改了什么，可回溯。

### 4.3 不要自研的部分

| 能力 | 用什么 | 原因 |
| :--- | :--- | :--- |
| bbox 标注 | Label Studio | 成熟、支持多人、导出方便 |
| 分子编辑 | Ketcher | 化学结构编辑器自研成本极高 |
| 指标看板 | Grafana | 已有 Prometheus，别重复造 |
| 实验对比 | MLflow UI | 嵌入/外链即可 |
| 工作流可视化 | Argo UI / Airflow UI | 嵌入/外链 |
| 发布流水线可视化 | 自建薄页面 + Controller API | 需要业务语义（canary/rollback） |

---

## 5. 后端服务清单与职责

| 服务 | 技术 | 职责 | 不负责 |
| :--- | :--- | :--- | :--- |
| `gateway` | Envoy | TLS、限流、路由、超时、权重 | 业务逻辑 |
| `ocsr-api` | FastAPI + Pydantic v2 | 鉴权、配额、幂等、缓存、编排 Triton、反馈入口 | 训练、发布 |
| `job-worker` | Python + Redis/Redpanda | PDF 拆分、分页调用、聚合、webhook | 模型推理 |
| `release-controller` | FastAPI + PG | 发布状态机、Triton load、路由切换、回滚 | 训练、门禁计算 |
| `triton` | Triton | detector/encoder/decoder | 业务编排 |
| `airflow` | Airflow | 训练/数据阶段编排 | 在线请求 |
| `argo` | Argo Workflows | per-document fan-out（可选） | 在线请求 |
| `mlflow` | MLflow | 实验/模型注册 | 服务 |
| `annotation` | Label Studio + 自建反馈 API | 标注队列、复核 | 模型 |
| 数据 | MinIO/PG/Redis/Redpanda/Iceberg | 存储/元数据/缓存/事件 | — |

**边界原则**：

- 在线请求**不经过** Airflow/Flink/Spark；
- 前端**不直连** Triton/MLflow；对象存储只通过**预签名 URL** 直传，不持有长期凭证；
- 发布 Controller 是唯一能调 Triton admin API 的服务；
- 所有写操作有审计。

---

## 6. 技术栈选型

### 6.1 前端

| 层 | 推荐 | 理由 | 备选 |
| :--- | :--- | :--- | :--- |
| 框架 | **Vite + React 18 + TypeScript** | 内部工具不需要 SSR；构建快、部署简单（静态文件） | Next.js（若要公开 SEO/SSR） |
| UI 组件 | **Ant Design 5** | 表格/表单/上传/权限组件齐全，企业后台效率高 | shadcn/ui + Tailwind（更现代，但组件要自己拼） |
| 服务端状态 | **TanStack Query** | 缓存、重试、轮询、失效，天然适配 job 进度 | SWR |
| 本地状态 | Zustand | 轻量，够用 | Redux Toolkit |
| 表单/校验 | React Hook Form + Zod | 与 OpenAPI 类型对齐 | Formik |
| 分子渲染 | **RDKit.js（WASM）** | 与后端 RDKit 同源，校验一致 | Indigo |
| 分子编辑 | **Ketcher** | 成熟、支持 SMILES/MOL | 自研（不建议） |
| API 客户端 | **openapi-typescript + openapi-fetch** | 从 OpenAPI 生成类型，契约驱动 | Orval |
| 图表 | Ant Design Charts / ECharts | 够用 | Recharts |
| 测试 | Vitest + Playwright | 单测 + E2E | — |
| 认证 | OIDC Authorization Code + PKCE | 标准、可接企业 SSO | — |

> **为什么不是 Next.js**：这是登录后的内部工作台，没有 SEO/首屏 SSR 需求；Next.js 的 server runtime 会增加部署与调试成本。除非你要做公开的 SaaS 门户，否则 Vite SPA 更划算。

### 6.2 后端

| 层 | 推荐 | 理由 |
| :--- | :--- | :--- |
| API | **FastAPI + Pydantic v2** | 异步、OpenAPI 原生、Python 生态 |
| 任务 | Redis 队列 / Redpanda | 轻量；与事件流统一 |
| 模型服务 | **Triton** | 多框架、batching、版本、指标 |
| 编排 | Airflow（阶段）+ Argo（fan-out） | 见主方案 ADR-1 |
| 训练 | PyTorch + MLflow + Optuna | 标准组合 |
| 数据 | Spark + Flink + Ray Data | 批流统一 |
| 表格式 | Iceberg on MinIO | 快照/版本 |
| 元数据 | PostgreSQL | 任务/发布/租户/审计 |
| 缓存 | Redis | 结果缓存、路由、限流 |
| 事件 | Redpanda | Kafka 兼容、运维轻 |
| 认证 | **Authentik**（轻量）/ Keycloak（企业） | OIDC + RBAC |
| 可观测 | Prometheus + Grafana + Loki + Tempo | 标准 |
| 部署 | K8s + Helm/Kustomize + Argo CD | GitOps |
| 供应链 | Harbor + Trivy + cosign + SBOM | 签名/扫描 |

### 6.3 为什么后端是 Python 而不是 Go/Java

- 模型、数据、RDKit、MLflow 都是 Python 生态；
- 在线 API 是 I/O 密集（gRPC 调用 Triton），FastAPI + async 足够；
- 发布 Controller 可以用 Python（状态机不重），也可以 Go（更稳），但没必要双语言；
- 真正需要 C++ 的地方是 Triton 后端/TRT 插件，不是业务服务。

---

## 7. 部署形态

```
                    ┌──────────────────────────────┐
   Browser ────────►│ nginx (静态 web + /api 反代)  │
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ Envoy (TLS/限流/路由)         │
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ ocsr-api (2–6 pod)            │
                    └───────┬──────────────┬───────┘
                            ▼              ▼
                     Redis/PG          Triton (2080Ti)
                                            │
                     MinIO ◄──── job-worker ─┘
```

- **同源部署**：`web` 静态资源与 `/api` 同域，避免 CORS 与 cookie 问题；
- **前端不需要独立后端**：FastAPI 就是 BFF；
- **多租户**：OIDC claim `tenant` + 后端 RBAC；前端只做展示；
- **Demo 模式**：`MOCK_INFERENCE=1` 时 API 返回固定 fixture，前端可在模型未就绪时开发/演示；
- **离线/内网**：所有依赖本地化（Harbor、MinIO、Authentik），不依赖公网。

---

## 8. 仓库结构（Monorepo）

```
biopulse/
├── services/
│   ├── ocsr-api/                 # FastAPI：同步/异步/反馈
│   ├── job-worker/               # PDF 拆分/聚合
│   └── release-controller/       # 发布状态机（reference/release）
├── web/                          # Vite + React + TS + AntD
│   ├── src/pages/
│   │   ├── workspace/
│   │   ├── jobs/
│   │   ├── review/
│   │   ├── queue/
│   │   └── admin/{releases,datasets,usage,models}
│   ├── src/components/molecule/  # RDKit.js + Ketcher
│   └── src/api/                  # openapi-typescript 生成
├── ml/
│   ├── train/                    # 训练入口
│   ├── export/                   # ONNX
│   └── gates/                    # 三层门禁
├── pipelines/
│   ├── airflow/dags/
│   ├── spark/jobs/
│   └── flink/jobs/
├── packages/
│   ├── biopulse-chem-ops/        # 训练/在线共用预处理
│   └── api-client/               # 生成的 TS 客户端
├── deploy/
│   ├── helm/
│   └── k8s/
└── docs/
```

**契约驱动**：

```bash
# 后端改 OpenAPI 后，前端重新生成类型
npx openapi-typescript services/ocsr-api/openapi.yaml -o packages/api-client/schema.d.ts
npm run typecheck   # 契约不一致直接编译失败
```

---

## 9. 交付路径：先 API，后 Web，最后控制台

### P0（1–2 周）：服务可用，无自研 UI

- FastAPI + Triton + 同步/异步 API；
- Swagger/Redoc 当"临时 UI"；
- CLI/SDK 给 ML 工程师；
- 验收：`curl` 能完成"上传 → 识别 → 反馈"。

> 如果只能做一件事，先做这个。**没有 API，前端只是空壳。**

### P1（3–5 周）：化学家工作台

- 登录（OIDC）、上传、任务进度、结果页、复核页；
- RDKit.js 渲染 + Ketcher 编辑；
- 反馈写回；
- 验收：化学家能独立完成 20 个分子的"识别→复核→导出"。

### P2（2–3 周）：标注队列 + 发布控制台

- 低置信度队列、批量领取、双盲复核；
- 发布列表、灰度权重、回滚按钮（调 Controller API）；
- Grafana/MLflow 嵌入；
- 验收：一次 canary → 回滚全程在 UI 完成。

### P3：多租户/配额/成本

- 租户切换、配额看板、GPU-H 报表；
- API Key/Webhook 管理。

---

## 10. 非目标（写进产品文档，防止 scope creep）

| 不做 | 原因 |
| :--- | :--- |
| 完整 ELN / 实验记录 | 不是本产品价值 |
| 全功能化学绘图软件 | Ketcher 已够 |
| 通用 BI 平台 | Grafana + 少量页面 |
| 移动端 App | 化学家主要在桌面 |
| 自研标注平台 | Label Studio + 定制反馈 API |
| 公开 SaaS 计费系统 | 先内部/API 客户，后补 |

---

## 11. 面试/评审怎么讲（30 秒版）

> "这是一个 **API-first 的 OCSR 平台产品**：后端是 FastAPI 编排 + Triton 推理 + Airflow/Spark/Flink 数据与训练 + 独立发布控制器；前端不是大后台，而是三块薄工作台——化学家工作区、复核队列、发布/配额控制台。核心难点不在 CRUD，而在**训练到推理的发布管道、人机反馈闭环、以及 2 卡上的资源隔离与抢占**。UI 只做必须人做的部分，其余全部复用 MLflow/Grafana/Label Studio/Ketcher。"

**为什么这个回答有说服力**：

- 说明你知道"什么是产品核心"（模型/数据/发布），不是堆前端页面；
- 说明你知道"什么不该自研"（编辑器/看板/标注）；
- 说明你考虑了真实约束（2 卡、GPU 抢占、离线部署）。

---

## 12. 检查清单

- [ ] OpenAPI 是唯一契约，前端类型由它生成
- [ ] 前端不直连 Triton/MLflow；对象存储只走预签名 URL
- [ ] 发布 Controller 是唯一能 load/unload 模型的角色
- [ ] 反馈从 UI 到 Redpanda 到训练集全链路可追
- [ ] 上传走预签名 URL，不经过 API 进程
- [ ] 任务进度用 SSE/轮询，不用长连接堆机器
- [ ] 分子渲染/校验前后端同源（RDKit 版本一致）
- [ ] 权限在后端强制，前端只隐藏按钮
- [ ] 关键操作有审计（发布/回滚/导出/删除）
- [ ] 有 `MOCK_INFERENCE` 模式，前端不被模型阻塞
- [ ] 有 E2E：登录→上传→识别→复核→反馈

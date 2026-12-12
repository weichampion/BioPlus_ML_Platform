# BioPulse Platform

> **开发规格：[`SPEC.md`](SPEC.md)**
> 这是唯一的实现依据。`docs/background/` 是设计过程的历史分析，`reference/` 是早期代码骨架，二者都**不得作为规格**。
> 实现说明见 [`docs/architecture/`](docs/architecture/overview.md)；**真机开发与二次开发规范见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)**。

## 目录

```
biopulse_platform/
├── SPEC.md                         # ★ 唯一开发规格
├── README.md                       # 本文件：导航与运行说明
├── Makefile                        # make test / dev-api / up / openapi …
├── docker-compose.yml              # 本地全栈（MOCK 推理，无需 GPU；--profile gpu 加 Triton）
├── tasks/                          # TaskSpec（ocsr、pathology-classification）
├── packages/
│   ├── biopulse-core/              # 配置、表结构、Redis、事件总线、对象存储、路由、GPU Lease、审计
│   ├── biopulse-tasks/             # TaskSpec + 插件协议 + 内置插件 + 数据门禁/切分
│   └── biopulse-chem-ops/          # 训练/在线共用预处理 + RDKit（隔离进程池）
├── services/
│   ├── ocsr-api/                   # 公共 API（同步/异步/复核/反馈/发布代理），openapi.yaml 由代码导出
│   ├── release-controller/         # 发布状态机 + Triton 热加载 + 路由 + 灰度/回滚
│   └── job-worker/                 # PDF 异步任务 + HardExampleMiner
├── ml/                             # 训练 CLI + recipe、门禁 G1–G5、bootstrap 发布判定、训练运行器
├── pipelines/
│   ├── src/biopulse_pipelines/     # 数据集构建阶段（Local/Spark 引擎共用）+ Airflow 任务库
│   ├── spark/jobs/                 # spark-submit 入口
│   └── airflow/dags/               # build_dataset（Spark）、train_to_serve（训练→发布）
├── web/                            # Vite + React + AntD 工作台
├── deploy/                         # Dockerfile、Triton 模型仓库种子、K8s 清单
├── scripts/                        # export_openapi.py
├── tests/                          # 端到端 + 部署清单约束
├── bootstrap/                      # ★ 真机落地：preflight / 启动顺序 / Triton hello / smoke
├── docs/
│   ├── architecture/               # 实现总览、追溯矩阵、参考的开源项目
│   └── background/                 # 历史分析（非实现依据）
└── reference/                      # 早期骨架（非生产实现，见其 README）
```

## 文档规则

1. **只从 `SPEC.md` 实现**；不要根据 `docs/background/` 或 `reference/` 里的注释改变契约。
2. 需求变更：先改 `SPEC.md`，再改代码；PR 必须引用需求 ID（如 `FR-REL-09`）。实现期对契约的补充记录在 SPEC §17.7。
3. `reference/` 是骨架：允许与 SPEC 不一致，以 SPEC 为准。
4. `docs/background/` 中的旧编号文档（01–06）仅用于追溯"为什么这么定"，不是待办清单。

## 开发

```bash
make venv              # 创建 .venv 并安装所有包（editable）
make test              # 单元 + 服务 + 端到端（约 30s，无外部依赖：SQLite + fakeredis + MOCK 推理）
make dev-api           # http://localhost:8080/docs
make web-dev           # http://localhost:5173（开发登录：AUTH_MODE=dev）
make up                # docker compose 全栈：PG / Redis / Redpanda / MinIO / 三个服务 / web
make openapi           # 代码 → services/ocsr-api/openapi.yaml；前端 `make web-types` 生成类型
make demo-pipeline     # 本地一条龙：合成数据 → 数据集 → 训练 → 评估 → 导出（CPU，同一套 Spark 阶段代码）
make pipelines-up      # docker compose --profile pipelines：Airflow + Spark local[*]（真机验证 DAG）
```

本地演示一次"训练产物 → 发布 → 灰度 → 回滚"：

```bash
make demo-artifact     # .data/train-out/demo：可通过 G1–G4 的合成产物（--quality bad 会被门禁拦截）
# 以 ml-engineer 角色调用：
curl -X POST localhost:8080/v1/releases -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"training_run_id":"run-1","task":"ocsr","semantic_version":"1.0.0","mlflow_run_id":"m1",
       "dataset_version":"ocsr-v1.3","git_sha":"abc","source_uri":"'$PWD'/.data/train-out/demo"}'
```

完整流程、端口/适配器和**已知差距**见 [`docs/architecture/overview.md`](docs/architecture/overview.md)。

## 真实案例（CIFAR-10，60k 真实图片）

已完成一条**非合成数据**的纵向验证：CIFAR-10 60,000 张真实图片 → Spark `local[8]` 数据集构建 →
ResNet18 迁移学习 → G1–G5 门禁 → 发布状态机 → 真实 HTTP 推理与并发压测。

| 指标 | 结果 |
| :--- | :--- |
| 数据集 | 60,000 张；Spark 21.6s；train/val/test = 47,562 / 5,981 / 5,877 |
| 训练 | val top1 95.80%，test macro-F1 96.62% |
| 门禁 | G1–G5 全部通过；G3 模型级 P99 7.7ms / 198.6 rps |
| 在线 | 300 张 test 图准确率 97.0%，0 错误；8 并发 119.3 rps / P99 86.4ms，0 错误 |
| 容量边界 | 16 并发 P99 158ms → 单进程 CPU ONNX 已达上限 |

完整命令、指标与下一步（GPU/Triton、HPA、容量保护、4h soak）见
[`docs/REAL_CASE_CIFAR10.md`](docs/REAL_CASE_CIFAR10.md)；原始日志在
[`docs/real-case/cifar10-run.log`](docs/real-case/cifar10-run.log)。

```bash
# 数据转换
python scripts/import_cifar10.py --train /data/.../train.parquet --test /data/.../test.parquet \
  --out /data/biopulse/raw/cifar10
# 一条龙（发布 + 推理 + 压测）
python scripts/run_real_case.py --workdir /data/biopulse/real-case/cifar10 \
  --dataset-version cifar10-v1 --run-id cifar10-run-1 --semantic-version 1.0.3 \
  --accuracy-samples 300 --load-requests 300 --concurrency 8
```

## 管理端集群资源视图

`admin` / `sre` 登录后落地 `/admin`，`/admin/resources` 展示真实 K8s 集群状态：

- 节点：Ready、角色、CPU/内存 used/allocatable、Pod 数、GPU 物理卡 / HAMi vGPU 槽位
- 工作负载：命名空间 Pod 统计、异常 Pod（CrashLoopBackOff / ImagePullBackOff / Pending）、重启次数
- ResourceQuota、GPU Lease、批处理队列、在线并发与待审批数

实现：`KubernetesClusterSource`（`packages/biopulse-core/src/biopulse_core/resources.py`）+ `K8S_CLUSTER_SOURCE=1`；
集群内使用只读 ClusterRole `biopulse-resource-viewer`（`deploy/k8s/base/10-ocsr-api.yaml`），宿主机使用 kubeconfig。

## 真机启动

```bash
# 两台机器分别采集事实（只读）
bash bootstrap/preflight.sh

# 按 bootstrap/README.md 的顺序装 K8s/GPU/存储
# 然后用最小 ONNX 验证 Triton（不依赖真模型）
cd bootstrap/triton-hello && bash run.sh

# 平台组件
kubectl apply -k deploy/k8s/base

# 全链路 smoke（可选 --gpu-test）
bash bootstrap/smoke.sh --gpu-test
```

启动顺序、Gate、常见坑见 [`bootstrap/README.md`](bootstrap/README.md)。

## 快速检查

```bash
make check                                   # 测试 + OpenAPI 与代码一致
python3 -m py_compile $(find reference -name '*.py')

# 训练吞吐校准（需 3090）
python3 reference/tools/bench_train_step.py --batches 8,16,24,32 --ckpt both
# sm_75 引擎（需 2080Ti + trtexec）
bash reference/tools/build_trt.sh --arch sm_75 --precision fp16
# 门禁（独立 Job 形态；报告写入 {artifact}/gates/，绑定 manifest hash）
python -m biopulse_ml.gates run --artifact <artifact_dir> --task ocsr --layers G1_export,G2_runtime,G3_perf,G4_quality
```

## 已知边界

- 单卡 + 单控制面的拓扑上限是 **99.5%** 可用性；SPEC 已明确，不承诺 99.9%。
- TRT 构建需要目标 GPU；单卡上"零停机 + 每次重建 TRT"不成立。SPEC §9.6 的决策是：常规发布走 ONNX Runtime，TRT 走维护窗口或第二张卡。
- 所有性能数字都是【估算】，必须用 `bench_train_step.py` / `perf_analyzer` 实测替换。
- 已实现：API、发布控制器、job-worker、门禁、GPU Lease、Web 工作台；Triton/Kafka/MinIO/OIDC 适配器已写但**未在真实组件上验证**。
- 真机 P0（DEVELOPMENT §1.3）已补齐：门禁执行器 `file/subprocess/k8s`、控制器与 Triton 共享模型仓库、HAMi 整卡独占、
  Triton 自定义镜像（含 PyTorch）、Alembic 基线、Web 的 K8s 清单、Airflow 身份 overlay；仍需按 §10 Gate 在集群验证。
- 数据→训练→发布→推理一条龙已在本地用 LocalEngine + CPU recipe + onnxruntime 跑通（`tests/test_data_to_serve_e2e.py`）；
  Spark 引擎、Airflow DAG、Iceberg、Swin-B OCSR recipe 已写但**未在 Spark/Airflow/GPU 上运行过**。
- 未实现：Flink 流处理、无标注页面检测（Ray+Triton）、TRT 构建流水线、Ketcher、OTel/看板（见 overview §4）。

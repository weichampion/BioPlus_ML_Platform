# 真实案例：CIFAR-10（60k）→ Spark 数据集 → ResNet18 → 发布 → 在线推理/压测

> 目标：用**真实公开数据 + 真实模型**验证平台从大规模数据集成、训练、门禁、发布到在线推理的完整链路，
> 并给出可复现的时延/吞吐/错误率，而不是只跑合成数据或 mock。
>
> 日期：2026-12-05；主机：RTX 3090 24GB；CPU：本机 Spark `local[8]`；在线推理：ONNX Runtime CPU。

## 1. 结论（先看结果）

| 阶段 | 结果 |
| :--- | :--- |
| 数据集 | **60,000 张真实图片**（CIFAR-10），Spark 构建 **21.6s**；59,420 张通过门禁，去重 580；train/val/test = **47,562 / 5,981 / 5,877** |
| 训练 | ResNet18 迁移学习 4 epochs，**val top1 95.80% / macro-F1 95.81% / ECE 0.0119** |
| 测试集 | **macro-F1 96.62% / top1 96.66% / ECE 0.0052** |
| 门禁 | G1–G5 **全部通过**；G1 cosine≈1.0、max_abs=4.5e-6；G2 exact=1.0；G3 模型级 P99 **7.7ms**、**198.6 rps** |
| 发布 | `SUCCEEDED`，模型版本 `2026120504`（semantic `1.0.3`） |
| 在线推理 | 300 张 test 图片：**accuracy 97.0%**，0 错误；P50 13.0ms / P99 16.6ms |
| 并发压测（8） | 300 请求，**119.3 rps**，0 错误，P50 69.1ms / P95 82.6ms / **P99 86.4ms**（满足 100ms SLO；多次运行 119–126 rps / P99 86–90ms） |
| 并发压测（16） | 1,000 请求，132.7 rps，0 错误，但 **P99 158ms**（超出 SLO）→ 本机单进程 CPU 的容量边界 |

**结论：真实案例的“数据→训练→发布→推理”已经跑通，8 并发下满足 100ms P99；16 并发暴露了单进程 CPU 的容量边界，需要多副本/HPA 或 GPU/Triton 才能继续扩。**

## 2. 数据接入

数据源：HuggingFace `uoft-cs/cifar10`（CIFAR-10，60,000 张 32×32 真实图片，10 类）。

前置依赖：`pip install torch torchvision pyarrow`（`make venv` 已含其余依赖）。
转换脚本把 parquet 转成平台标准源清单：

```bash
python scripts/import_cifar10.py \
  --train /data/biopulse/raw/cifar10/train.parquet \
  --test  /data/biopulse/raw/cifar10/test.parquet \
  --out   /data/biopulse/raw/cifar10
# → /data/biopulse/raw/cifar10/sources.jsonl（每行一个文档 + 全图分类标签）
```

说明：
- 图像保持原始 32×32，不放大；在线预处理按 TaskSpec 的 `[3,224,224]` 做 `INTER_AREA` 缩放。
- 数据集门禁针对 32×32 调整：`--min-side-px 32 --min-laplacian-var 0`；分类门禁仍是 `min-per-class=200`。
- `groupKey=slide_id`、`leakageKeys=[patient_id]` 都为每图唯一，因此切分等价于按图片分层随机切分，零泄漏。

## 3. 新增的代码

| 文件 | 作用 |
| :--- | :--- |
| `scripts/import_cifar10.py` | 真实 parquet → 平台 `sources.jsonl` + PNG |
| `scripts/run_real_case.py` | 一条龙：构建数据集 → 训练/评估/导出 → 发布 → 启动真实 HTTP API → 准确率/缓存/压测 → 写报告 |
| `tasks/cifar10-classification.yaml` | 10 类 TaskSpec，FP32，`maxBatch=64`，SLO/P99/灰度阶梯 |
| `deploy/triton/model_repository/cifar10_resnet18/config.pbtxt` | 与 TaskSpec 匹配的 Triton 模型配置（priority/dynamic batching/version_policy） |
| `ml/src/biopulse_ml/recipes/resnet18.py` | torchvision ResNet18 训练/预测/ONNX 导出/parity/perf CSV |
| `configs/cifar10-resnet18.yaml` | 4 epochs / batch 64 / AdamW / 预训练 |
| `tests/test_real_case.py` | TaskSpec、Triton 配置、精度 dtype、recipe 注册与指标的单测 |

同时修正了一个真实性能问题：`OnnxLocalBackend` / `LocalOnnxModelServer` / 导出基准默认用 ORT 默认线程数，
在本机只有 ~40 rps；显式设置 `intra_op_num_threads=min(8, CPU)` 后并发吞吐提升到 ~130–200 rps（模型级）。

## 4. 复现命令

```bash
cd /app/BioPulse_ML_Platform
export PYTHONPATH=packages/biopulse-core/src:packages/biopulse-tasks/src:packages/biopulse-chem-ops/src:\
services/ocsr-api/src:services/job-worker/src:services/release-controller/src:ml/src:pipelines/src
export PG_DSN=sqlite:////data/biopulse/real-case/cifar10/db.sqlite
export OBJECT_STORE=local OBJECT_STORE_ROOT=/data/biopulse/real-case/cifar10/objects
export TASKSPEC_DIR=./tasks ARTIFACT_ROOT=/data/biopulse/real-case/cifar10/runs
export REDIS_URL=redis://127.0.0.1:6379/9 EVENT_BUS=redis          # 真实 Redis，路由跨进程可见
export AUTH_MODE=dev AUTH_DEV_SECRET=$(openssl rand -hex 32)
export INTERNAL_TOKEN=$(openssl rand -hex 32) MOCK_INFERENCE=0 EXPORT_UPLOAD=1

# 首次：构建 60k 数据集 + 训练 + 评估 + 导出 + 发布 + 推理/压测
python scripts/run_real_case.py \
  --workdir /data/biopulse/real-case/cifar10 \
  --dataset-version cifar10-v1 --run-id cifar10-run-1 \
  --release-run-id cifar10-run-1-r1 --semantic-version 1.0.3 \
  --build-sources /data/biopulse/raw/cifar10/sources.jsonl \
  --accuracy-samples 300 --load-requests 300 --concurrency 8

# 复用已有训练产物，只做发布/推理/压测
python scripts/run_real_case.py --skip-build --skip-train ...
```

报告写到 `{workdir}/real_case_report.json`，包含每个阶段的 JSON 输出。

## 5. 稳定性分析

### 5.1 已达到

- **端到端链路真实**：SparkEngine（不是 LocalEngine）、真实 ResNet18 ONNX、真实发布状态机、真实 HTTP API。
- **门禁真实**：G1/G2 是 torch↔ONNX 的数值 parity，G3 是 ONNX Runtime 实测延迟/吞吐，G4/G5 是真实 test split 指标。
- **发布真实**：控制器完成打包、HMAC 签名、GATE Job、模型仓库同步、load/warmup、路由切换；发布后 API 返回新版本号。
- **缓存真实**：同一张图第二次请求 `X-Cache: hit`。
- **8 并发**：0 错误，P99 89.9ms < 100ms SLO。

### 5.2 容量边界

| 并发 | 请求数 | RPS | 错误率 | P50 | P95 | P99 | 结论 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 8 | 300 | 119.3 | 0% | 69.1ms | 82.6ms | **86.4ms** | 满足 SLO（多次 119–126 rps） |
| 16 | 1,000 | 132.7 | 0% | 123.8ms | 146.7ms | **158.2ms** | 吞吐上不去，P99 超 SLO |

原因：当前在线推理是**单进程 CPU ONNX Runtime**（`intra_op=8`），并发 16 时请求在 Python/HTTP/预处理/ORT 之间排队；
RPS 已接近单进程上限。`Orchestrator` 的准入上限默认是 128，远高于这台机器的实际容量，不能把“准入上限”当容量承诺。

补充验证：设置 `MAX_INFLIGHT_INTERACTIVE=8` 后，16 并发下超出的请求快速返回 **429**（无 5xx），
但成功请求 P99 仍约 145ms → 本机 CPU 的真正安全并发更低。**准入阈值只能防止排队失控，不能替代 GPU/多副本扩容。**

### 5.3 下一步（达到生产级）

1. **GPU 推理**：安装 `onnxruntime-gpu` 或接 Triton；在目标卡上跑 `perf_analyzer`，替换 G3 的 CPU CSV。
2. **多副本 + HPA/KEDA**：`ocsr-api` 已 HPA；Triton 仍单副本，需按 GPU 利用率/队列深度扩副本，并加 PDB/反亲和。
3. **容量保护（已做环境变量）**：`MAX_INFLIGHT_INTERACTIVE` / `MAX_INFLIGHT_BATCH` 可按实测容量设置；超过上限快速 429，而不是排队到 P99 超 SLO。本机单进程 CPU 建议 `8/4`。
4. **真实 Triton 发布**：本轮用 `LocalOnnxModelServer`；下一步在 K8s 内用 `MODEL_SERVER=triton` + 共享模型仓库 PVC 复跑。
5. **长稳测试**：4h soak、peak×1.5、混合交互/批流量（SPEC FR-SERVE-12/13）。

## 6. 原始证据

- 运行日志：`docs/real-case/cifar10-run.log`（真实案例成功那次 + 16 并发容量测试）
- 机器可读报告：`docs/real-case/cifar10-report.json`（8 并发成功运行）
- 容量保护验证：`docs/real-case/capacity-guard.log`（`MAX_INFLIGHT_INTERACTIVE=8`，16 并发 → 429 而非 5xx）
- 数据集 manifest / 门禁报告：`/data/biopulse/real-case/cifar10/objects/gold-datasets/...`
- 发布与门禁：`/data/biopulse/real-case/cifar10/artifacts/image_classification/cifar10-classification/1.0.3/gates/`
- 训练产物：`/data/biopulse/real-case/cifar10/runs/cifar10-classification/cifar10-run-1/`

## 7. 在 Web 工作台查看（本机演示）

```bash
# 真实模型 API（ONNX Runtime，读取 Redis 中的 stable 路由）
python3 -m uvicorn ocsr_api.app:create_app --factory --port 18093 --host 0.0.0.0
# 前端（代理到 18093）
cd web && VITE_API_TARGET=http://127.0.0.1:18093 npm run dev -- --host 0.0.0.0 --port 5174
```

- 页面：`http://192.168.1.17:5174`
- 开发登录：用户任意、租户 `acme`，角色选 `viewer` + `ml-engineer` + `admin` + `sre`
- 在「工作台」把任务切到 `cifar10-classification`，上传 `web/public/samples/cifar10-samples.zip`
  解压后的任意一张图即可；结果会显示模型版本 `1.0.3`、置信度、Top-K 与耗时。
- 同一个 API 也可以直接 curl；首次请求约 200ms（冷启动），之后约 10–20ms（含缓存时 ~3ms）。

> 说明：本机同时保留了 mock API（`:18090` / `:5173`）用于 OCSR/分类的 UI 联调；真实案例用 `:18093` / `:5174`。

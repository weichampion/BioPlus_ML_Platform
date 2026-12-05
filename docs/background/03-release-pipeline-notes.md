# 训练完成 → 在线推理：无缝发布管道（Release Pipeline）设计与实现

> 配套：`docs/biopulse_backend_design_spec_v2.md` §6（模型发布）、§7（在线推理）、§8（渐进发布）
> 本文只回答一个问题：**训练任务在集群里跑完之后，如何不靠人工，把新模型安全地变成线上可用的 Triton 版本，并且随时能回滚。**
> 代码骨架：`reference/release/`、`reference/k8s/release-controller.yaml`

---

## 0. 先定义"无缝"（否则无法验收）

| # | 指标 | 目标 | 怎么证明 |
| :---: | :--- | :--- | :--- |
| 1 | 人工步骤 | **0 次 kubectl / 0 次改 YAML / 0 次拷文件** | 从训练成功到 canary 有流量，只有一次 API 调用或一条 DB 记录 |
| 2 | 停机时间 | **0 个 5xx**（发布期间） | 发布前后各 10 分钟错误率对比；无 Pod 重启（TRT 大版本走维护窗口，见 §7.10） |
| 3 | 训练结束 → canary | **≤ 45 分钟**；engine 命中缓存 ≤ 15 分钟 | `time_to_serve_seconds` |
| 4 | 回滚 | **≤ 10 秒**（只切流量，不重建） | 演练录像 + `route_generation` 变更时间 |
| 5 | 失败封闭 | 任一精度/性能门禁失败 → **流量不变** | 注入坏模型，验证 stable 不变 |
| 6 | 可追溯 | 任一线上请求可回答：哪个 release、哪个 run、哪个数据集、哪个 engine | `X-Model-Version` + `release_id` + manifest |

> **"无缝"不等于"瞬时"**。TRT engine 构建通常 10–40 分钟，这是物理上限；无缝的含义是**全自动、不中断、可回滚**，而不是几秒钟上线。

---

## 1. 端到端一张图

```
┌───────────────────── 训练面（Node-A / 3090） ─────────────────────┐
│ 训练 Job (K8s Job / Airflow KPO / Argo)                           │
│   ├─ 写 MLflow run（metrics / artifacts / tags）                   │
│   ├─ 上传 checkpoint + preprocess.yaml + vocab.json               │
│   └─ 事务写 PG: training_runs(status=SUCCEEDED) + outbox           │
└───────────────────────────────┬───────────────────────────────────┘
                                │ 轮询 outbox（或 Airflow 回调）
                                ▼
┌───────────────────── 控制面：Release Controller ───────────────────┐
│ 1 REQUESTED   校验 run / dataset / git_sha / 指标基线               │
│ 2 PACKAGING   构建不可变制品（MinIO）+ manifest + cosign           │
│ 3 GATING      ONNX 一致性、TRT 一致性、性能、质量（K8s Job 并行）    │
│ 4 REGISTERED  MLflow model version + tags                          │
│ 5 LOADING     同步到 Triton 节点 → 显存预算 → 三模型 saga load      │
│ 6 WARMING     200 条 golden 请求 → 输出比对 + P99                   │
│ 7 CANARY      route.canary_weight=5 → guardrail 循环                │
│ 8 PROMOTED    stable=canary, weight=0 → 旧版本保留 TTL 后 unload     │
└───────────────┬─────────────────────────────────────┬──────────────┘
                │ 写 route（Redis Lua，原子）           │ 调 Triton Repository API
                ▼                                     ▼
┌──────────────────────────┐            ┌──────────────────────────────┐
│ Redis: route:ocsr        │            │ Triton (2080 Ti, 常驻不重启) │
│ stable / canary / weight │            │ detector / encoder / decoder │
└──────────────┬───────────┘            └──────────────────────────────┘
               │ pub/sub 失效 + 5s 轮询兜底
               ▼
┌────────────────────────────────────────────────────────────────────┐
│ ocsr-api（orchestrator）                                            │
│  resolve(doc_id) → stable/canary → 三个模型的 (name, version)       │
│  → gRPC infer(model_name, model_version) → 组装响应                │
└────────────────────────────────────────────────────────────────────┘
```

**职责边界（很重要）**

| 组件 | 负责 | 不负责 |
| :--- | :--- | :--- |
| 训练 Job | 产出一个"可评估的 run" | 不直接碰线上、不直接 load 模型 |
| Release Controller | 状态机、编排、调 Triton/Redis/MLflow、补偿 | 不跑训练、不跑重活（构建/压测交给 K8s Job） |
| Artifact Builder Job | 导出 ONNX、构建双架构 engine、写 manifest、签名 | 不做流量决策 |
| Gate Jobs | 跑精度/性能，输出 JSON 报告 | 不修改任何线上状态 |
| Triton | 按 `(model_name, model_version)` 执行 | 不感知"release"概念 |
| Orchestrator | 按路由配置选择版本、fallback | 不做发布决策 |

---

## 2. 五个契约（先把接口定死，再写代码）

### 2.1 TrainingCompletion（训练 → 控制面）

```json
{
  "training_run_id": "tr-01HQ8Z...",
  "model": "ocsr",
  "mlflow_run_id": "3f9a2c1e...",
  "mlflow_experiment": "ocsr/encoder-decoder",
  "dataset_version": "ocsr-v1.3",
  "dataset_snapshot": 8421337,
  "git_sha": "a1b2c3d",
  "image_digest": "sha256:...",
  "metrics": {"val_inchikey": 0.9685, "val_valid": 0.9971, "val_exact": 0.9412},
  "artifact_uri": "s3://biopulse/mlflow/3f9a2c1e/artifacts/model",
  "auto_release": true,
  "requested_by": "airflow:ocsr_train_to_serve",
  "completed_at": "2026-12-05T10:00:00Z"
}
```

**硬校验**（不满足直接 `REJECTED`，不进入打包）：
- `mlflow_run.status == FINISHED`；
- 必填指标齐全，且不低于 champion 的 `min_delta`（默认 −0.3pp InChIKey）；
- `dataset_version` 存在且门禁通过；
- 镜像 digest 与 git_sha 可查；
- `artifact_uri` 可读。

### 2.2 ArtifactManifest（制品的唯一身份证）

```yaml
schema_version: 2
release_id: rel-01HQ9A...
model: ocsr
semantic_version: 1.7.3
triton_versions:            # Triton 只认数字版本，必须显式映射
  detector: 2026120501
  encoder:  2026120501
  decoder:  2026120501
training_run_id: tr-01HQ8Z...
mlflow_run_id: 3f9a2c1e...
dataset: {version: ocsr-v1.3, snapshot: 8421337, split: scaffold-v2}
git_sha: a1b2c3d
image_digest: sha256:...
env: {cuda: "12.2", driver: "535.161", tensorrt: "8.6.1", triton: "24.05", torch: "2.3.1"}
preprocess: {chem_ops_version: "1.4.2", sha256: "..."}
files:
  - {path: detector/model.onnx, sha256: "..."}
  - {path: detector/arch/sm_75/model_fp16.plan, sha256: "..."}
  - {path: detector/arch/sm_86/model_fp16.plan, sha256: "..."}
  - {path: encoder/model.onnx, sha256: "..."}
  - {path: encoder/arch/sm_75/model_fp16.plan, sha256: "..."}
  - {path: encoder/arch/sm_86/model_fp16.plan, sha256: "..."}
  - {path: decoder/model.pt, sha256: "..."}
  - {path: tokenizer/vocab.json, sha256: "..."}
  - {path: preprocess.yaml, sha256: "..."}
  - {path: postprocess.yaml, sha256: "..."}
resources:
  gpu_mem_mb:  {detector: 1400, encoder: 2100, decoder: 3200}
  load_seconds: {detector: 8, encoder: 12, decoder: 35}
signature: "cosign:..."
```

> **`triton_versions` 必须是单调递增的整数**（Triton 的版本目录只接受数字）。建议用 `YYYYMMDDHHMM` 或 CI build number；语义版本 `1.7.3` 只用于人读与 MLflow。

### 2.3 GateReport（门禁 → 控制面）

```json
{
  "release_id": "rel-01HQ9A...",
  "layer": "trt_vs_onnx",
  "artifact_manifest_sha256": "...",
  "passed": true,
  "metrics": {
    "cosine_min": 0.9993,
    "exact": 0.9962,
    "inchikey": 0.9941,
    "valid": 0.9983,
    "exact_ci_low": 0.9948
  },
  "thresholds": {"cosine": 0.999, "exact": 0.995, "inchikey": 0.990, "valid": 0.997},
  "finished_at": "2026-12-05T10:12:00Z"
}
```

规则：**报告必须绑定 manifest hash**，防止"拿上一次的通过报告"蒙混过关。

### 2.4 RouteConfig（控制面 → orchestrator）

```json
{
  "model": "ocsr",
  "generation": 42,
  "stable": {
    "release_id": "rel-01HQ9A...",
    "models": {
      "detector": {"name": "ocsr_detector", "version": 2026120501},
      "encoder":  {"name": "ocsr_encoder",  "version": 2026120501},
      "decoder":  {"name": "ocsr_decoder",  "version": 2026120501}
    }
  },
  "canary": {
    "release_id": "rel-01HQ9B...",
    "models": {
      "detector": {"name": "ocsr_detector", "version": 2026120601},
      "encoder":  {"name": "ocsr_encoder",  "version": 2026120601},
      "decoder":  {"name": "ocsr_decoder",  "version": 2026120601}
    }
  },
  "canary_weight": 5,
  "updated_at": "2026-12-05T10:20:00Z"
}
```

### 2.5 ModelRef（代码里的最小寻址单位）

```python
@dataclass(frozen=True)
class ModelRef:
    name: str       # 逻辑阶段：detector / encoder / decoder
    triton_name: str
    version: int
    role: str
```

> **为什么不是 `model_version="1.7.3"` 直接给 Triton**：Triton 的 repository 版本目录、`/v2/models/{name}/versions/{v}/...` 都只接受整数；语义版本必须映射。

---

## 3. 状态机：把"发布"做成可恢复的事务

### 3.1 状态与迁移

```
REQUESTED ──► PACKAGING ──► PACKAGED ──► GATING ──► GATED ──► LOADING ──► LOADED
                                                                              │
                                                                              ▼
SUCCEEDED ◄── PROMOTING ◄── CANARY ◄── WARMING ◄──────────────────────────────┘
    ▲                         │
    │                         ├──► ROLLING_BACK ──► ROLLED_BACK
    │                         └──► GATE_FAILED / FAILED（终态）
    └── 任意状态异常 ──► FAILED（终态，保留制品与日志）
```

| 状态 | 进入动作（幂等） | 成功 → | 失败 → | 超时 |
| :--- | :--- | :--- | :--- | :--- |
| `REQUESTED` | 校验 run/metrics/dataset | `PACKAGING` | `REJECTED` | 2min |
| `PACKAGING` | 提交 Builder Job，等待 manifest | `PACKAGED` | `FAILED` | 30min |
| `PACKAGED` | 提交 4 个 Gate Job（并行） | `GATING` | `FAILED` | 2min |
| `GATING` | 汇总 GateReport | `GATED` | `GATE_FAILED` | 30min |
| `GATED` | 注册 MLflow + 写 route 草稿 | `LOADING` | `FAILED` | 5min |
| `LOADING` | 同步制品 → 显存预算 → saga load → 等 ready | `LOADED` | `LOAD_FAILED` | 5min |
| `LOADED` | 200 条 warmup + 比对 | `WARMING` | `WARMUP_FAILED` | 5min |
| `WARMING` | 写 route canary（weight=5） | `CANARY` | `FAILED` | 2min |
| `CANARY` | guardrail 循环（30s） | `PROMOTING` | `ROLLING_BACK` | 按阶梯 |
| `PROMOTING` | stable=canary, weight=0 | `SUCCEEDED` | `ROLLING_BACK` | 2min |
| `SUCCEEDED` | 旧版本 TTL 后 unload | — | — | — |
| `ROLLING_BACK` | stable 不变/回指 previous，weight=0 | `ROLLED_BACK` | `FAILED` | 1min |

### 3.2 幂等与并发（三条铁律）

1. **每个 step 先查 `release_steps`**：`status=SUCCEEDED` 直接跳过；`RUNNING` 且未超时则等待；超时才重试。
2. **DB 行锁 + 租约**：
   ```sql
   UPDATE releases
   SET locked_by = $1, locked_until = now() + interval '60 seconds', attempt = attempt + 1
   WHERE release_id = (
     SELECT release_id FROM releases
     WHERE state NOT IN ('SUCCEEDED','ROLLED_BACK','FAILED','REJECTED','GATE_FAILED')
       AND (locked_until IS NULL OR locked_until < now())
     ORDER BY created_at
     FOR UPDATE SKIP LOCKED
     LIMIT 1
   )
   RETURNING *;
   ```
3. **补偿而非回滚事务**：Triton 没有跨模型事务，load 失败就把已 load 的 unload；route 没翻之前，线上永远不受影响。

### 3.3 为什么不用 Airflow 直接跑完全程

| 方案 | 优点 | 问题 |
| :--- | :--- | :--- |
| Airflow DAG 直跑 load/切流 | 少一个服务 | 无法处理"临时训练任务"；worker 重启会丢执行上下文；无法做 30s 级 guardrail 循环；重试会重复 load |
| **独立 Release Controller** | 状态持久化、幂等、可恢复、可被任意来源触发 | 多一个服务（但很薄） |

**建议**：Airflow 负责"训练 + 门禁"的阶段编排；**Controller 负责"发布"这一段有状态、需要补偿的流程**。两者通过 `POST /v1/releases` 或 outbox 表衔接。

---

## 4. 触发：训练完成后怎么被感知

### 4.1 三种触发方式

| 方式 | 实现 | 优点 | 缺点 | 建议 |
| :--- | :--- | :--- | :--- | :--- |
| A. Airflow 回调 | 训练 DAG 最后 `POST /v1/releases` | 最简单，1 天可通 | 只覆盖 Airflow 发起的训练；重试需幂等键 | **MVP 首选** |
| B. **Outbox 表** | 训练结束与 metrics 同事务写 `training_runs` + `release_outbox`；Controller 轮询 | 不丢事件、可重放、覆盖任意训练入口 | 多一张表 + 轮询延迟（≤5s） | **生产推荐** |
| C. 事件总线 | K8s Job watcher / Argo Events / MLflow webhook → Redpanda | 实时、解耦 | 组件多、webhook 版本差异、排障复杂 | 规模大了再上 |

### 4.2 Outbox 实现（推荐）

```sql
-- 训练脚本在同一个事务里写
INSERT INTO training_runs (training_run_id, model, mlflow_run_id, status, metrics, artifact_uri, finished_at)
VALUES ($1,$2,$3,'SUCCEEDED',$4::jsonb,$5,now());

INSERT INTO release_outbox (training_run_id, event_type, payload, created_at)
VALUES ($1,'TRAINING_SUCCEEDED',$2::jsonb,now());
```

Controller 轮询：

```sql
WITH claimed AS (
  SELECT id FROM release_outbox
  WHERE published_at IS NULL
  ORDER BY id
  FOR UPDATE SKIP LOCKED
  LIMIT 10
)
UPDATE release_outbox o SET published_at = now()
FROM claimed c WHERE o.id = c.id
RETURNING o.*;
```

拿到事件后调用 `create_release()`；用 `training_run_id` 做幂等键，重复事件不会产生第二个 release。

**训练脚本侧的兜底**：

```python
# train.py finally
try:
    release_client.complete_training_run(run)      # 幂等
except Exception:
    log.exception("release callback failed; outbox row is the source of truth")
```

> 关键：**不要把"发布"写进训练进程的关键路径**。训练进程挂了不能影响已经写好的 outbox；控制面自己会重试。

---

## 5. 制品构建：从 MLflow run 到可部署目录

### 5.1 为什么不能在训练 Pod 里直接部署

- 训练 Pod 是临时的，权重在本地盘，Pod 删除即丢；
- 没有统一 hash/签名，无法复现；
- 训练镜像里有数据集路径、调试代码，不适合做 serving 镜像；
- 训练 Pod 可能被抢占，发布到一半就断了。

**正确做法**：训练只负责"产出一个 run"；**Builder Job 负责把 run 变成不可变制品**。

### 5.2 Builder Job 的输入输出

```
输入: mlflow_run_id, dataset_version, git_sha, semantic_version, target_arches=[sm_75, sm_86]
输出: s3://biopulse/models/releases/{release_id}/
        manifest.yaml
        manifest.sig
        detector/{model.onnx, arch/sm_75/model_fp16.plan, arch/sm_86/model_fp16.plan}
        encoder/{...}
        decoder/{model.pt, decode_config.yaml}
        tokenizer/vocab.json
        preprocess.yaml
        postprocess.yaml
```

### 5.3 步骤与耗时

| 步骤 | 做什么 | 耗时【估算】 | 失败处理 |
| :--- | :--- | :--- | :--- |
| B1 校验 run | status、指标、artifact 可读 | < 10s | `REJECTED` |
| B2 拷贝基础制品 | 权重/tokenizer/preprocess | 10–30s | 重试 2 次 |
| B3 导出 ONNX | encoder/detector；缺失则现场导出 | 1–3min | 失败即终止 |
| B4 提交双架构 TRT Job | sm_75（2080Ti 节点）、sm_86（3090 节点）并行 | 10–40min | 任一失败即终止 |
| B5 收集 + 校验 | engine 可加载、hash 对齐 | 1min | 终止 |
| B6 写 manifest + 签名 | cosign keyless | < 10s | 终止 |
| B7 上传 MinIO | 多文件、对象锁 | 10–60s | 重试 |

**优化**：
- engine 缓存键 `(onnx_sha256, trt_ver, arch, profile, precision)`，命中直接复制；
- ONNX 导出在训练收尾时做一次，Builder 只校验；
- 双架构并行构建，不要串行；
- 训练结束时间可预测时，提前预热 Builder 镜像。

### 5.4 制品不可变

- 上传后桶开启对象锁（WORM）；
- manifest 里记录每个文件 sha256；
- **任何"手工改配置"都会导致 hash 不匹配，被 Controller 拒绝**；
- 同一 release_id 永远指向同一份字节，回滚才有意义。

---

## 6. 门禁：发布前必须过的四道闸

| 闸门 | 在哪跑 | 依赖 | 通过条件 | 失败后果 |
| :--- | :--- | :--- | :--- | :--- |
| G1 ONNX vs PyTorch | CPU | 制品 | 余弦 ≥ 0.9995，max_abs ≤ 1e-4，5k 输出 100% 一致 | `GATE_FAILED` |
| G2 TRT vs ONNX | 2080Ti | G1 + engine | exact ≥ 99.5%，InChIKey ≥ 99.0%，valid ≥ 99.7% | `GATE_FAILED` |
| G3 性能 | 2080Ti | G2 | 单 crop P99 ≤ 80ms，吞吐 ≥ 150/s，显存 ≤ 18GB | `GATE_FAILED` |
| G4 质量/切片 | CPU/GPU | 制品 | 各切片下降 ≤ 1pp；人工 golden 抽检通过 | `GATE_FAILED` |

**并行策略**：G1 与 G2 的 ONNX 部分可并行；G2 完成后再跑 G3（避免压测干扰精度）。总耗时 10–20 分钟。

**报告契约**：每个 Gate 输出 `GateReport`（§2.3），写到 `s3://.../gates/{release_id}/{layer}.json`，同时写 PG。Controller 只认**绑定当前 manifest hash** 的报告。

**注意**：门禁 Job 不要跑在线上 Triton Pod 里（会抢 GPU、影响 SLO）。用独立的短时 Pod，在维护窗口或低峰执行；如果必须与线上同卡，降低 batch 并接受延迟抖动（不推荐）。

---

## 7. Triton 无缝加载：这条管道最容易翻车的地方

### 7.1 两个硬约束（先记住，能省一周）

**约束 1：Triton 的版本目录必须是数字。**

```
model_repository/ocsr_encoder/
├── config.pbtxt
├── 2026120501/model.plan     ✅
└── 1.7.3/model.plan          ❌ 无法加载
```

所以 manifest 里必须有 `triton_versions` 映射；MLflow 的语义版本只用于人读。

**约束 2：`config.pbtxt` 是"模型级"的，不是"版本级"的。**

同一个 model name 下所有版本共享一份 config。因此：

| 变更类型 | 做法 |
| :--- | :--- |
| 只换权重、输入输出签名不变 | 同 model name，新数字版本，热加载 |
| 改 batch/instance/精度策略 | **不要在发布里改 config**；走 Triton 运行时蓝绿（会有短暂双实例） |
| 改输入输出签名/网络结构 | **新 model name**（如 `ocsr_encoder_v2`），发布时同时 load 新旧，route 切换 |

> 这是"无缝"的最大陷阱：很多人以为改 config 再 reload 就行，实际上会卸载整个模型、中断所有版本。

### 7.2 版本策略必须允许"多版本共存"

`config.pbtxt` 不要写死 `specific { versions: [1,2] }`，否则新版本号根本进不来。用：

```protobuf
version_policy: { latest { num_versions: 3 } }   # stable + canary + previous
```

配合 `--model-control-mode=explicit`，由 Controller 显式 `load` / `unload` 指定版本。

### 7.3 制品放哪：两种部署形态

| 形态 | 做法 | 优点 | 缺点 | 适用 |
| :--- | :--- | :--- | :--- | :--- |
| **A. 共享 PVC（推荐当前单机）** | Node-B 上 local-path PVC 挂给 Triton（RW）和 sync Job；sync Job 从 MinIO 拉到 `/models/registry` | 简单、加载快、无云 SDK 依赖 | 绑定节点、多副本需各自同步 | 单 Triton 副本 |
| B. S3 model repository | `--model-repository=s3://biopulse-models/registry` | 多副本天然一致 | MinIO 自定义 endpoint/凭证需验证；首次 load 有下载延迟 | 未来多副本 |
| C. NFS/Longhorn RWX | 共享文件系统 | 多 Pod 共享 | 双机场景运维复杂、性能一般 | 不推荐当前阶段 |

**当前选 A**：Triton 与 sync Job 都固定调度到 `ubuntu-2080ti`，挂同一个 local-path PVC。Triton 的 `/models` **不要**用 initContainer 拷贝到 emptyDir（那样每次重启才能更新，无法热加载）。

### 7.4 Sync 步骤（把制品放到 Triton 能看见的地方）

```bash
# 由 Controller 创建的 K8s Job，nodeSelector=ubuntu-2080ti
set -euo pipefail
DEST=/models/registry

# 1) 下载到临时目录（避免半成品被 Triton 看到）
mc mirror --overwrite "s3/biopulse/models/releases/${RELEASE_ID}" "/tmp/${RELEASE_ID}"

# 2) 校验 manifest 签名 + 每个文件 hash
cosign verify-blob --signature "/tmp/${RELEASE_ID}/manifest.sig" "/tmp/${RELEASE_ID}/manifest.yaml"
python /opt/biopulse/verify_manifest.py "/tmp/${RELEASE_ID}"

# 3) 原子落位：先写版本目录，再写 config（config 不变时不覆盖）
for m in detector encoder; do
  mkdir -p "${DEST}/ocsr_${m}/${TRITON_VERSION}"
  cp "/tmp/${RELEASE_ID}/${m}/arch/sm_75/model_fp16.plan" \
     "${DEST}/ocsr_${m}/${TRITON_VERSION}/model.plan"
  if [ ! -f "${DEST}/ocsr_${m}/config.pbtxt" ]; then
    cp "/tmp/${RELEASE_ID}/${m}/config.pbtxt" "${DEST}/ocsr_${m}/config.pbtxt"
  fi
done

mkdir -p "${DEST}/ocsr_decoder/${TRITON_VERSION}"
cp -r "/tmp/${RELEASE_ID}/decoder/." "${DEST}/ocsr_decoder/${TRITON_VERSION}/"

chown -R 1000:1000 "${DEST}"
```

> **原子性**：先写 version 目录，最后再让 Controller 调 `load`。Triton 不会扫描到未完成的目录（explicit 模式），所以中途失败不会污染线上。

### 7.5 显存预算：不允许"load 到一半 OOM"

加载前计算：

```
required = sum(manifest.resources.gpu_mem_mb) + 2GB(余量)
available = GPU_total - DCGM_FB_USED - 1GB(CUDA context 波动)
if required > available:
    尝试 unload 最旧的、非 stable 的版本（LRU）
    if 仍不够: FAILED("insufficient_gpu_memory")，不动线上
```

**不要**靠"先 load 试试，OOM 再说"——OOM 可能把正在服务的 stable 一起拖死。

### 7.6 三模型加载的 Saga（全成或全不成）

Triton 没有跨模型事务，必须自己补偿：

```python
loaded: list[ModelRef] = []
try:
    for ref in [detector, encoder, decoder]:      # 顺序固定：轻 → 重
        triton.load(ref.triton_name, ref.version)
        loaded.append(ref)
    for ref in loaded:
        triton.wait_ready(ref, timeout=120)
except Exception as e:
    for ref in reversed(loaded):                  # 反序卸载
        triton.unload(ref.triton_name, ref.version, ignore_missing=True)
    raise LoadFailed(str(e))
```

**为什么顺序是 detector → encoder → decoder**：decoder 的 Python backend 初始化最慢、最容易失败；放最后，失败时前面的卸载成本最低。

### 7.7 就绪 ≠ 可用：必须 warmup

`/ready` 只代表模型加载完成，不代表：

- CUDA Graph 已 capture；
- Python backend 的 `torch.compile` 已完成；
- 首次推理的 `cudaMalloc` 已完成；
- 输出与离线一致。

Warmup 协议：

```
取 200 条 golden（覆盖不同来源/质量/大小）
batch 1 与 batch 8 各跑 3 轮
校验:
  - exact SMILES 与参考一致率 ≥ 99.5%
  - RDKit valid ≥ 99.7%
  - P99 ≤ 1.2 × 基线
任何一项失败 → unload 新版本 → WARMUP_FAILED
```

### 7.8 旧版本保留与卸载

| 时机 | 动作 |
| :--- | :--- |
| canary 期间 | stable + canary 同时驻留 |
| promote 后 | stable=新版本；旧版本保留 **24h** 供回滚 |
| 24h 后 | 若未回滚，unload 旧版本；保留最近 3 个版本目录（磁盘） |
| 回滚发生时 | 旧版本仍在，切流 ≤ 10s；无需重新 load |

> 如果 24h 内又把旧版本 unload 了，回滚就要重新 load（40–90s），不满足"10 秒回滚"。**TTL 是回滚 SLA 的物理保障**。

### 7.9 什么情况下必须重启 Triton

| 变更 | 能否热更 | 处理 |
| :--- | :---: | :--- |
| 新权重（同签名） | ✅ | 新版本 + load |
| 新 tokenizer/预处理（签名不变） | ✅（配置在 orchestrator） | 随 release 切换 |
| batch/instance/精度 config | ❌ | 运行时蓝绿（双 Triton 实例，短暂双份显存）或维护窗口 |
| 新网络结构/输入输出 | ✅（新 model name） | 同时 load 新旧，route 切换 |
| Triton/TRT 版本升级 | ❌ | 蓝绿整个 Triton 进程；engine 全部重建 + 重跑门禁 |

### 7.10 单卡上的 TRT 构建：无缝发布的最大物理障碍

**必须先承认的矛盾**：

- TensorRT engine 必须在**目标 GPU** 上构建（sm_75 只能在 2080 Ti 上编）；
- 2080 Ti 只有一张，且被 Triton **整卡占用**（`nvidia.com/gpu: 1`）；
- K8s device plugin 不会把同一张卡再分配给编译 Pod → 编译 Job 会 **Pending**；
- 因此"零停机 + 每次发布都重建 TRT"在单卡上**不成立**。

这不是流程问题，是物理约束。四种解法：

| 方案 | 做法 | 停机 | 延迟 | 成本 | 建议 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **A. 常规发布用 ONNX Runtime** | Triton `onnxruntime` backend + CUDA EP；跳过 TRT | **0** | 比 TRT 慢 1.2–1.6× | 0 | **默认**（先压测确认在 SLO 内） |
| B. TRT 走维护窗口 | drain Triton → 编译 → 重载 → canary | 10–15min | 最优 | 0 | 季度大版本 |
| C. 加第二张同型号 2080 Ti | 一张服务、一张构建/canary | 0 | 最优 | +¥6k | 扩容目标 |
| D. Triton 加载时 on-the-fly 构建 | TensorRT backend 在 load 时编译 | 0（但抢 GPU） | 最优 | 0 | 先 PoC，不能承诺零影响 |

**推荐组合**：A 作为日常发布，B 用于需要 TRT 的大版本，C 作为明年扩容。这样"零停机"与"TRT 延迟"不再互相绑架。

> 方案 A 的前提是压测证明 ONNX Runtime CUDA 的 P99 仍在 §1.3 的 SLO 内。当前容量模型显示 GPU 只用 0.27 张，**有余量用 1.2–1.6× 的运行时换零停机**是划算的；如果压测不达标，就退回 B，并在发布日历里预留窗口。

---

## 8. 流量切换：10 秒回滚的核心

### 8.1 路由解析（orchestrator 侧）

```python
def resolve(doc_id: str, cfg: RouteConfig) -> ReleaseRef:
    if cfg.canary and crc32(doc_id) % 100 < cfg.canary_weight:
        return cfg.canary
    return cfg.stable
```

- 用 `doc_id` 而不是 `request_id`：同一文档多次请求命中同一版本，指标可比、体验一致；
- 无 `doc_id` 用 `hash(tenant + image_sha256)`；
- 每个阶段模型独立 `(name, version)`，不要假设三个模型版本号相同（虽然本方案相同，但接口要允许不同）。

### 8.2 原子写 route（Redis Lua）

```lua
-- KEYS[1] = route:ocsr
-- ARGV[1] = new config json
-- ARGV[2] = expected generation (CAS)
local cur = redis.call('GET', KEYS[1])
if cur then
  local ok, obj = pcall(cjson.decode, cur)
  if ok and tonumber(obj.generation) ~= tonumber(ARGV[2]) then
    return redis.error_reply('generation_conflict')
  end
end
redis.call('SET', KEYS[1], ARGV[1])
redis.call('PUBLISH', 'route:ocsr:changed', ARGV[1])
return 1
```

- Orchestrator 启动时读一次，之后订阅 pub/sub；每 5s 轮询兜底（防丢消息）；
- 配置里带 `generation`，防止旧 Controller 覆盖新配置；
- **切换是单条 Redis 写**，不存在"部分请求看到半成品"。

### 8.3 切流顺序（保证零 5xx）

```
1. 确认 canary 三个模型 /ready 全 true
2. 确认 warmup 通过
3. 写 route: canary=release, weight=1（先 1%）
4. 观察 30min guardrail
5. 1→5→25→50→100，每步满足最小样本与时长
6. promote: stable=canary, canary=null, weight=0
7. 旧版本保留 24h
```

任何一步失败：`weight=0`，canary 置空，stable 不变——**流量从未指向坏版本**。

### 8.4 回滚的两种情况

| 情况 | 动作 | 耗时 |
| :--- | :--- | :--- |
| 还在 canary（未 promote） | `weight=0`，canary=null；旧版本仍在服务 | < 1s（Redis 写） + 5s（orchestrator 刷新） |
| 已 promote（100% 新版本） | `stable=previous_release`，`weight=0`；previous 的模型仍在显存 | < 1s + 5s |
| previous 已被 unload（超过 TTL） | 先重新 load previous（40–90s），再切 | 不满足 10s，属于事故 |

**回滚不需要重建 engine、不需要重新训练、不需要 Pod 重启。**

### 8.5 缓存与版本一致性

- 结果缓存 key 必须含 `model_version`（`sha256(image)+triton_version`），否则回滚后会读到新版本的缓存；
- 灰度期间 stable 与 canary 的缓存互不污染；
- 缓存 TTL 7d 不会导致"回滚后仍返回新结果"，因为 key 不同。

---

## 9. Controller 实现要点

### 9.1 主循环

```python
async def reconcile_loop():
    while True:
        async with leader_election("release-controller"):
            rows = await claim_releases(limit=5)       # FOR UPDATE SKIP LOCKED
            for row in rows:
                try:
                    await advance(row)                  # 幂等执行下一步
                except TerminalError as e:
                    await mark_failed(row, e)
                finally:
                    await release_lock(row)
        await asyncio.sleep(3)
```

### 9.2 单步执行模板

```python
async def advance(rel: Release):
    step = NEXT_STEP[rel.state]
    rec = await get_step(rel.release_id, step.name)
    if rec and rec.status == "SUCCEEDED":
        await transition(rel, step.next_state)
        return
    if rec and rec.status == "RUNNING" and not rec.expired:
        return                                          # 别的 worker 在跑
    await upsert_step(rel.release_id, step.name, "RUNNING")
    try:
        output = await step.run(rel)                    # 必须幂等
        await upsert_step(rel.release_id, step.name, "SUCCEEDED", output)
        await transition(rel, step.next_state)
    except RetryableError as e:
        await upsert_step(rel.release_id, step.name, "FAILED", error=str(e))
        if rel.attempt >= 3:
            raise TerminalError(str(e))
        await transition(rel, rel.state, retry_after=backoff(rel.attempt))
```

### 9.3 超时与租约

| 项 | 值 |
| :--- | :--- |
| 租约 | 60s，续租由 worker 心跳 |
| 单步超时 | package 30m / gate 30m / load 5m / warmup 5m / promote 2m |
| 全局 deadline | 2h（超过则 FAILED，释放资源） |
| 重试 | 指数退避 30s → 2m → 10m，最多 3 次 |
| 崩溃恢复 | 租约过期后另一个 worker 接管；步骤幂等 |

### 9.4 通知

- `POST` webhook：`release.started / gate.failed / canary.started / promoted / rolled_back`；
- 钉钉/Slack 消息带 release_id、模型版本、gate 报告链接、回滚按钮（调用 `POST /v1/releases/{id}/rollback`）。

---

## 10. 失败矩阵（发布管道专属）

| 失败点 | 检测 | 补偿 | 线上影响 |
| :--- | :--- | :--- | :--- |
| 训练 run 指标缺失 | REQUESTED 校验 | `REJECTED` | 无 |
| 制品构建失败 | Builder Job 失败 | `FAILED`，保留日志 | 无 |
| 单架构 engine 失败 | Job 失败 | 不上线（不允许单架构发布） | 无 |
| G1/G2 精度失败 | GateReport.passed=false | `GATE_FAILED` | 无 |
| G3 性能失败 | P99/吞吐不达标 | `GATE_FAILED` | 无 |
| 显存不足 | 预算检查 | `LOAD_FAILED`，不 load | 无 |
| load 第二个模型失败 | Triton API 错误 | 卸载已 load 的 | 无（stable 仍在） |
| load 超时 | wait_ready 超时 | 同上 | 无 |
| warmup 输出不一致 | 比对失败 | 卸载新版本 | 无 |
| canary 指标恶化 | guardrail | `weight=0` | 5% 请求短暂受影响 |
| promote 时 Redis 失败 | Lua 返回错误 | 保持 canary，重试 | 无 |
| Controller 崩溃 | 租约过期 | 新 worker 接管，幂等续跑 | 无 |
| Sync Job 写坏文件 | hash 校验 | 删除临时目录，重试 | 无（Triton 未 load） |
| 旧版本 unload 失败 | API 错误 | 重试 + 告警 | 无（只是占显存） |
| 回滚时 previous 已卸载 | 路由指向不存在版本 | 先 load 再切，告警 | 40–90s 降级 |

---

## 11. 观测：把发布当产品来度量

| 指标 | 类型 | 用途 |
| :--- | :--- | :--- |
| `release_total{state}` | counter | 成功率、失败分布 |
| `release_stage_duration_seconds{stage}` | histogram | 哪一步慢（通常 TRT） |
| `time_to_serve_seconds` | histogram | 训练完成 → canary |
| `triton_load_duration_seconds{model}` | histogram | 冷启动 |
| `warmup_match_ratio` | gauge | 加载完整性 |
| `canary_weight` | gauge | 当前灰度 |
| `route_generation` | gauge | 配置是否生效 |
| `release_fallback_total` | counter | orchestrator 降级到 stable 的次数 |

**DORA 四指标**：
- 发布频率（每周 release 数）；
- 变更前置时间（commit → canary）；
- 变更失败率（FAILED / 总发布）；
- 恢复时间（rollback 触发 → 恢复）。

**发布看板**：一条 release 时间线（每个 step 的开始/结束/耗时/结果），比日志好用得多。

---

## 12. 安全与权限

| 项 | 措施 |
| :--- | :--- |
| 制品签名 | cosign keyless；Sync Job 校验失败不落位 |
| Controller 权限 | 只能操作 `model_release` CRD / Triton repository API / Redis route；不能读训练数据 |
| Triton admin API | 只对 Controller 的 ServiceAccount 开放（NetworkPolicy + mTLS） |
| 路由写权限 | 只有 Controller 能写 `route:*`；orchestrator 只读 |
| 审计 | 每次 load/unload/route 变更写 `release_events` + 审计日志 |
| 人工干预 | 只允许 `rollback` 与 `freeze`（冻结自动发布），不允许手工 load |

---

## 13. 实施路径（建议 3 周）

### Week 1：最短闭环（能演示）

1. `training_runs` + `release_outbox` 表；
2. Controller：`REQUESTED → PACKAGING → LOADING → WARMING → CANARY → PROMOTED`；
3. Builder Job：只做"拷贝已有 ONNX + 单架构 engine"；
4. Triton：共享 PVC + explicit load/unload；
5. Orchestrator：读 route、按版本调用；
6. 验收：训练一个 toy 模型 → 自动 canary 5% → 手动 promote。

### Week 2：门禁与回滚

7. G1/G2/G3/G4 四个 Gate Job；
8. Guardrail 循环 + 自动回滚；
9. 失败补偿与重试；
10. 验收：注入坏模型，自动 `GATE_FAILED`；注入慢模型，自动回滚。

### Week 3：生产化

11. 双架构 engine 并行构建 + 缓存；
12. Leader election + 租约；
13. 发布看板 + 告警 + 审计；
14. 混沌：杀 Controller、Redis 断连、Triton OOM、Sync 中断；
15. 验收：§0 的 6 条指标全部达标。

### MVP 可以砍掉的

- 不做 CRD，用 PG 表 + 轮询；
- 不做 leader election，单副本 `Recreate`；
- 不做 A/B，只做 canary；
- 不做自动 promote，人工点按钮；
- 不做双架构，只发 2080Ti（但要在文档里写明"3090 训练、2080Ti 服务"的架构差异）。

**不能砍的**：门禁、warmup、旧版本保留、回滚、manifest 绑定。

---

## 14. 测试与演练

| 测试 | 方法 | 通过标准 |
| :--- | :--- | :--- |
| 契约测试 | 校验 manifest/route/gate JSON schema | 100% |
| Controller 单测 | fake Triton/Redis/PG | 状态迁移全覆盖 |
| E2E（dry-run） | 不切流，只 load/warmup | 全流程可重放 |
| E2E（真实） | toy 模型 → canary → promote → rollback | 无 5xx |
| 坏模型注入 | 篡改权重/输出 | GATE_FAILED，stable 不变 |
| 慢模型注入 | 人为加延迟 | guardrail 回滚 |
| Controller 崩溃 | 在 LOADING 时 kill | 60s 内恢复，无重复 load |
| Redis 断连 | 切流时断开 | 不切流或保持旧配置，无 5xx |
| Triton OOM | 同时 load 大模型 | 预算检查拦截，stable 不受影响 |
| 回滚演练 | promote 后立即回滚 | ≤ 10s |

---

## 15. 检查清单（上线前逐项打勾）

- [ ] Triton 版本目录全部是数字，manifest 有 `triton_versions` 映射
- [ ] `version_policy` 允许 3 个版本共存（`latest num_versions 3`）
- [ ] `/models` 是共享 PVC，不是 initContainer 拷贝的 emptyDir
- [ ] Controller 只做编排，重活全部是 K8s Job
- [ ] 每个 step 有 `release_steps` 记录，可重入
- [ ] 显存预算检查在 load 之前
- [ ] 三模型 load 有 saga 补偿
- [ ] warmup 200 条 + 输出比对 + P99
- [ ] route 写入是单条 Redis Lua（CAS + pub/sub）
- [ ] canary 按 `doc_id` 哈希，稳定分流
- [ ] 旧版本保留 24h，回滚不重建
- [ ] 结果缓存 key 含 `triton_version`
- [ ] 门禁报告绑定 manifest hash
- [ ] 制品签名 + 落位前校验
- [ ] 发布看板 + 四指标告警
- [ ] 回滚演练 ≤ 10s（有记录）

> **一句话总结**：这条管道的关键不是"调通 Triton load API"，而是把发布做成**有状态、幂等、可补偿、可回滚的事务**；只要做到"新版本先在旁边加载好、验证过、再切一条 Redis 路由"，无缝就是自然结果。


---

## 16. 代码索引（与本管道对应的骨架）

| 文件 | 作用 | 关键点 |
| :--- | :--- | :--- |
| [`reference/release/controller.py`](../reference/release/controller.py) | 状态机 + 对账循环 + HTTP API | DB 租约、幂等 step、失败补偿 |
| [`reference/release/triton_admin.py`](../reference/release/triton_admin.py) | load/unload/ready + 三模型 saga | 先 load 再 ready，失败反序卸载 |
| [`reference/release/route.py`](../reference/release/route.py) | Redis 路由原子切换 | Lua CAS + pub/sub，generation 防覆盖 |
| [`reference/release/artifact.py`](../reference/release/artifact.py) | 制品目录/manifest/校验 | 每个文件 sha256，报告绑定 manifest |
| [`reference/k8s/release-controller.yaml`](../reference/k8s/release-controller.yaml) | 控制器部署 + RBAC | 只能操作 Job/Triton/Redis |
| [`reference/k8s/model-sync-job.yaml`](../reference/k8s/model-sync-job.yaml) | 制品同步 Job 模板 | 共享 PVC、签名/hash 校验、原子落位 |
| [`reference/tools/guardrail_controller.py`](../reference/tools/guardrail_controller.py) | 灰度指标守护 + 自动回滚 | 连续 3 个窗口违反即 weight=0 |
| [`reference/tools/parity_gate.py`](../reference/tools/parity_gate.py) | 三层精度门禁 | 报告绑定 manifest hash |

> **骨架的边界**：`controller.py` 里的 `PACKAGED` 目前直接进入 `GATING`，生产实现应在这里**提交 4 个 K8s Gate Job 并等待**；`builder.upload()` 只返回 URI，生产实现要接 MinIO 上传与 cosign 签名；`warmup` 目前只验证 encoder 可推理与耗时，生产实现要跑 200 条 golden 并做 SMILES 比对。这些位置都有 `TODO` 或注释。

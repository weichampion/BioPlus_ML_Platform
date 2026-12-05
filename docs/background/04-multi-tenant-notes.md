# 多用户、资源切割与抢占调度设计

> 配套：`docs/biopulse_backend_design_spec_v2.md` §3.2 / §3.3 / §7.10
> 结论先说：**v2 有"隔离"，但没有"排队与公平"**。本文补上后者，并给出 2 卡现状与 ≥4 卡演进两条路径。

---

## 0. 直答：现有方案考虑了什么、漏了什么

| 能力 | v2 现状 | 缺口 | 本文对应 |
| :--- | :--- | :--- | :--- |
| 命名空间隔离 | ✅ `bp-online` / `bp-training` / `bp-data` | 没有"按团队/项目"拆分（现已拆为 `bp-training-ocsr` / `bp-training-path`） | §1、§2 |
| CPU/内存配额 | ✅ ResourceQuota 提到 | 没有 LimitRange、没有 per-team 配额表 | §2.1 |
| GPU 切分 | ⚠️ 只写了"在线独占、离线 HAMi" | 没有切片策略、没有 `gpumem/gpucores` 具体值、没有 HAMi 限制说明 | §2.2 |
| 优先级 | ✅ PriorityClass 提到 | 没有抢占规则、没有"谁能抢谁"、没有防饿死 | §3 |
| 抢占 | ❌ 只有 K8s 默认 Pod 抢占 | 会杀掉 12h 训练；没有检查点/挂起/恢复；没有工作负载级队列 | §3、§4 |
| 公平分享 | ❌ | 没有配额借贷、没有 DRF/份额、没有等待时间保障 | §4、§5 |
| 计费/审计 | ❌ | 没有 GPU-Hour 分摊、没有 per-team 报表 | §5 |
| 策略门禁 | ❌ | 谁都能提 GPU Job、都能改 priority | §6 |
| Airflow 兼容 | ❌ | `KubernetesPodOperator` 创建裸 Pod，Kueue/Volcano 无法排队 | §4.4 |
| 争抢测试 | ❌ | 没有"两个团队同时提交"的验收 | §7、§9 |

**一句话**：当前设计适合"2 个团队、2 张卡、彼此客气"；一旦有 3+ 团队、长训练、临时高优任务，就会出现"先到先占、谁横谁赢、训练被杀、在线被吵"。

---

## 1. 多用户模型：先把"谁"定义清楚

### 1.1 身份与租户

| 概念 | 定义 | 落地 |
| :--- | :--- | :--- |
| 用户 | 真实的人 | OIDC / LDAP，Grafana/Argo/Airflow 统一 SSO |
| 团队（tenant） | 资源与成本的归属单位 | 一个 K8s Namespace + MinIO 前缀 + PG schema |
| 项目（project） | 团队内的子归属 | label `biopulse.ai/project`，用于计费/报表 |
| 服务账号 | 流水线/控制器 | 每团队一个 `pipeline-sa`，RBAC 限定在 namespace |
| 平台管理员 | 运维/发布 | `platform-admin` 组，cluster-admin 仅 break-glass |

**租户划分（建议）**

| Namespace | 租户 | 用途 | 典型用户 |
| :--- | :--- | :--- | :--- |
| `bp-online` | platform | Triton、API、Redis | 平台 |
| `bp-orchestration` | platform | Airflow、Argo、MLflow、Controller | 平台 |
| `bp-training-ocsr` | team-ocsr | OCSR 训练/评估/HPO | 化学 ML 工程师 |
| `bp-training-path` | team-path | 病理训练/推理 | 病理 ML 工程师 |
| `bp-data` | platform | Spark/Flink/Ray 批流 | 数据工程 |
| `bp-dev` | 共享 | Notebook/调试（低配额、可被抢） | 所有工程师 |
| `bp-observability` | platform | Prometheus/Grafana/Loki | 平台 |

> 不建议"每个环境一个 namespace 再按团队嵌套"——2 台机器撑不起这种矩阵。**按团队拆，环境用后缀或 label 区分**。

### 1.2 隔离等级（诚实版）

| 等级 | 手段 | 能防 | 防不住 |
| :--- | :--- | :--- | :--- |
| L1 逻辑隔离 | Namespace + RBAC + NetworkPolicy + ResourceQuota | 误删别人资源、跨租户网络访问、无限占资源 | 恶意逃逸、内核漏洞 |
| L2 资源隔离 | requests/limits、整卡独占、HAMi 显存配额 | 一般意义的争抢 | GPU 算力时间片抖动、HAMi 非硬件隔离 |
| L3 数据隔离 | MinIO 前缀 + STS + 桶策略 | 跨团队数据读取 | 有桶管理员权限的人 |
| L4 性能隔离 | 在线独占 GPU、专属节点、优先级 | 在线被批任务吵 | 同卡多租户（本方案不做） |

**必须写进文档的边界**：

- HAMi 的显存限制是**配额**，不是**安全边界**；同卡进程仍可能互相影响（OOM、算力争抢）。
- RTX 3090 / 2080 Ti **不支持 MIG**，无法做到硬件级 GPU 隔离。
- MPS 提供 CUDA context 隔离，但**不隔离显存**，且与 HAMi 冲突；不作为多租户方案。
- 因此：**只允许可信内部团队共享 GPU；不跑外部/不可信代码**。

---

## 2. 资源切割：CPU、内存、GPU、存储

### 2.1 CPU / 内存 / 临时存储

每个团队 namespace 设 `ResourceQuota` + `LimitRange`：

```yaml
apiVersion: v1
kind: ResourceQuota
metadata: {name: team-ocsr-quota, namespace: bp-training-ocsr}
spec:
  hard:
    requests.cpu: "24"
    requests.memory: 64Gi
    limits.cpu: "32"
    limits.memory: 96Gi
    requests.ephemeral-storage: 100Gi
    limits.ephemeral-storage: 200Gi
    persistentvolumeclaims: "4"
    count/jobs.batch: "20"
    nvidia.com/gpu: "1"          # 整卡（训练）
---
apiVersion: v1
kind: LimitRange
metadata: {name: team-ocsr-limits, namespace: bp-training-ocsr}
spec:
  limits:
    - type: Container
      default: {cpu: "2", memory: 8Gi, ephemeral-storage: 20Gi}
      defaultRequest: {cpu: "500m", memory: 2Gi, ephemeral-storage: 5Gi}
      max: {cpu: "16", memory: 48Gi}
```

**为什么必须有 LimitRange**：没有默认 limit 时，一个忘写 resources 的 Pod 会吃掉整节点内存，触发 kubelet OOM，连带影响别人。

### 2.2 GPU 切割：三种模式，按场景选

| 模式 | 机制 | 隔离性 | 适用 | 不适用 |
| :--- | :--- | :--- | :--- | :--- |
| **整卡独占** | device plugin `nvidia.com/gpu: 1` | 强（显存/算力独享） | 在线 Triton、全量训练 | 开发调试、HPO（太浪费） |
| **HAMi vGPU** | `nvidia.com/gpumem` + `nvidia.com/gpucores` | 中（显存配额 + 时间片） | Notebook、小实验、HPO、离线批 | 在线推理（P99 抖动） |
| **时间窗** | Cron/Argo 在固定时段跑批 | 强（不同时跑） | 夜间批处理、病理模型 | 交互式任务 |

**当前 46GB 的分配建议**

| 设备 | 用途 | 分配 | 说明 |
| :--- | :--- | :--- | :--- |
| 3090 24GB | 全量训练 | `nvidia.com/gpu: 1`（独占） | 一次只跑一个训练 Job |
| 3090 24GB | 开发/HPO | `gpumem: 6Gi`, `gpucores: 30` × 2 | 仅在无全量训练时；可被抢占 |
| 2080 Ti 22GB | 在线 Triton | `nvidia.com/gpu: 1`（独占） | 永不切片 |
| 2080 Ti 22GB | 离线批任务 | **不分配**（整卡只给在线） | 批任务去 3090 或 CPU 池 |
| 2080 Ti 22GB | 预留 | — | stable + canary + 峰值/碎片，至少留 6GB |

**HAMi 配置要点**

```yaml
# hami-scheduler/values.yaml（节选）
devicePlugin:
  enabled: true
  deviceSplitCount: 10          # 单卡最多切 10 份
  deviceMemoryScaling: 1.0      # 不要超卖
  deviceCoreScaling: 1.0
scheduler:
  enabled: true
  defaultMem: 0
  defaultCores: 0
```

Pod 请求：

```yaml
resources:
  limits:
    nvidia.com/gpu: 1
    nvidia.com/gpumem: 6144     # MiB
    nvidia.com/gpucores: 30     # 百分比
```

**HAMi 的四个坑**（必须写进 runbook）：

1. **不是硬件隔离**：显存配额靠 `libvgpu.so` 拦截，越界/驱动异常仍可能影响同卡；
2. **与 MPS 冲突**：不要在同一节点同时开 MPS server 和 HAMi device plugin；
3. **与 TensorRT/CUDA Graph 的兼容性需 PoC**：先在 2080Ti 上跑 `trtexec` + 推理压测；
4. **时间片会导致尾延迟**：`gpucores` 只限制占用比例，不保证调度时隙；在线服务禁止使用。

### 2.3 存储与网络

| 资源 | 切割方式 | 注意 |
| :--- | :--- | :--- |
| MinIO | 每团队前缀 `s3://biopulse/teams/{tenant}/` + 桶策略 + STS | 不用每团队一个 bucket（小集群元数据膨胀） |
| PVC | 每团队 `local-path` PVC，nodeAffinity 固定节点 | local-path 不能跨节点漂移 |
| 网络 | 每 namespace 默认 deny + 白名单 | 训练不能访问在线 Triton/Redis/PG |
| 镜像 | Harbor 项目按团队隔离，robot account | 禁止跨项目 push |
| 出口 | 训练 namespace 默认无外网；需要时走代理白名单 | 防数据外泄 |

---

## 3. 抢占：K8s 默认行为不够，必须补"工作负载级"

### 3.1 K8s 默认抢占的真实行为

- 高优 Pod Pending 且无法调度 → 驱逐同节点上的低优 Pod；
- 被驱逐的是 **Pod**，不是 Job；
- 训练 Pod 被驱逐后，Job 会重建 Pod，但**从 epoch 0 开始**（除非有 checkpoint）；
- 如果训练是 Airflow `KubernetesPodOperator` 创建的裸 Pod，**没有 Job 控制器**，Pod 删除即任务失败，只能靠 Airflow retry 从头再来。

**结论**：仅靠 PriorityClass，长训练会被"随时打断且从头再来"，不可接受。

### 3.2 两层抢占模型

| 层 | 机制 | 粒度 | 用途 |
| :--- | :--- | :--- | :--- |
| L1 节点级 | PriorityClass + 节点 taint | Pod | 保护在线/平台组件；训练不得到达在线节点 |
| L2 工作负载级 | GPU Lease / Kueue / Volcano | Job/Workload | 团队之间排队、抢占、恢复 |

**L1 的硬规则**：

```yaml
# 在线节点：只允许 inference/system
taints: [{key: dedicated, value: inference, effect: NoSchedule}]
# 训练节点：只允许 training
taints: [{key: dedicated, value: training, effect: NoSchedule}]
```

这样"训练抢在线卡"在调度层就不可能发生，不需要靠优先级去救。

**L2 的规则**：

| 优先级 | 值 | 可抢占 | 可被抢占 | 典型 |
| :--- | ---: | :---: | :---: | :--- |
| `system-critical` | 1,000,000 | ✅ | ❌ | ingress、CNI、监控、Triton |
| `online-critical` | 900,000 | ✅ | ❌ | API、Redis |
| `platform` | 100,000 | ✅ | ❌ | Airflow、MLflow、Release Controller、监控 |
| `training-full` | 5,000 | ✅ | ✅（仅被 online/system） | 全量训练 |
| `training-hpo` | 4,000 | ✅ | ✅ | HPO、蒸馏 |
| `batch` | 2,000 | ❌ | ✅ | Spark/Flink 批 |
| `dev` | 1,000 | ❌ | ✅ | Notebook、调试 |
| `backfill` | 0 | ❌ | ✅ | 可中断的补算 |

```yaml
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata: {name: training-full}
value: 5000
preemptionPolicy: PreemptLowerPriority
globalDefault: false
description: "全量训练；可抢占 HPO/batch/dev，自身只被 online/system 抢占"
```

### 3.3 可抢占训练的"检查点契约"

任何标记为可抢占的训练 Job 必须满足：

1. 注册 `SIGTERM` handler，在 `terminationGracePeriodSeconds` 内保存 checkpoint；
2. checkpoint 写到 MinIO（不是本地盘），路径含 `run_id/step`；
3. 启动时 `--resume auto`，从最新 checkpoint 继续；
4. 最多被抢占 3 次，之后自动提升为"不可抢占"并告警（防反复横跳）；
5. Job 的 `backoffLimit` 覆盖抢占重试；`activeDeadlineSeconds` 有上限。

```python
def install_preemption_handler(save_fn, grace_seconds=110):
    stop = threading.Event()
    def _handler(signum, frame):
        stop.set()
    signal.signal(signal.SIGTERM, _handler)
    # 训练循环每个 step 检查 stop；或后台线程在收到信号后 save_fn()
    return stop
```

> 如果训练框架不支持 checkpoint（例如某些第三方脚本），**不要给它 `training-full` 优先级**，放 `batch` 并接受随时中断。

### 3.4 防饿死

| 机制 | 做法 |
| :--- | :--- |
| 最大运行时长 | 训练 12h、HPO 4h、batch 6h；超时自动终止并告警 |
| 老化 | 等待 > 2h 的 Job 提升一级队列优先级（自定义控制器） |
| 保留槽位 | 每天保留 2h 给 `dev`，不允许训练占满 |
| 配额上限 | 单团队最多 1 个全量训练 + 2 个 HPO |
| 抢占频率限制 | 同一 Job 1h 内最多被抢占 1 次 |

---

## 4. 队列与公平：2 卡现状 vs ≥4 卡演进

### 4.1 先给结论

| 规模 | 推荐 | 理由 |
| :--- | :--- | :--- |
| **2 卡、2–3 团队（现状）** | **DB GPU Lease + Airflow Pool + PriorityClass** | 简单、可审计、能防"两人同时训"；不需要引入调度器 |
| 4–8 卡、3–6 团队 | **Kueue**（quota/cohort/borrowing/工作负载级抢占） | 原生 K8s、与 Job/JobSet/RayJob 集成 |
| 需要 gang scheduling / DRF | **Volcano**（PodGroup + proportion/DRF） | 多 Pod 训练整组调度，避免死锁 |
| 多集群 | Kueue + MultiKueue | 跨集群配额 |

### 4.2 2 卡现状：DB GPU Lease（推荐先做）

一张 `gpu_leases` 表 + 一个 `gpu-lease` CLI/准入钩子：

```sql
CREATE TABLE gpu_leases (
  gpu_id        TEXT PRIMARY KEY,          -- 3090 / 2080ti
  tenant        TEXT NOT NULL,
  job_id        TEXT NOT NULL,
  priority      INT  NOT NULL,
  state         TEXT NOT NULL,             -- held / preempting / released
  acquired_at   TIMESTAMPTZ NOT NULL,
  heartbeat_at  TIMESTAMPTZ NOT NULL,
  expires_at    TIMESTAMPTZ NOT NULL,
  preemptible   BOOLEAN NOT NULL DEFAULT TRUE
);
```

流程：

```
训练 Job 启动 → gpu-lease acquire --gpu 3090 --job $JOB --priority 5000
  ├─ 空闲：直接拿 lease，写 heartbeat
  ├─ 被占且自己优先级更高：把对方 state=preempting，等对方释放（或超时强杀）
  └─ 被占且自己优先级低：排队（返回 busy，Job 保持 Pending）
训练循环每 30s renew lease
训练结束/被杀 → release
```

**为什么这比 K8s 抢占好**：抢占决策在"Job"层，可以先通知、等 checkpoint、再释放；不会出现"Pod 被删了但没人知道训练要重跑"。

**与 K8s 的关系**：lease 是"平台层准入"，K8s PriorityClass 仍是最后一道保险；两者不冲突。

**局限**：没有真正的公平分享，只是 FIFO + 优先级。2 卡场景够用。

### 4.3 ≥4 卡：Kueue 的关键概念映射

| Kueue 概念 | 本场景 |
| :--- | :--- |
| `ResourceFlavor` | `gpu-3090` / `gpu-2080ti` / `cpu-only`（按 node label/taint） |
| `ClusterQueue` | 一个 GPU 池（如 `cq-gpu-3090`），nominalQuota=实际卡数 |
| `LocalQueue` | 每个团队 namespace 一个，指向 ClusterQueue |
| `Cohort` | 把多个 ClusterQueue 放一起，允许借用空闲配额 |
| `Workload` | 一个 Job/JobSet/RayJob；Kueue 做 all-or-nothing 准入 |
| `borrowingLimit` | 团队可借多少空闲配额 |
| `reclaimWithinCohort` | 借出方需要时，如何收回（`Any` / `LowerPriority` / `Never`） |
| `preemption` | `withinClusterQueue: LowerPriority` 等 |

**关键限制**：Kueue 管的是 **Job/JobSet/RayJob/PyTorchJob**，**不管裸 Pod**。所以：

- Airflow 必须从 `KubernetesPodOperator`（裸 Pod）改为提交 `batch/v1 Job`（Airflow 3 的 `KubernetesJobOperator`，或 Argo Workflows / JobSet）；
- 或者用 Volcano，它在 Pod 层通过 `PodGroup` 做 gang scheduling，能兼容更多提交方式。

### 4.4 Airflow 的改造（必须做，否则队列层接不上）

| 现状 | 问题 | 改法 |
| :--- | :--- | :--- |
| `KubernetesPodOperator` 直接建 Pod | 无 Job 控制器；Kueue 看不到；抢占后无法自动重建 | 改用 `KubernetesJobOperator` / 提交 JobSet / 用 Argo 提交 Workflow |
| Airflow `retries` 从头重跑 | 训练白跑 | Job 内部 checkpoint + `--resume auto` |
| Airflow `pool` 控并发 | 只是平台内并发，不感知 GPU | 与 GPU Lease 联动：拿不到 lease 的 task 保持 queued |

**过渡方案**：保留 KPO，但在启动脚本里先 `gpu-lease acquire`，拿不到就 sleep/退出并由 Airflow 重试；这样至少不会两人同时训同一张卡。**但这不是真正的队列**，只是互斥。

### 4.5 公平分享与配额借贷

| 机制 | 2 卡 | ≥4 卡（Kueue） |
| :--- | :--- | :--- |
| 互斥 | GPU Lease | ClusterQueue quota |
| 优先级 | 数值 + 抢占 | PriorityClass + preemption |
| 借用 | 手工（团队协商） | cohort borrowingLimit |
| 回收 | 高优抢占 | reclaimWithinCohort |
| 公平 | 无（FIFO） | DRF / fair sharing（v0.9+）或 Volcano proportion |
| 防饿死 | 最大时长 + 老化 | 配额保证 + 最大运行时长 |

> **别在 2 卡上追求 DRF**。GPU 只有 1 张能用，任何"公平算法"最后都是"谁先跑完谁让位"；把精力放在**检查点、互斥、优先级、可视化**上，收益更大。

---

## 5. 配额与计费：让"谁用了多少"可见

### 5.1 团队配额表（示例）

| 团队 | GPU（训练） | GPU（在线） | CPU | 内存 | 存储 | 推理配额 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| team-ocsr | 3090 整卡（排队） | 共享 2080Ti | 24 | 64Gi | 300GB | 20 rps |
| team-path | 3090 排队（夜间） | 共享在线服务 | 16 | 48Gi | 200GB | 5 rps |
| platform | — | 2080Ti 独占 | 16 | 32Gi | 100GB | 内部 |
| dev | 6GB 切片 ×2 | — | 8 | 16Gi | 50GB | — |

### 5.2 计费口径

```
GPU-Hour = Σ(容器 GPU 分配数 × 运行秒数) / 3600
成本 = GPU-Hour × ¥/GPU-H × 团队折扣
```

标签规范（缺一不可）：

```yaml
labels:
  biopulse.ai/tenant: team-ocsr
  biopulse.ai/project: ocsr-v2
  biopulse.ai/run-id: tr-01HQ...
  biopulse.ai/workload: training | hpo | batch | inference
```

报表：
- 每团队每日/每月 GPU-H；
- 排队等待时长 P50/P95；
- 抢占次数与被抢占时长；
- 配额利用率（用满/闲置）；
- 推理请求数与 $/千页。

### 5.3 先 showback，再 chargeback

- 第 1 个月：只展示，不扣钱，让团队校准；
- 第 2 个月：内部结算；
- 第 3 个月：与预算挂钩，超额需审批。

---

## 6. 隔离与安全：策略必须机器执行

### 6.1 RBAC 基线

| 主体 | 权限 |
| :--- | :--- |
| 团队用户 | 自己 namespace 的 get/list/create Job/Pod/ConfigMap；不能改 ResourceQuota |
| 团队 pipeline SA | 创建 Job/JobSet；不能 exec；不能读 Secret |
| 发布 Controller | 只能操作 `release` 相关资源 + Triton admin + Redis route |
| 平台管理员 | cluster-admin（break-glass，审计告警） |

### 6.2 Kyverno 策略（必须在准入时拦截）

| 策略 | 作用 |
| :--- | :--- |
| `require-tenant-label` | 所有 Pod/Job 必须有 `biopulse.ai/tenant` |
| `require-resources` | 必须设置 requests/limits |
| `block-gpu-in-online` | `bp-online` 只允许 Triton/API 申请 GPU |
| `require-checkpoint-for-preemptible` | 高优可抢占 Job 必须有 `biopulse.ai/checkpoint=true` 注解 |
| `block-hostpath` | 禁止 hostPath（Triton 的模型 PVC 用 local-path PV，不用 hostPath） |
| `block-latest-tag` | 禁止 `:latest` |
| `require-priorityclass` | GPU Job 必须显式指定 PriorityClass |

示例：

```yaml
apiVersion: kyverno.io/v1
kind: ClusterPolicy
metadata: {name: require-tenant-label}
spec:
  validationFailureAction: Enforce
  rules:
    - name: check-tenant
      match:
        any:
          - resources: {kinds: [Pod, Job]}
      validate:
        message: "label biopulse.ai/tenant is required"
        pattern:
          metadata:
            labels:
              biopulse.ai/tenant: "?*"
```

### 6.3 噪声邻居

| 资源 | 手段 |
| :--- | :--- |
| CPU | requests/limits + CPU manager `static`（可选，绑核给在线） |
| 内存 | limits + LimitRange |
| 磁盘 IO | `blkio` 权重（cgroup v2 用 `io.max`） |
| 网络 | 训练 namespace 限速；MinIO 客户端限流 |
| GPU | 在线独占；离线 HAMi 切片；禁止同卡混跑在线+训练 |
| 日志 | 每团队 Loki 配额，防日志打爆 |

---

## 7. 失败与演练

| 场景 | 预期行为 | 验证 |
| :--- | :--- | :--- |
| 两个团队同时提交全量训练 | 一个运行，一个排队；不双跑 | 提交 2 个 Job，查 lease/queue |
| 高优任务到达 | 低优训练收到 SIGTERM，保存 checkpoint，释放；高优启动 | 观察事件与 checkpoint |
| 训练被抢占后恢复 | 从最近 checkpoint 续跑，指标连续 | 对比 loss 曲线 |
| 在线节点被训练抢占 | **不可能发生**（taint + 优先级 + 策略） | 尝试调度，应 Pending |
| 配额超限 | API 拒绝创建 | `kubectl apply` 报错 |
| HAMi 切片 OOM | 只杀该容器，不影响同卡其他切片 | 注入大 batch |
| 队列死锁（gang） | 全部 Pending，超时告警 | 提交 2 Pod 的 gang，只给 1 卡 |
| 抢占风暴 | 1h 内同 Job 最多 1 次；超过告警 | 模拟连续高优 |
| Controller/Lease 宕机 | lease 过期自动释放；训练可被重新调度 | kill lease 服务 |

---

## 8. 观测

| 指标 | 来源 | 告警 |
| :--- | :--- | :--- |
| `kube_resourcequota` | kube-state-metrics | 使用率 > 90% |
| `kueue_pending_workloads` | Kueue | > 5 持续 30min |
| `kueue_quota_reserved` | Kueue | 配额长期打满 |
| GPU 利用率（按 tenant） | DCGM + pod labels | 团队长期 < 30% 或 > 90% |
| `hami_gpu_memory_allocated` | HAMi | 超卖/接近上限 |
| 排队等待时长 | 自定义 | P95 > 30min |
| 抢占次数 | 事件 | > 3/h |
| OOMKilled | kubelet | 任何 GPU OOM |
| 在线 GPU 分配数 | K8s | ≠ 1 告警（防止被占） |

**看板**：配额使用、队列、抢占时间线、团队 GPU-H、在线保护（Triton 是否独占）。

---

## 9. 实施路径

### Phase 0（本周，1–2 天）：先把"隔离"做硬

1. 建 4 个团队 namespace + ResourceQuota + LimitRange；
2. PriorityClass 全套 + 节点 taint/toleration；
3. Kyverno 三条策略（tenant label、resources、online GPU）；
4. 标签规范 + 现有工作负载补 label。

### Phase 1（1 周）：互斥与抢占

5. `gpu_leases` 表 + CLI + 训练启动/心跳/释放；
6. 训练脚本 SIGTERM + checkpoint + resume；
7. 抢占演练：两个训练排队、高优打断低优、恢复；
8. 验收：不会双跑；被抢后可恢复；在线不受影响。

### Phase 2（1–2 周）：切片与计费

9. 3090 HAMi 切片（dev/HPO），2080Ti 夜间切片；
10. `quota_report.py` 出团队 GPU-H 报表；
11. 周报 showback；
12. 验收：两个 dev 切片 + 一个训练共存；报表准确。

### Phase 3（≥4 卡再做）：Kueue / Volcano

13. 把 Airflow 改成提交 Job/JobSet；
14. 部署 Kueue，建 ClusterQueue/LocalQueue/Cohort；
15. 迁移训练任务，做 borrowing/reclaim 测试；
16. 若要 gang scheduling，评估 Volcano。

---

## 10. 决策记录

| ADR | 决策 | 备选 | 理由 |
| :--- | :--- | :--- | :--- |
| ADR-13 | 2 卡用 **DB Lease + PriorityClass**，不上 Kueue | Kueue、Volcano | 1 张训练卡，队列系统收益 < 运维成本 |
| ADR-14 | 在线 **整卡独占**，离线 HAMi | MPS、全 HAMi | P99 要求；MPS 无显存隔离且冲突 |
| ADR-15 | 训练用 **Job/JobSet**，不用裸 Pod | KPO 裸 Pod | 只有 Job 才能被队列/抢占/重建 |
| ADR-16 | 团队级 namespace，不按环境嵌套 | 多环境矩阵 | 2 节点资源有限，矩阵不可维护 |
| ADR-17 | 先 showback 后 chargeback | 直接扣费 | 避免口径争议 |

---

## 11. 检查清单

- [ ] 每个团队有独立 namespace + quota + limitrange
- [ ] 所有 GPU 工作负载有 tenant/project/run-id 标签
- [ ] 在线节点 taint，训练无法调度过去
- [ ] Triton 使用整卡，未与 HAMi/MPS 混用
- [ ] 训练 Job 支持 SIGTERM + checkpoint + resume
- [ ] 全量训练互斥（lease 或 queue），不会双跑
- [ ] 高优任务能抢占低优训练，且低优能恢复
- [ ] 抢占次数有上限，防风暴
- [ ] 配额超限在准入时被拒绝
- [ ] 在线 namespace 的 GPU 申请被策略拦截
- [ ] 团队 GPU-H 报表可出，口径一致
- [ ] 两个团队同时提交的演练通过
- [ ] 有"在线被抢"的告警（应为 0）

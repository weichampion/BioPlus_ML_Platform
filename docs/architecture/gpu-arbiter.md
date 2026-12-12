# GPU 训练接入 gpu-arbiter（13 + 17 两台的显存仲裁器）

> 2026-12-08 新增。仲裁器本体在 13:/app/llm/llm-router-lab/arbiter.py，设计文档见同目录 ARBITER.md。
> 2026-12-09 起一个仲裁器管两台：13（2080 Ti，弹性约 11.7 GB）和 17（3090，VL 与宿主进程之外约 4 GB）。
> 本文只讲 BioPulse 这一侧：怎么用、改了什么，以及为什么不用 Volcano。

## 用法
| 场景 | 做法 |
|---|---|
| Airflow `train_to_serve` 的 GPU 阶段走仲裁器 | 在 Airflow 环境设置 `BIOPULSE_GPU_POOL=arbiter`（仲裁器挑节点）或 `arbiter-n13` / `arbiter-n17`（固定节点），可选 `BIOPULSE_ARBITER_GPUMEM_MB`（默认 8000）。DAG conf 可以覆盖 `gpumem_mb`、`priority`、`namespace`、`gpu_node`（`"13"`/`"17"`），加急审批通过后传 `urgent_approved=true` |
| 默认 | `BIOPULSE_GPU_POOL=3090`。行为与原来一致：KubernetesPodOperator 起整卡 Pod，用 PG 里的 GpuLeaseManager |
| 单独跑训练 CLI | `python -m biopulse_ml.cli train ... --gpu arbiter`。Pod 需要打上标签 `gpu-arbiter.io/holder=<run_id>` |

## 改动
- `ml/src/biopulse_ml/train/arbiter_lease.py`：`ArbiterLeases`。它与 `GpuLeaseManager` 接口相同，所以 **TrainingRunner 不用改**。
  - managed 模式：容器里有 `GPU_ARBITER_LEASE_ID` 时，直接接管仲裁器已经授予的租约。`release` 什么都不做，因为 Job 结束就等于释放。
  - external 模式：按 holder=run_id 申请租约，排队期间靠轮询续命。被抢占时心跳返回 `preempting`，Runner 保存 checkpoint 后以退出码 3 结束。
- `ml/src/biopulse_ml/cli.py`：`--gpu arbiter` 选用 ArbiterLeases。
- `pipelines/src/biopulse_pipelines/gpu_arbiter.py`：`run_stage()`。它把阶段 Pod 模板提交给仲裁器（managed Job），等它跑完，再取日志里最后一行 JSON 作为 XCom。
  - **抢占 → checkpoint → 重新排队 → 续训** 都在同一个 Airflow task 里完成，不占用 Airflow 的重试次数。
  - 默认的 `securityContext` 满足 bp-training-* 命名空间的 PodSecurity `restricted`。
- `pipelines/airflow/dags/train_to_serve.py`：`GPU_POOL` 开关、`arbiter_stage()`、`--gpu arbiter`。
- 选节点：`run_stage(node=...)` 只在固定节点时带 `node`；Pod 里注入 `NODE_NAME`，external 模式的租约记在 Pod 所在那台。`run_stage(task_type=...)` 传仲裁器任务类型（DAG 默认 train 用 training、其它 GPU 阶段用 eval，conf `gpu_task_type` / `gpu_eval_task_type` 可覆盖，比如 `training-bf16` 只去 Ampere 及以上）。被抢占后只在原节点续跑。
  **注意 `training-artifacts` 是 local-path RWO**：PVC 绑定后，仲裁器读 PV 的 nodeAffinity，把后续阶段和抢占后的重排都留在那台机器。要让训练在 13/17 之间迁移续跑，需要 RWX 存储（如 NFS），且训练镜像要放在两台都能拉的仓库（17:30500）。
- 测试：`ml/tests/test_arbiter_lease.py`（驱动真实的 TrainingRunner）、`pipelines/tests/test_gpu_arbiter_stage.py`、`pipelines/tests/fake_arbiter.py`。

## 优先级与抢占（与 SPEC §11.3/11.4 对应）
- 训练 `training-full`=5000，HPO 4000，`batch`=2000，不可被抢占。13 号机的在线推理模型是 `elastic-inference`=30000–50000，可以抢占训练，训练在 grace 时间内（DAG 中为 90 s）保存 checkpoint（FR-TEN-06/11）。
- 训练之间只有在加急审批通过（`allow_preempt`，C-21）时才可以互相抢占。同一作业 1 小时内最多被抢占 1 次，累计 3 次后不可再被抢占（FR-TEN-07）。审计记录在 13:/var/lib/gpu-arbiter/history.jsonl（FR-TEN-12）。
- 仲裁器在租约授予之后才创建 Pod，所以 HAMi 显存不会在排队期间被提前占住。如果 Pod 起不来（PodSecurity 或配额拒绝、镜像拉不到、无法调度），仲裁器在 90–120 s 内回收租约，`run_stage` 抛错，交给 Airflow 重试。

## 已验证（2026-12-08，13 号机真机）
- **bp-training-ocsr**（PodSecurity restricted）：经仲裁器创建的 GPU Pod 以 uid 1000 运行，HAMi 限额正好是 1500 MiB，XCom 正常取回（9 s）。
- **违规模板**（hostPath、root）：93 s 后租约被回收，报错内容为 PodSecurity 的原因，Job 已清理。
- **真实 TrainingRunner + ArbiterLeases 训练 5000 MB 时被在线 nf4 请求抢占**：
  - SIGTERM 时写出 `step-337.ckpt`，以退出码 3 结束。
  - 仲裁器先拉起 nf4（请求耗时 18 s），训练重新排队。
  - nf4 空闲后，训练从 step 338 续跑到结束，XCom 中带 `resumed_from_step: 338`。
- 单元测试：BioPulse 全量 pytest 通过（Airflow 未安装，DagBag 那 1 项跳过）。

## 已知问题
- **默认 3090 路径（KubernetesPodOperator）没有设置 securityContext。** bp-training-* 是 restricted，现有 DAG 在 K8s 上起的训练 Pod 会被 PodSecurity 拒绝（仲裁器路径已处理）。需要在 `COMMON` 里补上 `security_context` 和 `container_security_context`，并且训练镜像要支持非 root 运行。
- 平台目前没有部署 Airflow、`training-artifacts` PVC、`biopulse-config` 和 `trainer` 镜像，所以完整的 DAG 还没有在集群里端到端跑过。

## 为什么不用 Volcano 做 GPU 抢占（实测结论）
集群里装了 Volcano v1.15.3，已开启 `enqueue, allocate, backfill, preempt, reclaim`，也建了 `bp-online`、`bp-training`、`bp-batch` 等队列。但对于 HAMi 管理的 GPU，它目前**用不上**：
1. **它不认识 `nvidia.com/gpumem`。** HAMi 不把 gpumem 作为节点资源上报（由 hami-scheduler 扩展器记账）。Volcano 把它当成普通的标量资源，节点上看到的是 0。scheduler 日志每秒都在为现有的 GPU Pod 打 "Idle resources turn into negative"，申请 gpumem 的 Pod 会 `Unschedulable: insufficient nvidia.com/gpumem`。
2. **它没法完成 HAMi 的设备绑定。** 只申请 `nvidia.com/gpu: 1` 时，Volcano 能把 Pod 调度上去，但 kubelet 会拒绝：`UnexpectedAdmissionError: Allocate failed ... no binding pod found on node llm1`。HAMi device plugin 只接受 hami-scheduler 写过绑定注解的 Pod。
3. **即使能调度，它的 preempt/reclaim 也只是驱逐 Pod**，不知道哪个推理模型正在服务请求、哪个空闲（只能回收空闲的），也不负责把在线模型缩到 0 或重新拉起。“先通知、在 grace 内 checkpoint、再自动重排”也要另外做。

**要让 Volcano 管 GPU**，得把 HAMi device plugin 换成 Volcano 的 `volcano-vgpu-device-plugin`，资源名改成 `volcano.sh/vgpu-number/-memory`，再启用 `deviceshare` 插件。这会改掉所有现有 GPU Pod（ppocr、bge、whisper、VL、各个模型）的资源声明，属于大迁移。

**适合 Volcano 的地方**：不用 GPU 的批作业，比如 `bp-data` 的 Spark 作业、数据集构建、CPU 评估。可以用它的 gang 调度、队列配额（capability/deserved）、DRF 公平和跨队列 reclaim。GPU 显存的排队与抢占继续由 gpu-arbiter 负责，两者互不冲突。

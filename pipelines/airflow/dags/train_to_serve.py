"""train_to_serve —— 训练 → 发布（SPEC §8.2 / §9.3，任务无关，由 TaskSpec + 训练配置决定 recipe）。

data_gate → train（GPU Lease）→ evaluate → export → [auto_release] request_release → release-controller

- 触发：ocsr-api `POST /v1/training-jobs`（dag_run_id = training_job_id，幂等）或 build_dataset 的 train_after；
- 每个阶段是一个 KubernetesPodOperator，执行 `python -m biopulse_ml.cli <cmd>`（见 ml/src/biopulse_ml/cli.py）；
- 训练容器内由 TrainingRunner 获取 GPU Lease（FR-TEN-09），被抢占时 checkpoint 后以退出码 3 结束，
  Airflow 重试即从 checkpoint 续训（FR-TEN-06 / FR-TRAIN-01）；
- BIOPULSE_GPU_POOL=arbiter / arbiter-n13 / arbiter-n17 时，GPU 阶段改为向 gpu-arbiter（13+17 两台的显存仲裁器）提交
  managed 作业（arbiter = 由仲裁器挑节点，-n13 / -n17 = 固定节点；DAG conf gpu_node 可覆盖）：
  按 MB 申请显存、按优先级排队；被在线推理 / 加急作业抢占时在 task 内部自动 checkpoint→重排→续训
  （见 biopulse_pipelines.gpu_arbiter 与 docs/architecture/gpu-arbiter.md）；默认 3090 整卡路径不变；
- 训练只写运行目录与 mlflow 桶（FR-TRAIN-03）；export 上传到 `mlflow/runs/...`，作为发布的 source_uri；
- 最后一步 `POST /v1/releases`，以 dag_run_id 为 training_run_id 幂等键（FR-REL-12 / AC-REL-06）；
- DAG 成功 / 失败回调写回 training_jobs.status（API 的 GET /v1/training-jobs 同时会读时同步）。
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from biopulse_pipelines import airflow_tasks as T
from biopulse_pipelines import gpu_arbiter as GA
from kubernetes.client import models as k8s

REGISTRY = os.environ.get("BIOPULSE_REGISTRY", "harbor.local/biopulse")
TAG = os.environ.get("BIOPULSE_IMAGE_TAG", "0.1.0")
EXECUTOR = os.environ.get("BIOPULSE_TRAIN_EXECUTOR", "kubernetes")   # kubernetes | local
GPU_POOL = os.environ.get("BIOPULSE_GPU_POOL", "3090")   # 3090（整卡 KPO）| arbiter | arbiter-n13 | arbiter-n17（显存租约）
ARBITER_NODE = {"arbiter-n13": "13", "arbiter-n17": "17"}.get(GPU_POOL)   # None = 仲裁器挑
ARBITER_GPUMEM_MB = int(os.environ.get("BIOPULSE_ARBITER_GPUMEM_MB", "8000"))
# 仲裁器作业的 CPU / 内存申请：默认值按大内存节点设定，单机环境用环境变量下调，否则 Pod 会一直 Pending
ARBITER_REQUESTS = {"cpu": os.environ.get("BIOPULSE_ARBITER_CPU", "4"),
                    "memory": os.environ.get("BIOPULSE_ARBITER_MEMORY", "16Gi")}
ARBITER_LIMITS = {"cpu": os.environ.get("BIOPULSE_ARBITER_CPU_LIMIT", "8"),
                  "memory": os.environ.get("BIOPULSE_ARBITER_MEMORY_LIMIT", "24Gi")}
TRAINER = f"{REGISTRY}/trainer:{TAG}"          # deploy/docker/Dockerfile.python --build-arg SERVICE=... + torch
RUN = "{{ run_id }}"
CLI = ["python", "-m", "biopulse_ml.cli"]
ARGS = ["--task", "{{ dag_run.conf['task'] }}", "--dataset-version", "{{ dag_run.conf['dataset_version'] }}"]

LABELS = {
    "biopulse.ai/tenant": "{{ dag_run.conf.get('tenant', 'team-ocsr') }}",
    "biopulse.ai/project": "{{ dag_run.conf['task'] }}",
    "biopulse.ai/run-id": "{{ run_id | replace(':', '-') | replace('+', '-') | truncate(63, True, '') }}",
}

COMMON = dict(
    namespace="{{ dag_run.conf.get('namespace', 'bp-training-ocsr') }}",
    image=TRAINER,
    service_account_name="trainer",
    image_pull_policy="IfNotPresent",
    on_finish_action="delete_pod",
    reattach_on_restart=True,
    get_logs=True,
    log_events_on_failure=True,
    retries=2,                                   # SPEC §8.2：失败重试 2 次，指数退避
    retry_delay=timedelta(minutes=2),
    retry_exponential_backoff=True,
    max_retry_delay=timedelta(minutes=30),
    env_from=[k8s.V1EnvFromSource(config_map_ref=k8s.V1ConfigMapEnvSource(name="biopulse-config")),
              k8s.V1EnvFromSource(secret_ref=k8s.V1SecretEnvSource(name="biopulse-secrets"))],
    env_vars={"ARTIFACT_ROOT": "/artifacts/runs", "EXPORT_UPLOAD": "1",
              "BIOPULSE_TENANT": "{{ dag_run.conf.get('tenant', 'team-ocsr') }}"},
    volumes=[k8s.V1Volume(name="artifacts", persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
        claim_name="training-artifacts")),
             k8s.V1Volume(name="dshm", empty_dir=k8s.V1EmptyDirVolumeSource(medium="Memory", size_limit="8Gi"))],
    volume_mounts=[k8s.V1VolumeMount(name="artifacts", mount_path="/artifacts"),
                   k8s.V1VolumeMount(name="dshm", mount_path="/dev/shm")],  # noqa: S108 - 共享内存挂载点
)

# bp-training-* 强制 PodSecurity restricted
RESTRICTED = dict(
    security_context=k8s.V1PodSecurityContext(run_as_non_root=True, run_as_user=1000, run_as_group=1000, fs_group=1000,
                                              seccomp_profile=k8s.V1SeccompProfile(type="RuntimeDefault")),
    container_security_context=k8s.V1SecurityContext(allow_privilege_escalation=False,
                                                     capabilities=k8s.V1Capabilities(drop=["ALL"])),
)

# 输出不被下游使用的阶段不推 XCom：sidecar 容器没有 securityContext，会被 restricted 命名空间拒绝
CPU = dict(
    do_xcom_push=False,
    container_resources=k8s.V1ResourceRequirements(requests={"cpu": "2", "memory": "4Gi"},
                                                   limits={"cpu": "4", "memory": "8Gi"}),
    priority_class_name="batch",
)

GPU_TRAIN = dict(
    do_xcom_push=True,                           # biopulse_ml.cli 写 /airflow/xcom/return.json
    node_selector={"gpu-model": "rtx-3090"},
    tolerations=[k8s.V1Toleration(key="dedicated", operator="Equal", value="training", effect="NoSchedule")],
    container_resources=k8s.V1ResourceRequirements(
        # P0-3：HAMi 下整卡独占必须同时声明 gpucores=100 与 gpumem-percentage=100。
        requests={"cpu": "8", "memory": "24Gi", "nvidia.com/gpu": "1",
                  "nvidia.com/gpucores": "100", "nvidia.com/gpumem-percentage": "100"},
        limits={"cpu": "12", "memory": "28Gi", "nvidia.com/gpu": "1",
                "nvidia.com/gpucores": "100", "nvidia.com/gpumem-percentage": "100"}),
    priority_class_name="{{ dag_run.conf.get('priority', 'training-full') }}",
    active_deadline_seconds=12 * 3600,                       # FR-TEN-08
    annotations={"biopulse.ai/checkpoint": "true"},           # Kyverno bp-require-checkpoint
    termination_grace_period=90,                             # SIGTERM 后 60s 内 checkpoint（FR-TRAIN-01）
)


def arbiter_stage(stage: str, args: list, workload: str, **ctx):
    """GPU 阶段 → gpu-arbiter managed 作业；返回值即 XCom（与 KPO 的 /airflow/xcom/return.json 同内容）"""
    from kubernetes.client import ApiClient  # noqa: PLC0415
    ser = ApiClient().sanitize_for_serialization
    conf = ctx["dag_run"].conf
    tpl = GA.pod_template(
        image=TRAINER, command=CLI, args=[str(a) for a in args],
        labels={**{k: ctx["task"].render_template(v, ctx) for k, v in LABELS.items()}, "biopulse.ai/workload": workload},
        env={"ARTIFACT_ROOT": "/artifacts/runs", "EXPORT_UPLOAD": "1", "BIOPULSE_TENANT": conf.get("tenant", "team-ocsr")},
        env_from=ser(COMMON["env_from"]), volumes=ser(COMMON["volumes"]), volume_mounts=ser(COMMON["volume_mounts"]),
        service_account=COMMON["service_account_name"], annotations={"biopulse.ai/checkpoint": "true"},
        requests=ARBITER_REQUESTS, limits=ARBITER_LIMITS)
    return GA.run_stage(stage=stage, run_id=ctx["run_id"], template=tpl,
                        gpumem_mb=int(conf.get("gpumem_mb", ARBITER_GPUMEM_MB)),
                        priority=conf.get("priority", "training-full"), tenant=conf.get("tenant", "team-ocsr"),
                        namespace=conf.get("namespace", "bp-training-ocsr"), grace_sec=90,
                        allow_preempt=bool(conf.get("urgent_approved", False)),   # 加急审批通过（C-21）
                        preemptible=conf.get("priority", "training-full") != "batch",
                        node=conf.get("gpu_node", ARBITER_NODE),
                        # 仲裁器任务类型：决定能去哪些 GPU（如 training-bf16 只去 Ampere 及以上），conf 可覆盖
                        task_type=(conf.get("gpu_task_type", "training") if stage == "train"
                                   else conf.get("gpu_eval_task_type", "eval")),
                        timeout_s=12 * 3600)                                       # FR-TEN-08


def _on_success(context):
    T.call("update_training_job", training_job_id=context["dag_run"].conf.get("training_job_id"), status="succeeded")


def _on_failure(context):
    T.call("update_training_job", training_job_id=context["dag_run"].conf.get("training_job_id"), status="failed")


def validate_conf(**ctx):
    conf = T.training_conf(ctx["dag_run"].conf)
    T.call("update_training_job", training_job_id=conf.get("training_job_id"), status="running",
           orchestrator_ref=f"airflow:train_to_serve/{ctx['run_id']}")
    return conf


def release(**ctx):
    conf = T.training_conf(ctx["dag_run"].conf)
    ti = ctx["ti"]
    return T.request_release(conf, ctx["run_id"], T.parse_xcom(ti.xcom_pull(task_ids="train")),
                             T.parse_xcom(ti.xcom_pull(task_ids="export")))


with DAG(
    dag_id="train_to_serve",
    description="数据门禁 → 训练 → 评估 → 导出 → 发布（recipe 由训练配置决定）",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=2,                           # GPU 互斥由 Lease 保证，不靠 Airflow 并发
    on_success_callback=_on_success,
    on_failure_callback=_on_failure,
    default_args={"owner": "ml-platform"},
    tags=["biopulse", "train", "release"],
    doc_md=__doc__,
) as dag:
    conf = PythonOperator(task_id="validate_conf", python_callable=validate_conf)

    def stage(task_id: str, args: list[str], workload: str, gpu: bool):
        """K8s（默认）：KubernetesPodOperator；单机 / docker-compose：BIOPULSE_TRAIN_EXECUTOR=local → BashOperator。
        两种方式执行的是同一个 CLI，最后一行 JSON 即 XCom。"""
        if EXECUTOR == "local":
            cmd = [os.environ.get("BIOPULSE_PYTHON", CLI[0]), *CLI[1:], *args]
            return BashOperator(task_id=task_id, bash_command=" ".join(cmd), do_xcom_push=True,
                                env={**os.environ,
                                     "ARTIFACT_ROOT": os.environ.get("ARTIFACT_ROOT", "/opt/airflow/runs")},
                                retries=2, retry_delay=timedelta(minutes=1))
        if gpu and GPU_POOL.startswith("arbiter"):
            return PythonOperator(task_id=task_id, python_callable=arbiter_stage,
                                  op_kwargs={"stage": task_id, "args": args, "workload": workload},
                                  retries=COMMON["retries"], retry_delay=COMMON["retry_delay"],
                                  retry_exponential_backoff=True, max_retry_delay=COMMON["max_retry_delay"])
        # 不要 GPU 的阶段屏蔽显卡（节点默认 nvidia 运行时，不屏蔽会绕过 HAMi）；要 GPU 的由 HAMi 指定卡
        common = COMMON if gpu else {**COMMON, "env_vars": {**COMMON["env_vars"], "NVIDIA_VISIBLE_DEVICES": "void"}}
        return KubernetesPodOperator(task_id=task_id, name=task_id.replace("_", "-"), cmds=CLI, arguments=args,
                                     labels={**LABELS, "biopulse.ai/workload": workload}, **common,
                                     **RESTRICTED, **(GPU_TRAIN if gpu else CPU))

    gpu_flag = (["--gpu", "none"] if EXECUTOR == "local" else
                ["--gpu", "arbiter"] if GPU_POOL.startswith("arbiter") else ["--gpu", "3090"])
    data_gate = stage("data_gate", ["data-gate", *ARGS], "data-gate", gpu=False)
    train = stage("train", ["train", *ARGS, "--run-id", RUN, "--config", "{{ dag_run.conf['config_uri'] }}",
                            "--training-job-id", "{{ dag_run.conf.get('training_job_id', '') }}",
                            "--priority", "{{ dag_run.conf.get('priority', 'training-full') }}", *gpu_flag],
                  "training", gpu=True)
    evaluate = stage("evaluate", ["evaluate", *ARGS, "--run-id", RUN], "evaluation", gpu=True)
    export = stage("export", ["export", *ARGS, "--run-id", RUN, "--upload"], "export", gpu=True)

    auto_release = ShortCircuitOperator(
        task_id="auto_release", python_callable=lambda **c: bool(c["dag_run"].conf.get("auto_release", True)))

    request_release = PythonOperator(task_id="request_release", python_callable=release, retries=3,
                                     retry_delay=timedelta(seconds=30))

    conf >> data_gate >> train >> evaluate >> export >> auto_release >> request_release

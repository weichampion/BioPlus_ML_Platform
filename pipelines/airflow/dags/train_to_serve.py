"""train_to_serve —— 训练 → 发布（SPEC §8.2 / §9.3，任务无关，由 TaskSpec + 训练配置决定 recipe）。

data_gate → train（GPU Lease）→ evaluate → export → [auto_release] request_release → release-controller

- 触发：ocsr-api `POST /v1/training-jobs`（dag_run_id = training_job_id，幂等）或 build_dataset 的 train_after；
- 每个阶段是一个 KubernetesPodOperator，执行 `python -m biopulse_ml.cli <cmd>`（见 ml/src/biopulse_ml/cli.py）；
- 训练容器内由 TrainingRunner 获取 GPU Lease（FR-TEN-09），被抢占时 checkpoint 后以退出码 3 结束，
  Airflow 重试即从 checkpoint 续训（FR-TEN-06 / FR-TRAIN-01）；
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
from kubernetes.client import models as k8s

REGISTRY = os.environ.get("BIOPULSE_REGISTRY", "harbor.local/biopulse")
TAG = os.environ.get("BIOPULSE_IMAGE_TAG", "0.1.0")
EXECUTOR = os.environ.get("BIOPULSE_TRAIN_EXECUTOR", "kubernetes")   # kubernetes | local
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
    do_xcom_push=True,                           # biopulse_ml.cli 写 /airflow/xcom/return.json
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

CPU = dict(
    container_resources=k8s.V1ResourceRequirements(requests={"cpu": "2", "memory": "4Gi"},
                                                   limits={"cpu": "4", "memory": "8Gi"}),
    priority_class_name="batch",
)

GPU_TRAIN = dict(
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


def _on_success(context):
    T.update_training_job(context["dag_run"].conf.get("training_job_id"), "succeeded")


def _on_failure(context):
    T.update_training_job(context["dag_run"].conf.get("training_job_id"), "failed")


def validate_conf(**ctx):
    conf = T.training_conf(ctx["dag_run"].conf)
    T.update_training_job(conf.get("training_job_id"), "running",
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
            return BashOperator(task_id=task_id, bash_command=" ".join([*CLI, *args]), do_xcom_push=True,
                                env={**os.environ,
                                     "ARTIFACT_ROOT": os.environ.get("ARTIFACT_ROOT", "/opt/airflow/runs")},
                                retries=2, retry_delay=timedelta(minutes=1))
        return KubernetesPodOperator(task_id=task_id, name=task_id.replace("_", "-"), cmds=CLI, arguments=args,
                                     labels={**LABELS, "biopulse.ai/workload": workload}, **COMMON,
                                     **(GPU_TRAIN if gpu else CPU))

    gpu_flag = ["--gpu", "none"] if EXECUTOR == "local" else ["--gpu", "3090"]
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

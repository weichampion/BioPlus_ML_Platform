"""
ocsr_train_to_serve —— Airflow 阶段编排（spec §4.2 / §6 / §15）

设计原则：
1. Airflow 只编排"阶段"，不做 per-document fan-out（那是 Argo Workflows 的事）；
2. 每个阶段是一个 KubernetesPodOperator，资源/节点在 Pod 级别声明；
3. 所有门禁失败 = task fail，不允许"警告后继续"；
4. 训练与编译必须调度到正确的 GPU 架构（3090 -> sm_86，2080Ti -> sm_75）。

注意：`on_finish_action="delete_pod"` + `reattach_on_restart=True` 是 2.7+ 的关键参数，
v1 的模板缺少它们，会在 worker 重启后产生孤儿 Pod。
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.empty import EmptyOperator
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.utils.task_group import TaskGroup
from kubernetes.client import models as k8s

REGISTRY = "harbor.local/biopulse"
IMAGE_TAG = "1.4.0"

COMMON = dict(
    namespace="{{ params.training_namespace }}",
    service_account_name="airflow-worker",
    image_pull_policy="IfNotPresent",
    on_finish_action="delete_pod",
    reattach_on_restart=True,
    get_logs=True,
    log_events_on_failure=True,
    active_deadline_seconds=6 * 3600,
    retries=2,
    retry_delay=timedelta(minutes=5),
    retry_exponential_backoff=True,
    max_retry_delay=timedelta(minutes=30),
)

GPU_3090 = dict(
    node_selector={"gpu-model": "rtx-3090"},
    tolerations=[k8s.V1Toleration(key="dedicated", operator="Equal", value="training", effect="NoSchedule")],
    container_resources=k8s.V1ResourceRequirements(
        requests={"cpu": "8", "memory": "24Gi", "nvidia.com/gpu": "1"},
        limits={"cpu": "12", "memory": "28Gi", "nvidia.com/gpu": "1"},
    ),
)

GPU_2080TI = dict(
    node_selector={"gpu-model": "rtx-2080ti"},
    tolerations=[k8s.V1Toleration(key="dedicated", operator="Equal", value="inference", effect="NoSchedule")],
    container_resources=k8s.V1ResourceRequirements(
        requests={"cpu": "4", "memory": "8Gi", "nvidia.com/gpu": "1"},
        limits={"cpu": "8", "memory": "16Gi", "nvidia.com/gpu": "1"},
    ),
)

CPU_BIG = dict(
    container_resources=k8s.V1ResourceRequirements(
        requests={"cpu": "8", "memory": "16Gi"},
        limits={"cpu": "12", "memory": "24Gi"},
    ),
)


with DAG(
    dag_id="ocsr_train_to_serve",
    description="数据门禁 -> 训练 -> 导出 -> TRT 编译 -> 精度/性能门禁 -> 注册 -> 灰度",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "ml-platform", "depends_on_past": False},
    params={
        "dataset_version": Param("ocsr-v1.3", type="string"),
        "model_version": Param("1.7.3", type="string"),
        "git_sha": Param("HEAD", type="string"),
        "precision": Param("fp16", enum=["fp16", "int8"]),
        "canary_weight": Param(5, type="integer", minimum=0, maximum=100),
        "skip_training": Param(False, type="boolean"),
        "training_namespace": Param("bp-training-ocsr", type="string"),
    },
    tags=["ocsr", "release"],
    doc_md=__doc__,
) as dag:

    start = EmptyOperator(task_id="start")
    end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    # ---------- 1. 数据 ----------
    with TaskGroup("data", tooltip="数据集构建与门禁") as data:
        validate_dataset = KubernetesPodOperator(
            task_id="validate_dataset",
            image=f"{REGISTRY}/data-builder:{IMAGE_TAG}",
            cmds=["python", "-m", "biopulse.data.validate"],
            arguments=[
                "--dataset", "{{ params.dataset_version }}",
                "--strict",
                "--report", "s3://biopulse/gold/reports/{{ ds }}/validation.json",
            ],
            **COMMON, **CPU_BIG,
        )

        # 仅在需要重建时执行；build 内部按 doc_sha256 增量
        build_webdataset = KubernetesPodOperator(
            task_id="build_webdataset",
            image=f"{REGISTRY}/data-builder:{IMAGE_TAG}",
            cmds=["python", "-m", "biopulse.data.pack"],
            arguments=[
                "--dataset", "{{ params.dataset_version }}",
                "--shard-size-mb", "256",
                "--out", "s3://biopulse/gold/datasets/ocsr/{{ params.dataset_version }}",
            ],
            **COMMON, **CPU_BIG,
        )
        validate_dataset >> build_webdataset

    # ---------- 2. 训练（3090） ----------
    with TaskGroup("train", tooltip="检测器 + OCSR 主模型") as train:
        train_detector = KubernetesPodOperator(
            task_id="train_detector",
            image=f"{REGISTRY}/ocsr-trainer:{IMAGE_TAG}",
            cmds=["python", "-m", "biopulse.train.detector"],
            arguments=[
                "--data", "{{ params.dataset_version }}",
                "--config", "configs/train/detector_1024.yaml",
                "--epochs", "100",
                "--mlflow-run-name", "det-{{ params.git_sha[:7] }}-{{ ts_nodash }}",
            ],
            **COMMON, **GPU_3090,
        )

        train_ocsr = KubernetesPodOperator(
            task_id="train_ocsr",
            image=f"{REGISTRY}/ocsr-trainer:{IMAGE_TAG}",
            cmds=["python", "-m", "biopulse.train.ocsr"],
            arguments=[
                "--data", "{{ params.dataset_version }}",
                "--config", "configs/train/ocsr_swinb_384.yaml",
                "--epochs", "40",
                "--resume", "auto",
                "--mlflow-run-name", "ocsr-{{ params.git_sha[:7] }}-{{ ts_nodash }}",
            ],
            # 训练脚本需把 run_id 写入 /airflow/xcom/return.json，供下游导出使用
            do_xcom_push=True,
            **COMMON, **GPU_3090,
        )
        train_detector >> train_ocsr

    # ---------- 3. 评估 ----------
    evaluate = KubernetesPodOperator(
        task_id="evaluate",
        image=f"{REGISTRY}/ocsr-trainer:{IMAGE_TAG}",
        cmds=["python", "-m", "biopulse.eval.ocsr"],
        arguments=[
            "--data", "{{ params.dataset_version }}",
            "--split", "test",
            "--slices", "scaffold,source,quality,stereo",
            "--bootstrap", "1000",
            "--out", "s3://biopulse/gold/reports/{{ ds }}/eval.json",
        ],
        **COMMON, **GPU_3090,
    )

    # ---------- 4. 导出与编译 ----------
    export_onnx = KubernetesPodOperator(
        task_id="export_onnx",
        image=f"{REGISTRY}/ocsr-trainer:{IMAGE_TAG}",
        cmds=["python", "-m", "biopulse.export.onnx"],
        arguments=[
            "--run-id", "{{ ti.xcom_pull(task_ids='train.train_ocsr', key='return_value') }}",
            "--out", "/artifacts/{{ params.model_version }}",
        ],
        **COMMON, **CPU_BIG,
    )

    with TaskGroup("compile", tooltip="按 GPU 架构分别编译") as compile_trt:
        compile_sm75 = KubernetesPodOperator(
            task_id="compile_sm75",
            image=f"{REGISTRY}/trt-builder:8.6.1",
            cmds=["bash", "/opt/biopulse/build_trt.sh"],
            arguments=["--arch", "sm_75", "--precision", "{{ params.precision }}"],
            **COMMON, **GPU_2080TI,
        )
        compile_sm86 = KubernetesPodOperator(
            task_id="compile_sm86",
            image=f"{REGISTRY}/trt-builder:8.6.1",
            cmds=["bash", "/opt/biopulse/build_trt.sh"],
            arguments=["--arch", "sm_86", "--precision", "{{ params.precision }}"],
            **COMMON, **GPU_3090,
        )

    # ---------- 5. 门禁 ----------
    with TaskGroup("gates", tooltip="三层精度 + 性能，任一失败即阻断") as gates:
        onnx_parity = KubernetesPodOperator(
            task_id="onnx_parity",
            image=f"{REGISTRY}/ocsr-trainer:{IMAGE_TAG}",
            cmds=["python", "-m", "biopulse.gates.parity"],
            arguments=["--layer", "onnx_vs_torch", "--golden", "s3://biopulse/gold/golden/5k"],
            **COMMON, **CPU_BIG,
        )
        trt_parity = KubernetesPodOperator(
            task_id="trt_parity",
            image=f"{REGISTRY}/trt-builder:8.6.1",
            cmds=["python", "-m", "biopulse.gates.parity"],
            arguments=["--layer", "trt_vs_onnx", "--golden", "s3://biopulse/gold/golden/5k"],
            **COMMON, **GPU_2080TI,
        )
        perf_gate = KubernetesPodOperator(
            task_id="perf_gate",
            image=f"{REGISTRY}/perf-runner:{IMAGE_TAG}",
            cmds=["python", "-m", "biopulse.gates.perf"],
            arguments=["--concurrency", "1:32:2", "--max-p99-ms", "80", "--min-rps", "150"],
            **COMMON, **GPU_2080TI,
        )
        onnx_parity >> trt_parity >> perf_gate

    # ---------- 6. 注册与灰度 ----------
    register = KubernetesPodOperator(
        task_id="register_model",
        image=f"{REGISTRY}/release-cli:{IMAGE_TAG}",
        cmds=["python", "-m", "biopulse.release.register"],
        arguments=[
            "--model", "ocsr",
            "--version", "{{ params.model_version }}",
            "--gate-report", "s3://biopulse/gold/reports/{{ ds }}/",
            "--alias", "staging",
            "--tag", "release_state=staging",
        ],
        **COMMON, **CPU_BIG,
    )

    shadow = KubernetesPodOperator(
        task_id="deploy_shadow",
        image=f"{REGISTRY}/release-cli:{IMAGE_TAG}",
        cmds=["python", "-m", "biopulse.release.shadow"],
        arguments=["--version", "{{ params.model_version }}", "--duration-min", "1440"],
        **COMMON, **CPU_BIG,
    )

    canary = KubernetesPodOperator(
        task_id="promote_canary",
        image=f"{REGISTRY}/release-cli:{IMAGE_TAG}",
        cmds=["python", "-m", "biopulse.release.canary"],
        arguments=[
            "--version", "{{ params.model_version }}",
            "--weight", "{{ params.canary_weight }}",
            "--auto-rollback",
        ],
        **COMMON, **CPU_BIG,
    )

    start >> data >> train >> evaluate >> export_onnx >> compile_trt >> gates >> register >> shadow >> canary >> end

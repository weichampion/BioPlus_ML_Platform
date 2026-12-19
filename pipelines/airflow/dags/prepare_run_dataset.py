"""prepare_run_dataset / delete_run_dataset —— 代码运行用的数据集（SPEC §17.7 C-39）。

plan（校验分片、生成预签名地址）→ process（17 号机上的处理 Pod：下载、解压、清洗、去重、切分）→ register（入库）

- 触发：ocsr-api `POST /v1/run-datasets/{id}/process`，dag_run_id = dataset_id（幂等）；
- 处理 Pod 在 bp-data，固定在 17 号机（训练 Pod 也在那里，数据不用再搬），只读挂载 /data/models、读写 /data/datasets；
- 处理脚本是 biopulse_pipelines.run_dataset，只用标准库，以源码传给 Pod，镜像不需要装平台代码；
- Pod 拿到的是预签名地址，不持有对象存储密钥；
- HuggingFace 来源由处理 Pod 直接下载：默认走 hf-mirror.com（RUN_DATASET_HF_ENDPOINT），可选代理
  RUN_DATASET_HF_PROXY；需要授权的数据集，把令牌存到 bp-data 的 Secret hf-token（键 HF_TOKEN）。
  集群 DNS（CoreDNS）解析外网域名时有时失败，处理 Pod 在集群 DNS 之后加一个备用 DNS（RUN_DATASET_DNS_FALLBACK）：
  集群内名字（minio.bp-data）照常解析，外网域名失败时换备用的。
"""

from __future__ import annotations

import base64
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.configuration import conf as airflow_conf
from airflow.operators.python import PythonOperator
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from biopulse_pipelines import airflow_tasks as T
from biopulse_pipelines import run_dataset
from kubernetes.client import models as k8s

IMAGE = os.environ.get("RUN_DATASET_IMAGE", "192.168.1.17:30500/notebook/python:1.0")
NODE = os.environ.get("RUN_DATASET_NODE", "llmsever")
NAMESPACE = os.environ.get("RUN_DATASET_NAMESPACE", "bp-data")
SRC = base64.b64encode(Path(run_dataset.__file__).read_bytes()).decode()
# 源码走 base64：命令参数会经过 Jinja 渲染，源码里的花括号不能被当成模板
BOOT = ["python3", "-c", "import base64,sys;exec(compile(base64.b64decode(sys.argv.pop(1)),'run_dataset.py','exec'))"]

DID = "{{ dag_run.conf['dataset_id'] }}"
ENV = {"PYTHONUNBUFFERED": "1", "RD_ROOT": "/data/datasets", "RD_MODELS": "/data/models",
       "NVIDIA_VISIBLE_DEVICES": "void"}        # 不用 GPU：节点默认 nvidia 运行时，不屏蔽会绕过 HAMi 看到整张卡
HF_ENV = {"HF_ENDPOINT": os.environ.get("RUN_DATASET_HF_ENDPOINT", "https://hf-mirror.com")}
DNS = k8s.V1PodDNSConfig(
    nameservers=[os.environ.get("RUN_DATASET_CLUSTER_DNS", "10.96.0.10"),
                 os.environ.get("RUN_DATASET_DNS_FALLBACK", "192.168.1.1")],
    searches=[f"{NAMESPACE}.svc.cluster.local", "svc.cluster.local", "cluster.local"],
    options=[k8s.V1PodDNSConfigOption(name="ndots", value="5")])
if proxy := os.environ.get("RUN_DATASET_HF_PROXY"):
    HF_ENV |= {"HTTPS_PROXY": proxy, "HTTP_PROXY": proxy, "https_proxy": proxy, "http_proxy": proxy}

POD = dict(
    namespace=NAMESPACE,
    image=IMAGE,
    cmds=BOOT,
    node_selector={"kubernetes.io/hostname": NODE},
    tolerations=[k8s.V1Toleration(key="node-role.kubernetes.io/control-plane", operator="Exists")],
    labels={"app": "run-dataset", "biopulse.ai/workload": "data", "biopulse.ai/tenant": "platform",
            "biopulse.ai/run-dataset": DID},
    security_context=k8s.V1PodSecurityContext(run_as_non_root=True, run_as_user=10001, run_as_group=10001,
                                              seccomp_profile=k8s.V1SeccompProfile(type="RuntimeDefault")),
    container_security_context=k8s.V1SecurityContext(allow_privilege_escalation=False,
                                                     capabilities=k8s.V1Capabilities(drop=["ALL"])),
    volumes=[k8s.V1Volume(name="datasets", persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
                 claim_name="run-datasets")),
             k8s.V1Volume(name="models", persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
                 claim_name="data-models", read_only=True))],
    volume_mounts=[k8s.V1VolumeMount(name="datasets", mount_path="/data/datasets"),
                   k8s.V1VolumeMount(name="models", mount_path="/data/models", read_only=True)],
    get_logs=True,
    log_events_on_failure=True,
    do_xcom_push=False,
    on_finish_action="delete_pod",
    startup_timeout_seconds=900,
    retries=0,                                   # 处理是确定的：失败了重试也一样，原因写回页面，由用户改了再提交
)


def _reason(ti, exc) -> str:
    """处理 Pod 的最后几行输出比 Airflow 的异常更能说明问题"""
    path = Path(airflow_conf.get("logging", "base_log_folder")) / (
        f"dag_id={ti.dag_id}/run_id={ti.run_id}/task_id={ti.task_id}/attempt={ti.try_number}.log")
    try:
        found = T.pod_error(path.read_text(errors="replace")[-200_000:])
    except OSError:
        found = ""
    return found or f"{ti.task_id} 失败：{exc}"


def _on_failure(context):
    T.call("run_dataset_failed", dataset_id=context["dag_run"].conf["dataset_id"],
           reason=_reason(context["ti"], context.get("exception")))


with DAG(
    dag_id="prepare_run_dataset",
    description="代码运行数据集：校验 → 下载 / 解压 → 清洗、去重、切分 → 入库",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=2,
    default_args={"owner": "data-platform", "on_failure_callback": _on_failure},
    tags=["biopulse", "data", "code-run"],
    doc_md=__doc__,
) as dag:
    plan = PythonOperator(task_id="plan", python_callable=lambda **c: T.call(
        "run_dataset_plan", dataset_id=c["dag_run"].conf["dataset_id"]))
    process = KubernetesPodOperator(
        task_id="process", name="run-dataset", arguments=[SRC, "prepare"],     # Pod 名不能用模板，ID 在标签里
        env_vars={**ENV, **HF_ENV, "RD_CONF": "{{ ti.xcom_pull(task_ids='plan') | tojson }}"},
        env_from=[k8s.V1EnvFromSource(secret_ref=k8s.V1SecretEnvSource(name="hf-token", optional=True))],
        dnspolicy="None", dns_config=DNS,                                     # 下载 HuggingFace 要解析外网域名
        container_resources=k8s.V1ResourceRequirements(requests={"cpu": "1", "memory": "2Gi"},
                                                       limits={"cpu": "4", "memory": "12Gi"}),
        execution_timeout=timedelta(hours=24), **POD)
    register = PythonOperator(task_id="register", python_callable=lambda **c: T.call(
        "run_dataset_register", dataset_id=c["dag_run"].conf["dataset_id"]))
    plan >> process >> register

with DAG(
    dag_id="delete_run_dataset",
    description="删除代码运行数据集在 17 号机上的文件",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    default_args={"owner": "data-platform"},
    tags=["biopulse", "data", "code-run"],
) as dag_delete:
    KubernetesPodOperator(task_id="delete", name="run-dataset-delete", arguments=[SRC, "delete", DID], env_vars=ENV,
                          container_resources=k8s.V1ResourceRequirements(
                              requests={"cpu": "100m", "memory": "128Mi"}, limits={"cpu": "1", "memory": "512Mi"}),
                          execution_timeout=timedelta(hours=2), **POD)

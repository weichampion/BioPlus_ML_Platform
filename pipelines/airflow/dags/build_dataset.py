"""build_dataset —— Spark 构建数据集版本（SPEC §7.3 / ADR-01）。

spark_build（spark-submit pipelines/spark/jobs/build_dataset.py）→ verify_dataset → [可选] 触发 train_to_serve

- 触发：ocsr-api `POST /v1/datasets`（dag_run_id = "ds-{version}"，幂等）或 Airflow UI；
- Spark 作业硬门禁失败时退出码 1 → spark_build 失败，不发布（FR-DATA-13）；
- 百万级 fan-out 在 Spark 内完成，Airflow 只管阶段（FR-DATA-07）。

连接 / 环境（Airflow Variables 或环境变量）：
- `BIOPULSE_SPARK_CONN`（默认 spark_default）：local[*] / spark://… / k8s://…
- `BIOPULSE_SPARK_IMAGE`：K8s 模式下 executor 镜像（deploy/docker/Dockerfile.spark）
- `ICEBERG_CATALOG` + spark.sql.catalog.* 配置：写 Iceberg 并打 tag（可选）
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator
from biopulse_pipelines import airflow_tasks as T
from biopulse_pipelines.dataset.engine import SPARK_CONF

APP_ROOT = os.environ.get("BIOPULSE_APP_ROOT", "/opt/biopulse")
SPARK_ENV = {k: os.environ.get(k, "") for k in (
    "PG_DSN", "OBJECT_STORE", "OBJECT_STORE_ROOT", "MINIO_ENDPOINT", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY",
    "TASKSPEC_DIR", "ICEBERG_CATALOG", "S3_BUCKET_PREFIX", "INTERNAL_TOKEN", "GIT_SHA", "IMAGE_DIGEST")}

spark_conf = dict(SPARK_CONF)
if os.environ.get("BIOPULSE_SPARK_IMAGE"):
    spark_conf["spark.kubernetes.container.image"] = os.environ["BIOPULSE_SPARK_IMAGE"]
    spark_conf["spark.kubernetes.namespace"] = "bp-data"
if os.environ.get("BIOPULSE_PYTHON"):      # 平台代码在独立 venv（见 airflow_tasks 说明）
    spark_conf["spark.pyspark.python"] = spark_conf["spark.pyspark.driver.python"] = os.environ["BIOPULSE_PYTHON"]
if os.environ.get("BIOPULSE_SPARK_DRIVER_MEMORY"):      # local[*]：executor 就在 driver 进程内
    spark_conf["spark.driver.memory"] = os.environ["BIOPULSE_SPARK_DRIVER_MEMORY"]
for k, v in SPARK_ENV.items():       # executor 端也需要对象存储 / TaskSpec 配置
    if v:
        spark_conf[f"spark.executorEnv.{k}"] = v


def verify(**ctx):
    p = ctx["params"]
    return T.call("verify_task_dataset", task=p["task"], version=p["dataset_version"])


def train_conf(**ctx):
    p = ctx["params"]
    return T.call("register_training", task=p["task"], tenant=p["tenant"], dataset_version=p["dataset_version"],
                  config_uri=p["config_uri"] or None)


with DAG(
    dag_id="build_dataset",
    description="Spark 构建数据集（ingest→render→crop→dedupe→split→validate→pack→publish）",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=2,
    render_template_as_native_obj=True,     # trigger 的 conf 以 dict 传递
    params={
        "task": Param("ocsr", type="string"),
        "tenant": Param("team-ocsr", type="string"),
        "dataset_version": Param("ocsr-v0.1", type="string"),
        "sources": Param("s3://bronze/manifests/ocsr.jsonl", type="string"),
        "split_version": Param("v1", type="string"),
        "train_after": Param(False, type="boolean"),
        "config_uri": Param("", type=["null", "string"]),
    },
    default_args={"owner": "data-platform", "retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["biopulse", "data", "spark"],
    doc_md=__doc__,
) as dag:
    spark_build = SparkSubmitOperator(
        task_id="spark_build",
        conn_id=os.environ.get("BIOPULSE_SPARK_CONN", "spark_default"),
        application=f"{APP_ROOT}/pipelines/spark/jobs/build_dataset.py",
        name="biopulse-build-{{ params.task }}-{{ params.dataset_version }}",
        conf=spark_conf,
        env_vars={k: v for k, v in SPARK_ENV.items() if v},
        application_args=[
            "--task", "{{ params.task }}", "--version", "{{ params.dataset_version }}",
            "--sources", "{{ params.sources }}", "--split-version", "{{ params.split_version }}",
            "--engine", "spark",
        ],
        execution_timeout=timedelta(hours=6),
    )
    verify_dataset = PythonOperator(task_id="verify_dataset", python_callable=verify)
    should_train = ShortCircuitOperator(task_id="should_train",
                                        python_callable=lambda **c: bool(c["params"]["train_after"]))
    make_conf = PythonOperator(task_id="train_conf", python_callable=train_conf)
    trigger_train = TriggerDagRunOperator(
        task_id="trigger_train_to_serve",
        trigger_dag_id="train_to_serve",
        trigger_run_id="{{ ti.xcom_pull(task_ids='train_conf')['training_job_id'] }}",
        conf="{{ ti.xcom_pull(task_ids='train_conf') }}",
        reset_dag_run=False,
        wait_for_completion=False,
    )
    spark_build >> verify_dataset >> should_train >> make_conf >> trigger_train

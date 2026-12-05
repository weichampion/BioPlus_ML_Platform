"""Airflow DAG 用到的 Python 逻辑（不 import airflow，可单测）。

DAG 文件只负责声明算子与依赖；业务逻辑都在这里：
- verify_dataset：Spark 作业结束后确认数据集已发布且门禁通过、报告绑定 manifest（FR-DATA-13/14）；
- update_training_job：DAG 成功/失败回调写回 training_jobs 状态（API 读状态的权威来源之一）；
- request_release：训练 DAG 最后一步 POST /v1/releases（SPEC §9.3 P0，training_run_id 幂等，FR-REL-12）；
- training_conf：把 dag_run.conf 与默认参数合并成训练配置。
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.db import make_engine, utcnow
from biopulse_core.schema import training_jobs
from sqlalchemy import update

TRAIN_DEFAULTS = {
    "task": "ocsr", "tenant": "team-ocsr", "namespace": "bp-training-ocsr", "training_job_id": "",
    "dataset_version": "", "config_uri": "", "semantic_version": "0.1.0", "git_sha": "HEAD",
    "priority": "training-full", "auto_release": True, "dry_run": False,
}


class TaskFailed(RuntimeError):
    """在 DAG 中抛出即令 task 失败（并按 retries 重试）。"""


def training_conf(conf: dict | None) -> dict:
    out = {**TRAIN_DEFAULTS, **{k: v for k, v in (conf or {}).items() if v is not None}}
    for required in ("task", "dataset_version", "config_uri"):
        if not out.get(required):
            raise TaskFailed(f"dag_run.conf missing {required}")
    return out


def k8s_run_id(run_id: str) -> str:
    """dag run id → 合法的 K8s label / 目录名。"""
    safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in run_id)
    return safe[:63].strip("-_.") or "run"


def verify_dataset(task_type: str, version: str, pg_dsn: str | None = None) -> dict:
    catalog = DatasetCatalog(make_engine(pg_dsn or os.environ["PG_DSN"]))
    row = catalog.get(task_type, version)
    if row is None:
        raise TaskFailed(f"dataset {task_type}/{version} was not published (hard gate failed or job crashed)")
    report = row.get("gate_report") or {}
    if not report.get("passed") or report.get("manifest_sha256") != row["manifest_sha256"]:
        raise TaskFailed("dataset gate report missing/failed/not bound to manifest")
    return {"dataset_id": row["dataset_id"], "manifest_sha256": row["manifest_sha256"],
            "counts": (row.get("stats_json") or {}).get("counts", {})}


def update_training_job(training_job_id: str | None, status: str, pg_dsn: str | None = None,
                        **extra: Any) -> bool:
    if not training_job_id:
        return False
    values = {"status": status, **extra}
    if status in ("succeeded", "failed", "canceled"):
        values["finished_at"] = utcnow()
    with make_engine(pg_dsn or os.environ["PG_DSN"]).begin() as conn:
        res = conn.execute(update(training_jobs).where(training_jobs.c.training_job_id == training_job_id)
                           .values(**values))
    return res.rowcount == 1


def parse_xcom(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        return json.loads(value)
    return {}


def request_release(conf: dict, run_id: str, train_out: dict, export_out: dict, *,
                    controller_url: str | None = None, token: str | None = None,
                    client: httpx.Client | None = None) -> dict:
    body = {
        "training_run_id": run_id,
        "task": conf["task"],
        "semantic_version": conf["semantic_version"],
        "mlflow_run_id": train_out.get("mlflow_run_id") or run_id,
        "dataset_version": conf["dataset_version"],
        "git_sha": conf.get("git_sha", "HEAD"),
        "source_uri": export_out["source_uri"],
        "dry_run": bool(conf.get("dry_run")),
    }
    client = client or httpx.Client(timeout=30)
    url = (controller_url or os.environ.get("RELEASE_CONTROLLER_URL", "http://release-controller:8090")).rstrip("/")
    r = client.post(f"{url}/v1/releases", json=body, headers={
        "X-Internal-Token": token or os.environ["INTERNAL_TOKEN"], "X-Actor": f"airflow:{run_id}"})
    if r.status_code >= 400:
        raise TaskFailed(f"release request failed {r.status_code}: {r.text[:300]}")
    return r.json()

"""Airflow DAG 用到的 Python 逻辑（不 import airflow，可单测）。

DAG 文件只负责声明算子与依赖；业务逻辑都在这里：
- verify_dataset：Spark 作业结束后确认数据集已发布且门禁通过、报告绑定 manifest（FR-DATA-13/14）；
- update_training_job：DAG 成功/失败回调写回 training_jobs 状态（API 读状态的权威来源之一）；
- request_release：训练 DAG 最后一步 POST /v1/releases（SPEC §9.3 P0，training_run_id 幂等，FR-REL-12）；
- register_training：数据集发布后登记训练任务（与 POST /v1/training-jobs 同一张表，页面可见），返回 DAG conf；
- training_conf：把 dag_run.conf 与默认参数合并成训练配置。

依赖隔离：Airflow 2.x 锁定 SQLAlchemy 1.4，平台代码需要 2.x，不能装在同一环境。镜像里平台代码在独立 venv，
DAG 通过 `call()` 以子进程执行本模块（BIOPULSE_PYTHON 指向该 venv 的解释器）；因此顶层只能 import 标准库和 httpx。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import httpx

TRAIN_DEFAULTS = {
    "task": "ocsr", "tenant": "team-ocsr", "namespace": "bp-training-ocsr", "training_job_id": "",
    "dataset_version": "", "config_uri": "", "semantic_version": "0.1.0", "git_sha": "HEAD",
    "priority": "training-full", "auto_release": True, "dry_run": False,
}


class TaskFailed(RuntimeError):
    """在 DAG 中抛出即令 task 失败（并按 retries 重试）。"""


def _db(pg_dsn: str | None = None):
    from biopulse_core.db import make_engine  # noqa: PLC0415

    return make_engine(pg_dsn or os.environ["PG_DSN"])


def call(fn: str, **kwargs: Any) -> Any:
    """DAG 侧入口：配置了 BIOPULSE_PYTHON 时在平台 venv 的子进程里执行，否则进程内直接调用。"""
    py = os.environ.get("BIOPULSE_PYTHON")
    if not py:
        return globals()[fn](**kwargs)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([py, "-m", "biopulse_pipelines.airflow_tasks", fn, json.dumps(kwargs)],  # noqa: S603
                       capture_output=True, text=True, env=env, timeout=600)
    if r.returncode != 0:
        raise TaskFailed(f"{fn} failed ({r.returncode}): {(r.stderr or r.stdout)[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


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


def _spec(task: str, db):
    from biopulse_tasks.repo import TaskSpecRepository  # noqa: PLC0415

    return TaskSpecRepository(db, os.environ.get("TASKSPEC_DIR")).get_versioned(task)


def verify_task_dataset(task: str, version: str, pg_dsn: str | None = None) -> dict:
    return verify_dataset(_spec(task, _db(pg_dsn))[0].task_type.value, version, pg_dsn)


def _next_version(db, model: str) -> str:
    """该模型历史发布的最大版本 patch + 1；没有发布过则 0.1.0。"""
    from biopulse_core.schema import releases  # noqa: PLC0415
    from sqlalchemy import select  # noqa: PLC0415

    with db.connect() as conn:
        found = [tuple(int(x) for x in v.split("-")[0].split("."))
                 for (v,) in conn.execute(select(releases.c.semantic_version).where(releases.c.model == model))]
    if not found:
        return "0.1.0"
    major, minor, patch = max(found)
    return f"{major}.{minor}.{patch + 1}"


def register_training(task: str, tenant: str, dataset_version: str, config_uri: str | None = None,
                      priority: str = "training-full", auto_release: bool = True,
                      requested_by: str = "airflow:build_dataset", pg_dsn: str | None = None) -> dict:
    """build_dataset(train_after) → 训练任务。以数据集版本幂等：Airflow 重试不会产生第二个训练任务。"""
    import uuid  # noqa: PLC0415

    from biopulse_core.schema import training_jobs  # noqa: PLC0415
    from sqlalchemy import insert, select  # noqa: PLC0415

    db = _db(pg_dsn)
    spec, spec_version = _spec(task, db)
    if not config_uri:
        default = next((t for t in (spec.training.templates if spec.training else []) if t.default), None)
        if default is None:
            raise TaskFailed(f"task {task} has no default training template; pass config_uri")
        config_uri = default.config_uri
    idem = f"dataset:{spec.task_type.value}/{dataset_version}"
    t = training_jobs
    with db.begin() as conn:
        tj_id = conn.execute(select(t.c.training_job_id).where(
            t.c.tenant == tenant, t.c.idempotency_key == idem)).scalar()
        if tj_id is None:
            tj_id = f"tj-{uuid.uuid4().hex[:24]}"
            conn.execute(insert(t).values(
                training_job_id=tj_id, tenant=tenant, task_type=spec.task_type.value, task_name=spec.name,
                task_spec_version=spec_version, dataset_version=dataset_version, config_uri=config_uri,
                priority=priority, auto_release=auto_release, status="queued", requested_by=requested_by,
                idempotency_key=idem, orchestrator_ref=f"airflow:train_to_serve/{tj_id}"))
    return {"training_job_id": tj_id, "task": spec.name, "tenant": tenant,
            "namespace": spec.namespace or TRAIN_DEFAULTS["namespace"], "dataset_version": dataset_version,
            "config_uri": config_uri, "semantic_version": _next_version(db, spec.model_key),
            "priority": priority, "auto_release": auto_release}


def verify_dataset(task_type: str, version: str, pg_dsn: str | None = None) -> dict:
    from biopulse_core.datasets import DatasetCatalog  # noqa: PLC0415

    catalog = DatasetCatalog(_db(pg_dsn))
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
    from biopulse_core.db import utcnow  # noqa: PLC0415
    from biopulse_core.schema import training_jobs  # noqa: PLC0415
    from sqlalchemy import update  # noqa: PLC0415

    values = {"status": status, **extra}
    if status in ("succeeded", "failed", "canceled"):
        values["finished_at"] = utcnow()
    with _db(pg_dsn).begin() as conn:
        res = conn.execute(update(training_jobs).where(training_jobs.c.training_job_id == training_job_id)
                           .values(**values))
    return res.rowcount == 1


def _store():
    from biopulse_core.config import Settings  # noqa: PLC0415
    from biopulse_core.storage import make_object_store  # noqa: PLC0415

    return make_object_store(Settings.from_env("airflow"))


def run_dataset_plan(dataset_id: str) -> dict:
    """prepare_run_dataset 第一步（C-39）：分片齐全 → 处理 Pod 的配置"""
    from biopulse_core import run_datasets as RD  # noqa: PLC0415

    try:
        return RD.plan(_db(), _store(), dataset_id)
    except (LookupError, RuntimeError) as exc:
        RD.fail(_db(), dataset_id, str(exc))
        raise TaskFailed(str(exc)) from exc


def run_dataset_register(dataset_id: str) -> dict:
    from biopulse_core import run_datasets as RD  # noqa: PLC0415

    return RD.register(_db(), _store(), dataset_id)


def run_dataset_failed(dataset_id: str, reason: str) -> bool:
    from biopulse_core import run_datasets as RD  # noqa: PLC0415

    return RD.fail(_db(), dataset_id, reason)


def pod_error(log_text: str) -> str:
    """从 KubernetesPodOperator 的任务日志里取处理 Pod 最后几行输出，作为失败原因"""
    lines = [ln.split("[base] ", 1)[1].strip() for ln in log_text.splitlines() if "[base] " in ln]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines[-3:]) if lines else ""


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


def main(argv: list[str]) -> int:
    fn, kwargs = argv[0], json.loads(argv[1]) if len(argv) > 1 else {}
    if fn not in ("verify_task_dataset", "register_training", "update_training_job",
                  "run_dataset_plan", "run_dataset_register", "run_dataset_failed"):
        raise SystemExit(f"unknown function {fn}")
    try:
        print(json.dumps(globals()[fn](**kwargs), ensure_ascii=False, default=str))
    except TaskFailed as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""数据集（SPEC §4.1 /datasets、§7.5 版本与血缘）。

- GET  /v1/datasets                       版本列表（门禁结果、计数）
- GET  /v1/datasets/{version}             详情：manifest 元数据 + 门禁报告
- GET  /v1/datasets/{version}/items       样本浏览（FR-DATA-11：item → 来源文档）
- GET  /v1/datasets/{version}/lineage     被哪些训练 / 发布使用（FR-DATA-12）
- POST /v1/datasets                       触发 Airflow `build_dataset`（Spark），dag_run_id = 版本号（幂等）
"""

from __future__ import annotations

import datetime as dt

from biopulse_core.audit import write_audit
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.errors import ApiError
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from ..airflow import AirflowError
from ..auth import Principal, require
from ..deps import get_state, principal
from ..feedback_export import export_feedback
from ..state import AppState

router = APIRouter(tags=["datasets"])
VIEWERS = ("ml-engineer", "admin", "sre", "annotator")
BUILD_DAG = "build_dataset"


def _iso(d: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in d.items()}


def _view(row: dict, full: bool = False) -> dict:
    gate = row.get("gate_report") or {}
    out = {"dataset_id": row["dataset_id"], "version": row["version"], "task_type": row["task_type"],
           "task_spec": row["task_spec"], "iceberg_snapshot": row["iceberg_snapshot"],
           "split_version": row["split_version"], "manifest_uri": row["manifest_uri"],
           "manifest_sha256": row["manifest_sha256"], "counts": (row.get("stats_json") or {}).get("counts", {}),
           "gate_passed": bool(gate.get("passed")), "soft_warnings": len(gate.get("soft_warnings", [])),
           "created_at": row["created_at"].isoformat() if row.get("created_at") else None}
    if full:
        out["gate_report"] = gate
        out["stats"] = row.get("stats_json")
    return out


def _get(st: AppState, version: str) -> dict:
    row = DatasetCatalog(st.engine).find(version)
    if row is None:
        raise ApiError("not_found", "dataset version not found")
    return row


@router.get("/v1/datasets")
def list_datasets(task_type: str | None = None, limit: int = Query(50, ge=1, le=200),
                  p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *VIEWERS)
    return {"items": [_view(r) for r in DatasetCatalog(st.engine).list(task_type, limit)]}


@router.get("/v1/datasets/{version}")
def get_dataset(version: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *VIEWERS)
    return _view(_get(st, version), full=True)


@router.get("/v1/datasets/{version}/items")
def dataset_items(version: str, split: str | None = None, limit: int = Query(50, ge=1, le=500),
                  cursor: str | None = None, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *VIEWERS)
    row = _get(st, version)
    rows = DatasetCatalog(st.engine).items(row["dataset_id"], split, limit, cursor)
    return {"items": [_iso(r) for r in rows], "next_cursor": rows[-1]["item_id"] if len(rows) == limit else None}


@router.get("/v1/datasets/{version}/lineage")
def dataset_lineage(version: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *VIEWERS)
    _get(st, version)
    return DatasetCatalog(st.engine).lineage(version)


class BuildBody(BaseModel):
    task: str
    version: str = Field(pattern=r"^[a-z0-9][a-z0-9.\-]{1,62}$")
    sources: str = Field(description="源清单 JSONL（s3:// 或集群可达路径）")
    split_version: str = "v1"
    include_feedback: bool = Field(default=False,
                                   description="并入本租户该任务已复核（接受 / 修正）的样本，人工标签优先")
    train_after: bool = False
    config_uri: str | None = Field(default=None, description="train_after=true 时用于训练的配置")


@router.post("/v1/datasets", status_code=202)
def build_dataset(body: BuildBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, "ml-engineer", "admin")
    try:
        spec = st.specs.get(body.task)
    except KeyError as exc:
        raise ApiError("not_found", f"unknown task {body.task}") from exc
    if DatasetCatalog(st.engine).get(spec.task_type.value, body.version):
        raise ApiError("conflict", "dataset version already published (versions are immutable)")
    if st.airflow is None:
        raise ApiError("dependency_unavailable", "orchestrator (Airflow) is not configured", retry_after=60)
    sources, reviewed = body.sources, 0
    if body.include_feedback:
        uri, reviewed = export_feedback(st.engine, st.store, tenant=p.tenant, spec=spec, version=body.version)
        if not reviewed:
            raise ApiError("invalid_request", "no reviewed items for this task yet")
        sources = f"{body.sources},{uri}"
    conf = {"task": spec.name, "dataset_version": body.version, "sources": sources,
            "split_version": body.split_version, "train_after": body.train_after, "config_uri": body.config_uri,
            "tenant": p.tenant}
    try:
        run = st.airflow.trigger(BUILD_DAG, f"ds-{body.version}", conf)
    except AirflowError as exc:
        raise ApiError("dependency_unavailable", "failed to trigger dataset build", retry_after=30,
                       details={"error": str(exc)[:200]}) from exc
    with st.engine.begin() as conn:
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="dataset.build", resource=body.version, detail=conf)
    return {"dag_id": BUILD_DAG, "dag_run_id": run.get("dag_run_id"), "state": run.get("state"), "conf": conf,
            "feedback_items": reviewed}

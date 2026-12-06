"""排队、加急审批、资源使用状况（SPEC §17.7 C-20 / C-21 / C-22）。

用户：
- GET  /v1/queue                         本租户排队概况（运行 / 排队 / 上限 / 每个排队任务的位置）
- POST /v1/preemptions                   对自己的任务申请加急（需说明理由）
- GET  /v1/preemptions                   我的申请（管理员 / SRE 看全部）
- POST /v1/preemptions/{id}/cancel       撤回未审批的申请
管理员 / SRE：
- GET  /v1/preemptions/{id}/assessment   审批前评估：资源是否不足、会暂停谁
- POST /v1/preemptions/{id}/approve      批准（资源不足时才暂停低优任务）；申请人不能审批自己的申请
- POST /v1/preemptions/{id}/reject
- GET  /v1/admin/resources               GPU（DCGM 使用 + K8s/HAMi 分配）、GPU Lease、调度队列、在线并发、待审批数
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections import Counter
from typing import Literal

from biopulse_core.db import utcnow
from biopulse_core.errors import ApiError
from biopulse_core.preemption import PreemptionError
from biopulse_core.resources import collect
from biopulse_core.schema import jobs, preemption_requests, training_jobs
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from ..auth import Principal, require
from ..deps import get_state, principal
from ..state import AppState

router = APIRouter(tags=["scheduling"])
APPROVERS = ("admin", "sre")
_ERR = {"not_found": "not_found", "conflict": "conflict", "invalid_request": "invalid_request"}
_gpu_cache: dict = {"at": 0.0, "data": None}
_gpu_lock = threading.Lock()


def _raise(exc: PreemptionError):
    raise ApiError(_ERR.get(exc.code, "invalid_request"), str(exc)) from exc


def _iso(v):
    return v.isoformat() if isinstance(v, dt.datetime) else v


# ----------------------------------------------------------------------------- 用户：排队概况
@router.get("/v1/queue")
def my_queue(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    q = st.quota.quota(p.tenant)
    with st.engine.connect() as conn:
        mine = [dict(r) for r in conn.execute(
            select(jobs.c.job_id, jobs.c.status, jobs.c.priority, jobs.c.task_name, jobs.c.created_at,
                   jobs.c.paused_count, jobs.c.pages_done, jobs.c.pages_total)
            .where(jobs.c.tenant == p.tenant, jobs.c.status.in_(["queued", "running"]))
            .order_by(jobs.c.created_at)).mappings()]
        tj = [dict(r) for r in conn.execute(
            select(training_jobs.c.training_job_id, training_jobs.c.status, training_jobs.c.task_name)
            .where(training_jobs.c.tenant == p.tenant, training_jobs.c.status.in_(["queued", "running"]))).mappings()]
    snap = st.scheduler.snapshot()
    for j in mine:
        j["created_at"] = _iso(j["created_at"])
        if j["status"] == "queued":
            j["queue"] = st.scheduler.queue_position(j["job_id"])
    leases = st.leases.status()
    for t in tj:   # 训练任务：是否在等 GPU、排第几
        for lease in leases:
            ids = [w["job_id"] for w in lease["waiters"]]
            if t["training_job_id"] in ids:
                t["waiting_gpu"] = {"gpu_id": lease["gpu_id"], "position": ids.index(t["training_job_id"]) + 1,
                                    "holder": lease["job_id"]}
            elif lease["job_id"] == t["training_job_id"]:
                t["holding_gpu"] = lease["gpu_id"]
    return {"tenant": p.tenant, "limits": {"max_concurrent_jobs": q.max_concurrent_jobs,
                                           "max_queued_jobs": q.max_queued_jobs},
            "cluster": {"capacity": snap["capacity"], "running": snap["running"], "queued": snap["queued"]},
            "jobs": mine, "training_jobs": tj}


# ----------------------------------------------------------------------------- 加急申请
class PreemptionBody(BaseModel):
    target_kind: Literal["job", "training_job"]
    target_id: str
    reason: str = Field(min_length=4, max_length=1000)


class DecisionBody(BaseModel):
    note: str = Field("", max_length=1000)


@router.post("/v1/preemptions", status_code=201)
def request_preemption(body: PreemptionBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    if body.target_kind == "training_job":
        require(p, "ml-engineer", "admin")
    try:
        return st.preemptions.request(tenant=p.tenant, requester=p.sub, target_kind=body.target_kind,
                                      target_id=body.target_id, reason=body.reason)
    except PreemptionError as exc:
        _raise(exc)


@router.get("/v1/preemptions")
def list_preemptions(status: str | None = None, limit: int = Query(100, ge=1, le=500),
                     p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    tenant = None if p.has(*APPROVERS) else p.tenant
    return {"items": st.preemptions.list(status=status, tenant=tenant, limit=limit)}


@router.get("/v1/preemptions/{request_id}/assessment")
def assess_preemption(request_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *APPROVERS)
    try:
        return {"request": st.preemptions.get(request_id), "assessment": st.preemptions.assess(request_id)}
    except PreemptionError as exc:
        _raise(exc)


@router.post("/v1/preemptions/{request_id}/approve")
def approve_preemption(request_id: str, body: DecisionBody | None = None, p: Principal = Depends(principal),
                       st: AppState = Depends(get_state)):
    require(p, *APPROVERS)
    try:
        req = st.preemptions.get(request_id)
        if req["requested_by"] == p.sub:                       # 职责分离：不能审批自己的申请
            raise ApiError("forbidden", "requester cannot approve their own request")
        return st.preemptions.approve(request_id, p.sub, body.note if body else "")
    except PreemptionError as exc:
        _raise(exc)


@router.post("/v1/preemptions/{request_id}/reject")
def reject_preemption(request_id: str, body: DecisionBody | None = None, p: Principal = Depends(principal),
                      st: AppState = Depends(get_state)):
    require(p, *APPROVERS)
    try:
        return st.preemptions.reject(request_id, p.sub, body.note if body else "")
    except PreemptionError as exc:
        _raise(exc)


@router.post("/v1/preemptions/{request_id}/cancel")
def cancel_preemption(request_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    try:
        return st.preemptions.cancel(request_id, p.tenant, p.sub)
    except PreemptionError as exc:
        _raise(exc)


# ----------------------------------------------------------------------------- 管理端：资源使用状况
def _gpus(st: AppState, ttl_s: float = 10.0) -> dict:
    with _gpu_lock:
        if _gpu_cache["data"] is not None and time.monotonic() - _gpu_cache["at"] < ttl_s \
                and _gpu_cache.get("sources") is st.gpu_sources:
            return _gpu_cache["data"]
    data = collect(st.gpu_sources)
    with _gpu_lock:
        _gpu_cache.update(at=time.monotonic(), data=data, sources=st.gpu_sources)
    return data


@router.get("/v1/admin/resources")
def resources(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *APPROVERS)
    with st.engine.connect() as conn:
        tj = dict(conn.execute(select(training_jobs.c.status, func.count()).group_by(training_jobs.c.status)).all())
        pending = conn.execute(select(func.count()).where(preemption_requests.c.status == "pending")).scalar()
        since = utcnow() - dt.timedelta(hours=24)
        finished = [dict(r) for r in conn.execute(
            select(jobs.c.created_at, jobs.c.started_at, jobs.c.finished_at, jobs.c.status)
            .where(jobs.c.finished_at.isnot(None), jobs.c.finished_at >= since)).mappings()]
    waits = sorted((r["started_at"] - r["created_at"]).total_seconds() for r in finished
                   if r["started_at"] and r["created_at"])
    leases = []
    for lease in st.leases.status():
        leases.append({k: _iso(v) for k, v in lease.items() if k != "waiters"} |
                      {"waiters": [{k: _iso(v) for k, v in w.items()} for w in lease["waiters"]]})
    orch = st.orchestrator
    return {
        "as_of": utcnow().isoformat(),
        "gpu": _gpus(st),
        "leases": leases,
        "scheduler": st.scheduler.snapshot(),
        "jobs_24h": {"finished": len(finished), "by_status": dict(Counter(r["status"] for r in finished)),
                     "wait_p50_s": round(waits[len(waits) // 2], 1) if waits else None,
                     "wait_p95_s": round(waits[int(len(waits) * 0.95) - 1], 1) if len(waits) >= 20 else None},
        "training_jobs": tj,
        "inference": {"inflight": dict(orch.inflight), "limits": dict(orch.limits),
                      "note": "当前 API 实例的在途请求；集群级请看 Prometheus ocsr_inflight_requests"},
        "preemptions": {"pending": int(pending or 0)},
    }

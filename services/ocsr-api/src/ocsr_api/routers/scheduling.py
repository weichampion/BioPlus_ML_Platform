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
- GET  /v1/admin/overview                平台总览（C-23）：推理 SLO、在线服务、告警
"""

from __future__ import annotations

import datetime as dt
import math
import threading
import time
from collections import Counter
from typing import Literal

from biopulse_core.db import utcnow
from biopulse_core.errors import ApiError
from biopulse_core.preemption import PreemptionError
from biopulse_core.resources import collect, collect_cluster
from biopulse_core.schema import jobs, preemption_requests, releases, training_jobs
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from ..auth import Principal, require
from ..deps import get_state, principal
from ..slo import collect_slo
from ..state import AppState
from .code_runs import active_workloads

router = APIRouter(tags=["scheduling"])
APPROVERS = ("admin", "sre")
_ERR = {"not_found": "not_found", "conflict": "conflict", "invalid_request": "invalid_request"}
_gpu_cache: dict = {"at": 0.0, "data": None}
_gpu_lock = threading.Lock()
_cluster_cache: dict = {"at": 0.0, "data": None}
_cluster_lock = threading.Lock()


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
    queued_ids = [j["job_id"] for j in mine if j["status"] == "queued"]
    positions = st.scheduler.queue_positions(queued_ids) if queued_ids else {}
    for j in mine:
        j["created_at"] = _iso(j["created_at"])
        if j["status"] == "queued":
            j["queue"] = positions.get(j["job_id"])
    leases = st.leases.status()
    for t in tj:   # 训练任务：是否在等 GPU、排第几
        for lease in leases:
            ids = [w["job_id"] for w in lease["waiters"]]
            if t["training_job_id"] in ids:
                t["waiting_gpu"] = {"gpu_id": lease["gpu_id"], "position": ids.index(t["training_job_id"]) + 1,
                                    "holder": lease["job_id"]}
            elif lease["job_id"] == t["training_job_id"]:
                t["holding_gpu"] = lease["gpu_id"]
    run_s = _median_run_s(st)
    for j in mine:
        if j.get("queue") and j["queue"].get("position"):
            j["queue"]["eta_s"] = _eta(j["queue"]["position"], snap["capacity"], run_s)
    tenant_running = sum(1 for j in mine if j["status"] == "running")
    free_now = snap["running"] < snap["capacity"] and tenant_running < q.max_concurrent_jobs
    now = utcnow()
    gh = st.leases.gpu_hours(now.replace(day=1, hour=0, minute=0, second=0, microsecond=0), now).get(p.tenant, 0.0)
    return {"tenant": p.tenant, "limits": {"max_concurrent_jobs": q.max_concurrent_jobs,
                                           "max_queued_jobs": q.max_queued_jobs},
            "cluster": {"capacity": snap["capacity"], "running": snap["running"], "queued": snap["queued"]},
            # 新提交的预估（C-23）：给工作台「预计开始」用；按近 24h 任务运行时长中位数粗估
            "estimate": {"median_run_s": run_s, "starts_now": free_now,
                         "next_position": None if free_now else snap["queued"] + 1,
                         "next_eta_s": 0 if free_now else _eta(snap["queued"] + 1, snap["capacity"], run_s)},
            "usage": {"gpu_hours_month": round(gh, 3), "gpu_hours_quota": q.gpu_hours_month},
            "jobs": mine, "training_jobs": tj}


DEFAULT_RUN_S = 120.0


def _median_run_s(st: AppState) -> float:
    since = utcnow() - dt.timedelta(hours=24)
    with st.engine.connect() as conn:
        rows = conn.execute(select(jobs.c.started_at, jobs.c.finished_at).where(
            jobs.c.status == "succeeded", jobs.c.finished_at >= since, jobs.c.started_at.isnot(None))
            .order_by(jobs.c.finished_at.desc()).limit(200)).all()
    d = sorted((f - s).total_seconds() for s, f in rows if s and f)
    return round(d[len(d) // 2], 1) if d else DEFAULT_RUN_S


def _eta(position: int, capacity: int, run_s: float) -> float:
    """第 position 位大约要等几轮：每轮 capacity 个槽位各跑完一个任务。"""
    return round(math.ceil(position / max(capacity, 1)) * run_s, 1)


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


def _cluster(st: AppState, ttl_s: float = 10.0) -> dict:
    with _cluster_lock:
        if _cluster_cache["data"] is not None and time.monotonic() - _cluster_cache["at"] < ttl_s \
                and _cluster_cache.get("sources") is st.cluster_sources:
            return _cluster_cache["data"]
    data = collect_cluster(st.cluster_sources)
    with _cluster_lock:
        _cluster_cache.update(at=time.monotonic(), data=data, sources=st.cluster_sources)
    return data


def _workloads(st: AppState) -> list[dict]:
    """正在运行的代码运行 / 在线接口 + 各自 Pod 实际用的 CPU、内存（GPU 的实际使用在 gpu.allocations 里）"""
    items = active_workloads(st)
    usage: dict[str, list] = {}
    for src in st.cluster_sources:
        if hasattr(src, "pod_usage"):
            for pod, u in src.pod_usage("biopulse.ai/code-run").items():
                usage.setdefault(u.pop("value"), []).append({"pod": pod, **u})
    for w in items:
        pods = usage.get(w["id"], [])
        w["pods"] = pods
        w["cpu_used"] = round(sum(u["cpu"] for u in pods), 2) if pods else None
        w["memory_used_mb"] = round(sum(u["memory_mb"] for u in pods)) if pods else None
        w["started_at"] = _iso(w["started_at"])
    return items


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
        "workloads": _workloads(st),
        "cluster": _cluster(st),
        "leases": leases,
        "scheduler": st.scheduler.snapshot(),
        "jobs_24h": {"finished": len(finished), "by_status": dict(Counter(r["status"] for r in finished)),
                     "wait_p50_s": round(waits[len(waits) // 2], 1) if waits else None,
                     "wait_p95_s": round(waits[int(len(waits) * 0.95) - 1], 1) if len(waits) >= 20 else None},
        "training_jobs": tj,
        "inference": {"inflight": dict(orch.inflight), "limits": dict(orch.limits),
                      "queued": dict(getattr(orch, "queued", {})),
                      "queue_limits": dict(getattr(orch, "queue_limits", {})),
                      "stats": dict(getattr(orch, "stats", {})),
                      "backend": dict(getattr(orch.backend, "stats", {})),
                      "note": "当前 API 实例的在途与微批状态；集群级请看 Prometheus ocsr_inflight_requests"},
        "preemptions": {"pending": int(pending or 0)},
    }


# ----------------------------------------------------------------------------- 管理端：平台总览（C-23）
ALERT_ORDER = {"critical": 0, "warning": 1, "info": 2}


def _alerts(st: AppState, slo: dict, gpu: dict, snap: dict, cluster: dict | None = None) -> list[dict]:
    out: list[dict] = []
    t = slo.get("targets", {})
    if slo.get("error_rate") is not None and slo["error_rate"] > t.get("error_rate", 1):
        out.append({"level": "critical", "kind": "slo_error_rate",
                    "message": f"推理错误率 {slo['error_rate'] * 100:.2f}% 超过目标 {t['error_rate'] * 100:.1f}%"})
    if slo.get("p99_ms") is not None and slo["p99_ms"] > t.get("p99_ms", math.inf):
        out.append({"level": "warning", "kind": "slo_p99",
                    "message": f"推理 P99 {slo['p99_ms']:.0f} ms 超过目标 {t['p99_ms']:.0f} ms"})
    if snap["oldest_wait_s"] >= 1800:
        out.append({"level": "critical", "kind": "queue_wait",
                    "message": f"最久的排队任务已等待 {snap['oldest_wait_s'] / 60:.0f} 分钟",
                    "hint": "考虑调高 JOB_MAX_RUNNING 或处理加急申请"})
    elif snap["queued"] > snap["capacity"]:
        out.append({"level": "warning", "kind": "queue_backlog",
                    "message": f"批处理排队 {snap['queued']} 个，超过槽位数 {snap['capacity']}"})
    for d in gpu.get("devices", []):
        if d.get("temp_c") is not None and d["temp_c"] >= 85:
            out.append({"level": "warning", "kind": "gpu_temp",
                        "message": f"{d['node']} GPU{d['index']} 温度 {d['temp_c']:.0f}°C"})
    for e in gpu.get("errors", []):
        out.append({"level": "warning", "kind": "gpu_source", "message": f"GPU 数据源 {e['source']} 不可用"})
    cluster = cluster or {}
    for n in cluster.get("nodes", []):
        if not n.get("ready"):
            out.append({"level": "critical", "kind": "node_not_ready",
                        "message": f"节点 {n.get('name')} 未 Ready"})
    problems = (cluster.get("pods") or {}).get("problems") or []
    if problems:
        worst = problems[0]
        out.append({"level": "warning", "kind": "pod_problem",
                    "message": f"{len(problems)} 个 Pod 异常；例如 {worst['namespace']}/{worst['pod']} "
                               f"({worst['phase']} / {worst['reason']})"})
    for e in cluster.get("errors", []):
        out.append({"level": "warning", "kind": "cluster_source",
                    "message": f"集群数据源 {e['source']} 不可用: {e['error'][:120]}"})
    totals = cluster.get("totals") or {}
    if totals.get("cpu_used") is not None and totals.get("cpu_cores"):
        if totals["cpu_used"] / totals["cpu_cores"] >= 0.9:
            out.append({"level": "warning", "kind": "cpu_pressure",
                        "message": f"集群 CPU 使用率 {totals['cpu_used'] / totals['cpu_cores'] * 100:.0f}%"})
    if totals.get("memory_used") is not None and totals.get("memory_mb"):
        if totals["memory_used"] / totals["memory_mb"] >= 0.9:
            out.append({"level": "warning", "kind": "memory_pressure",
                        "message": f"集群内存使用率 {totals['memory_used'] / totals['memory_mb'] * 100:.0f}%"})
    if slo.get("error"):
        out.append({"level": "warning", "kind": "metrics_source", "message": "Prometheus 不可用，SLO 为本实例数据"})
    now = utcnow()
    gh = st.leases.gpu_hours(now.replace(day=1, hour=0, minute=0, second=0, microsecond=0), now)
    for tenant, used in gh.items():
        budget = st.quota.quota(tenant).gpu_hours_month
        if budget and used >= 0.9 * budget:
            out.append({"level": "info", "kind": "quota_gpu_hours",
                        "message": f"租户 {tenant} 本月 GPU·时已用 {used / budget * 100:.0f}%"})
    with st.engine.connect() as conn:
        failed = conn.execute(select(releases.c.release_id, releases.c.model, releases.c.semantic_version,
                                     releases.c.state).where(
            releases.c.state.in_(["FAILED", "ROLLING_BACK"]),
            releases.c.updated_at >= now - dt.timedelta(hours=24))).mappings().all()
        pending = conn.execute(select(func.count()).where(preemption_requests.c.status == "pending")).scalar() or 0
    for r in failed:
        out.append({"level": "warning", "kind": "release",
                    "message": f"发布 {r['model']} {r['semantic_version']} 处于 {r['state']}"})
    if pending:
        out.append({"level": "info", "kind": "preemption", "message": f"{pending} 个加急申请待审批"})
    return sorted(out, key=lambda a: ALERT_ORDER[a["level"]])


@router.get("/v1/admin/overview")
def overview(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *APPROVERS)
    slo = collect_slo()
    gpu = _gpus(st)
    cluster = _cluster(st)
    snap = st.scheduler.snapshot()
    by_model = {m["model"]: m for m in slo.get("models", [])}
    services = []
    for spec, _ in st.specs.list():
        cfg = st.routes.refresh(spec.model_key)
        m = by_model.get(spec.model_key, {})
        services.append({
            "task": spec.name, "task_type": spec.task_type.value, "model": spec.model_key,
            "stable": cfg.stable.semantic_version if cfg and cfg.stable else None,
            "external": st.orchestrator.external_engine(spec, cfg),
            "canary": cfg.canary.semantic_version if cfg and cfg.canary else None,
            "canary_weight": cfg.canary_weight if cfg else 0,
            "slo": {"p99_ms": spec.slo.p99_ms, "min_rps": spec.slo.min_rps},
            "rps": m.get("rps"), "requests": m.get("requests"), "p99_ms": m.get("p99_ms"),
            "error_rate": m.get("error_rate")})
    return {"as_of": utcnow().isoformat(), "slo": slo, "services": services,
            "alerts": _alerts(st, slo, gpu, snap, cluster)}

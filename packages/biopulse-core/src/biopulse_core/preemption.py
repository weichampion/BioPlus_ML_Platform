"""加急 / 抢占审批（SPEC §17.7 C-21）。

流程：用户对自己的异步任务或训练任务提交加急申请 → 管理员 / SRE 查看评估（资源是否不足、会暂停谁）
→ 批准或驳回 → 批准后执行：

- 异步任务 job：
  资源充足 → 提升为 urgent，下一个空闲槽位立即执行；
  资源不足 → 提升为 urgent，并暂停 1 个更低优先级的运行中任务（页间暂停，进度保留，之后自动恢复）。
- 训练任务 training_job：
  已在排队等卡 → 立即让当前低优持有者 checkpoint 后让出（FR-TEN-11），受 FR-TEN-07 次数限制；
  尚未等卡 → 标记已批准，训练进程申请 GPU Lease 时可抢占（allow_preempt）。

原则：只在资源不足时才暂停他人；暂停的任务不丢进度；所有决定写审计与事件。
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Engine

from .audit import write_audit
from .db import utcnow
from .ids import new_id
from .lease import GpuLeaseManager
from .scheduling import JobScheduler
from .schema import gpu_leases, jobs, preemption_requests, training_jobs

TERMINAL_JOB = {"succeeded", "failed", "canceled"}
TERMINAL_TJ = {"succeeded", "failed", "canceled"}
OPEN = ("pending", "approved")


class PreemptionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code          # not_found / conflict / invalid_request


def _iso(row: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in row.items()}


class PreemptionService:
    def __init__(self, engine: Engine, scheduler: JobScheduler, leases: GpuLeaseManager,
                 publish: Callable[[str, dict], None] = lambda key, payload: None, clock=utcnow) -> None:
        self.engine, self.scheduler, self.leases, self.publish, self.clock = engine, scheduler, leases, publish, clock

    # ------------------------------------------------------------------ 目标
    def _target(self, conn, kind: str, target_id: str, tenant: str | None) -> dict:
        if kind == "job":
            q = select(jobs).where(jobs.c.job_id == target_id)
            if tenant:
                q = q.where(jobs.c.tenant == tenant)
        elif kind == "training_job":
            q = select(training_jobs).where(training_jobs.c.training_job_id == target_id)
            if tenant:
                q = q.where(training_jobs.c.tenant == tenant)
        else:
            raise PreemptionError("invalid_request", f"unknown target_kind {kind}")
        row = conn.execute(q).mappings().first()
        if row is None:
            raise PreemptionError("not_found", f"{kind} {target_id} not found")
        return dict(row)

    # ------------------------------------------------------------------ 申请
    def request(self, *, tenant: str, requester: str, target_kind: str, target_id: str, reason: str) -> dict:
        if not reason or len(reason.strip()) < 4:
            raise PreemptionError("invalid_request", "please describe why this task is urgent")
        with self.engine.begin() as conn:
            target = self._target(conn, target_kind, target_id, tenant)
            if target["status"] in (TERMINAL_JOB if target_kind == "job" else TERMINAL_TJ):
                raise PreemptionError("conflict", f"{target_kind} already {target['status']}")
            if target_kind == "job" and target.get("priority") == "urgent":
                raise PreemptionError("conflict", "job is already urgent")
            dup = conn.execute(select(preemption_requests.c.request_id).where(
                preemption_requests.c.target_kind == target_kind, preemption_requests.c.target_id == target_id,
                preemption_requests.c.status.in_(OPEN))).scalar()
            if dup:
                raise PreemptionError("conflict", f"an open request already exists: {dup}")
            rid = new_id("pre")
            conn.execute(insert(preemption_requests).values(
                request_id=rid, tenant=tenant, target_kind=target_kind, target_id=target_id, reason=reason.strip(),
                status="pending", requested_by=requester))
            write_audit(conn, actor=requester, tenant=tenant, action="preemption.request", resource=rid,
                        detail={"target_kind": target_kind, "target_id": target_id})
        self.publish(rid, {"event": "preemption.requested", "request_id": rid, "tenant": tenant,
                           "target_kind": target_kind, "target_id": target_id})
        return self.get(rid)

    def get(self, request_id: str, tenant: str | None = None) -> dict:
        with self.engine.connect() as conn:
            q = select(preemption_requests).where(preemption_requests.c.request_id == request_id)
            if tenant:
                q = q.where(preemption_requests.c.tenant == tenant)
            row = conn.execute(q).mappings().first()
        if row is None:
            raise PreemptionError("not_found", "preemption request not found")
        return _iso(dict(row))

    def list(self, *, status: str | None = None, tenant: str | None = None, limit: int = 100) -> list[dict]:
        q = select(preemption_requests).order_by(preemption_requests.c.created_at.desc()).limit(limit)
        if status:
            q = q.where(preemption_requests.c.status == status)
        if tenant:
            q = q.where(preemption_requests.c.tenant == tenant)
        with self.engine.connect() as conn:
            return [_iso(dict(r)) for r in conn.execute(q).mappings()]

    def is_approved(self, target_kind: str, target_id: str) -> bool:
        with self.engine.connect() as conn:
            return conn.execute(select(preemption_requests.c.request_id).where(
                preemption_requests.c.target_kind == target_kind, preemption_requests.c.target_id == target_id,
                preemption_requests.c.status.in_(("approved", "executed")))).first() is not None

    # ------------------------------------------------------------------ 评估（审批前给管理员看）
    def assess(self, request_id: str) -> dict:
        req = self.get(request_id)
        with self.engine.connect() as conn:
            target = self._target(conn, req["target_kind"], req["target_id"], None)
        if req["target_kind"] == "job":
            snap = self.scheduler.snapshot()
            shortage = target["status"] == "queued" and snap["running"] >= snap["capacity"]
            victims = self.scheduler.select_victims("urgent") if shortage else []
            pos = self.scheduler.queue_position(target["job_id"])
            return {"target_status": target["status"], "target_priority": target["priority"],
                    "resource_shortage": shortage, "capacity": snap["capacity"], "running": snap["running"],
                    "queued": snap["queued"], "queue_position": pos.get("position") if pos else None,
                    "would_pause": [{k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in v_.items()}
                                    for v_ in victims],
                    "effect": ("暂停 1 个低优任务后立即执行" if victims else
                               "资源不足且没有更低优先级的运行任务：提升为最高优先级排队" if shortage else
                               "资源充足：提升为最高优先级，下一个空闲槽位执行")}
        gpu = self.leases.waiting_gpu(req["target_id"])
        holder = None
        if gpu:
            with self.engine.connect() as conn:
                h = conn.execute(select(gpu_leases).where(gpu_leases.c.gpu_id == gpu)).mappings().first()
                if h:
                    count, last = self.leases.preemption_stats(conn, h["job_id"])
                    holder = {**_iso(dict(h)), "times_preempted": count,
                              "last_preempted_at": last.isoformat() if last else None}
        return {"target_status": target["status"], "waiting_gpu": gpu, "holder": holder,
                "resource_shortage": holder is not None,
                "effect": (f"让 {holder['job_id']}（优先级 {holder['priority']}）checkpoint 后让出 {gpu}"
                           if holder else "训练尚未在排队等卡：批准后，训练进程申请 GPU 时可抢占低优作业")}

    # ------------------------------------------------------------------ 决策
    def _decide(self, request_id: str, status: str, approver: str, note: str, victims=None, assessment=None,
                executed: bool = False) -> None:
        now = self.clock()
        with self.engine.begin() as conn:
            res = conn.execute(update(preemption_requests).where(
                preemption_requests.c.request_id == request_id, preemption_requests.c.status == "pending"
            ).values(status=status, decided_by=approver, decision_note=note, decided_at=now,
                     victims=victims or [], assessment=assessment or {},
                     executed_at=now if executed else None))
            if res.rowcount != 1:
                raise PreemptionError("conflict", "request is no longer pending")
            req = conn.execute(select(preemption_requests).where(
                preemption_requests.c.request_id == request_id)).mappings().first()
            write_audit(conn, actor=approver, tenant=req["tenant"], action=f"preemption.{status}",
                        resource=request_id, detail={"note": note, "victims": victims or []})

    def reject(self, request_id: str, approver: str, note: str = "") -> dict:
        self._decide(request_id, "rejected", approver, note)
        self.publish(request_id, {"event": "preemption.rejected", "request_id": request_id})
        return self.get(request_id)

    def cancel(self, request_id: str, requester_tenant: str, actor: str) -> dict:
        req = self.get(request_id, requester_tenant)
        if req["status"] != "pending":
            raise PreemptionError("conflict", f"request is {req['status']}")
        self._decide(request_id, "cancelled", actor, "cancelled by requester")
        return self.get(request_id)

    def approve(self, request_id: str, approver: str, note: str = "") -> dict:
        req = self.get(request_id)
        if req["status"] != "pending":
            raise PreemptionError("conflict", f"request is {req['status']}")
        assessment = self.assess(request_id)
        victims: list[dict] = []
        executed = False
        if req["target_kind"] == "job":
            self.scheduler.set_priority(req["target_id"], "urgent")
            if assessment["resource_shortage"]:
                picked = self.scheduler.select_victims("urgent")
                reason = f"让位于加急任务 {req['target_id']}（审批 {request_id}）"
                if picked and self.scheduler.request_pause([p["job_id"] for p in picked], reason):
                    victims = [{"kind": "job", "id": p["job_id"], "tenant": p["tenant"], "priority": p["priority"]}
                               for p in picked]
                    executed = True
            else:
                executed = True
        else:
            gpu = assessment.get("waiting_gpu")
            if gpu:
                res = self.leases.preempt_for(gpu, req["target_id"])
                assessment["lease_result"] = {"state": res.state, "detail": res.detail}
                if res.state == "preempting" and res.holder_job and res.holder_job != req["target_id"]:
                    victims = [{"kind": "training_job", "id": res.holder_job, "gpu": gpu}]
                    executed = True
                elif res.state in ("free", "held"):
                    executed = True
        self._decide(request_id, "executed" if executed else "approved", approver, note, victims, assessment,
                     executed=executed)
        self.publish(request_id, {"event": "preemption.approved", "request_id": request_id,
                                  "target_kind": req["target_kind"], "target_id": req["target_id"],
                                  "victims": victims})
        return self.get(request_id)

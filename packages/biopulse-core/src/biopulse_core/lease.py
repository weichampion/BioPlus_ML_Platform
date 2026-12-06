"""GPU Lease：2 卡阶段的工作负载级互斥与抢占（SPEC §11.4，ADR-09）。

为什么不只靠 K8s PriorityClass：Pod 被抢占只能从头再来；Lease 抢占的是"训练作业"，
先通知 → 持有者 checkpoint → 释放，再交给高优作业（FR-TEN-11）。

语义
- FR-TEN-09：全量训练必须先拿 Lease；拿不到进入等待队列（gpu_lease_waiters），按优先级 + FIFO 授予。
- FR-TEN-10：Lease 有 TTL + 心跳；`heartbeat_at + 3×TTL` 仍无心跳视为崩溃，自动释放。
- FR-TEN-11：高优请求把低优 Lease 标记 `preempting`；持有者须在 grace 内 checkpoint 并释放，
  超过 grace 未释放则强制接管。**抢占需管理员审批**（SPEC §17.7 C-21）：`acquire(allow_preempt=True)`
  只在作业持有已审批的加急申请时传入；审批时也可直接 `preempt_for()` 让当前持有者让出。
- FR-TEN-07：同一作业 1h 内最多被抢占 1 次；累计 3 次后变为不可抢占并告警。
- FR-TEN-12：所有授予/释放写入 gpu_lease_history，供计费与审计。
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import and_, delete, func, insert, select, update
from sqlalchemy.engine import Connection, Engine

from .db import as_utc, utcnow
from .schema import gpu_lease_history, gpu_lease_waiters, gpu_leases

log = logging.getLogger(__name__)

MAX_PREEMPTIONS_TOTAL = 3
PREEMPT_COOLDOWN = dt.timedelta(hours=1)


@dataclass(frozen=True)
class LeaseResult:
    state: str                 # acquired | renewed | preempting | busy | queued
    gpu_id: str
    holder_job: str | None = None
    detail: str = ""

    @property
    def granted(self) -> bool:
        return self.state in ("acquired", "renewed")


class GpuLeaseManager:
    def __init__(self, engine: Engine, *, grace_seconds: int = 120,
                 on_alert: Callable[[str, dict], None] | None = None,
                 clock: Callable[[], dt.datetime] = utcnow) -> None:
        self.engine = engine
        self.grace = dt.timedelta(seconds=grace_seconds)
        self.on_alert = on_alert or (lambda name, detail: log.warning("lease alert %s %s", name, detail))
        self.clock = clock

    # ------------------------------------------------------------------ helpers
    def _lock_row(self, conn: Connection, gpu_id: str):
        q = select(gpu_leases).where(gpu_leases.c.gpu_id == gpu_id)
        if conn.dialect.name != "sqlite":
            q = q.with_for_update()
        return conn.execute(q).mappings().first()

    def _expired(self, row, now: dt.datetime) -> bool:
        hb = as_utc(row["heartbeat_at"])
        return hb + dt.timedelta(seconds=3 * int(row["ttl_seconds"])) < now

    def _grant(self, conn: Connection, *, gpu_id, tenant, job_id, priority, ttl, preemptible, now,
               existing: bool) -> None:
        values = dict(tenant=tenant, job_id=job_id, priority=priority, state="held",
                      preemptible=preemptible, ttl_seconds=ttl, acquired_at=now, heartbeat_at=now,
                      preempted_by=None, preempt_deadline=None)
        if existing:
            conn.execute(update(gpu_leases).where(gpu_leases.c.gpu_id == gpu_id).values(**values))
        else:
            conn.execute(insert(gpu_leases).values(gpu_id=gpu_id, **values))
        conn.execute(insert(gpu_lease_history).values(
            gpu_id=gpu_id, tenant=tenant, job_id=job_id, priority=priority, acquired_at=now))
        conn.execute(delete(gpu_lease_waiters).where(and_(
            gpu_lease_waiters.c.gpu_id == gpu_id, gpu_lease_waiters.c.job_id == job_id)))

    def _close_history(self, conn: Connection, gpu_id: str, job_id: str, reason: str, now) -> None:
        last_id = conn.execute(
            select(func.max(gpu_lease_history.c.id)).where(and_(
                gpu_lease_history.c.gpu_id == gpu_id, gpu_lease_history.c.job_id == job_id,
                gpu_lease_history.c.released_at.is_(None)))
        ).scalar()
        if last_id is not None:
            conn.execute(update(gpu_lease_history).where(gpu_lease_history.c.id == last_id).values(
                released_at=now, end_reason=reason, preempted=(reason == "preempted")))

    def _enqueue(self, conn: Connection, gpu_id, job_id, tenant, priority) -> None:
        exists = conn.execute(select(gpu_lease_waiters.c.job_id).where(and_(
            gpu_lease_waiters.c.gpu_id == gpu_id, gpu_lease_waiters.c.job_id == job_id))).first()
        if not exists:
            conn.execute(insert(gpu_lease_waiters).values(
                gpu_id=gpu_id, job_id=job_id, tenant=tenant, priority=priority))

    def _is_next_waiter(self, conn: Connection, gpu_id: str, job_id: str, priority: int) -> bool:
        top = conn.execute(
            select(gpu_lease_waiters.c.job_id, gpu_lease_waiters.c.priority)
            .where(gpu_lease_waiters.c.gpu_id == gpu_id)
            .order_by(gpu_lease_waiters.c.priority.desc(), gpu_lease_waiters.c.enqueued_at)
            .limit(1)
        ).first()
        return top is None or top.job_id == job_id or top.priority < priority

    def preemption_stats(self, conn: Connection, job_id: str) -> tuple[int, dt.datetime | None]:
        row = conn.execute(
            select(func.count(), func.max(gpu_lease_history.c.released_at)).where(and_(
                gpu_lease_history.c.job_id == job_id, gpu_lease_history.c.preempted.is_(True)))
        ).first()
        return int(row[0] or 0), as_utc(row[1])

    # ------------------------------------------------------------------ API
    def acquire(self, gpu_id: str, *, tenant: str, job_id: str, priority: int, ttl: int = 180,
                preemptible: bool = True, allow_preempt: bool = False) -> LeaseResult:
        """allow_preempt：只有持有**已审批**的加急申请时才为 True（SPEC §17.7 C-21）；
        否则高优作业也只排队，不会自动抢占正在训练的作业。"""
        now = self.clock()
        with self.engine.begin() as conn:
            row = self._lock_row(conn, gpu_id)
            args = dict(gpu_id=gpu_id, tenant=tenant, job_id=job_id, priority=priority, ttl=ttl,
                        preemptible=preemptible, now=now)

            if row is None:
                if not self._is_next_waiter(conn, gpu_id, job_id, priority):
                    self._enqueue(conn, gpu_id, job_id, tenant, priority)
                    return LeaseResult("queued", gpu_id, None, "higher-priority waiter ahead")
                self._grant(conn, existing=False, **args)
                return LeaseResult("acquired", gpu_id, job_id)

            if row["job_id"] == job_id:
                conn.execute(update(gpu_leases).where(gpu_leases.c.gpu_id == gpu_id).values(
                    heartbeat_at=now, ttl_seconds=ttl))
                return LeaseResult("renewed", gpu_id, job_id)

            if self._expired(row, now):
                self._close_history(conn, gpu_id, row["job_id"], "expired", now)
                self.on_alert("lease_expired", {"gpu_id": gpu_id, "job_id": row["job_id"]})
                self._grant(conn, existing=True, **args)
                return LeaseResult("acquired", gpu_id, job_id, f"took over expired lease of {row['job_id']}")

            if row["state"] == "preempting":
                deadline = as_utc(row["preempt_deadline"])
                if row["preempted_by"] == job_id and deadline is not None and now > deadline:
                    self._close_history(conn, gpu_id, row["job_id"], "preempted", now)
                    self.on_alert("preempt_grace_exceeded", {"gpu_id": gpu_id, "job_id": row["job_id"]})
                    self._grant(conn, existing=True, **args)
                    return LeaseResult("acquired", gpu_id, job_id, "forced after grace")
                self._enqueue(conn, gpu_id, job_id, tenant, priority)
                return LeaseResult("preempting", gpu_id, row["job_id"], "waiting holder checkpoint")

            if allow_preempt and row["priority"] < priority:
                refused = self._mark_preempting(conn, row, gpu_id, job_id, now)
                if refused is None:
                    self._enqueue(conn, gpu_id, job_id, tenant, priority)
                    return LeaseResult("preempting", gpu_id, row["job_id"], "holder notified")

            self._enqueue(conn, gpu_id, job_id, tenant, priority)
            return LeaseResult("busy", gpu_id, row["job_id"])

    def _mark_preempting(self, conn: Connection, row, gpu_id: str, job_id: str, now) -> str | None:
        """把持有者标记为 preempting。返回 None 表示成功，否则返回拒绝原因（FR-TEN-07）。"""
        if not row["preemptible"]:
            return "holder_not_preemptible"
        count, last = self.preemption_stats(conn, row["job_id"])
        if count >= MAX_PREEMPTIONS_TOTAL:
            conn.execute(update(gpu_leases).where(gpu_leases.c.gpu_id == gpu_id).values(preemptible=False))
            self.on_alert("preemption_limit", {"job_id": row["job_id"], "count": count})
            return "preemption_limit_reached"
        if last is not None and now - last < PREEMPT_COOLDOWN:
            return "preempted_within_last_hour"
        conn.execute(update(gpu_leases).where(gpu_leases.c.gpu_id == gpu_id).values(
            state="preempting", preempted_by=job_id, preempt_deadline=now + self.grace))
        return None

    def preempt_for(self, gpu_id: str, job_id: str) -> LeaseResult:
        """审批通过时调用：让 gpu_id 当前持有者为 job_id 让出（持有者 checkpoint 后 release）。"""
        now = self.clock()
        with self.engine.begin() as conn:
            row = self._lock_row(conn, gpu_id)
            if row is None:
                return LeaseResult("free", gpu_id, None, "no holder; requester can acquire directly")
            if row["job_id"] == job_id:
                return LeaseResult("held", gpu_id, job_id)
            if row["state"] == "preempting":
                return LeaseResult("preempting", gpu_id, row["job_id"], "already preempting")
            refused = self._mark_preempting(conn, row, gpu_id, job_id, now)
            if refused:
                return LeaseResult("refused", gpu_id, row["job_id"], refused)
            return LeaseResult("preempting", gpu_id, row["job_id"], "holder notified")

    def waiting_gpu(self, job_id: str) -> str | None:
        with self.engine.connect() as conn:
            return conn.execute(select(gpu_lease_waiters.c.gpu_id).where(
                gpu_lease_waiters.c.job_id == job_id)).scalar()

    def heartbeat(self, gpu_id: str, job_id: str) -> str:
        """返回 ok / preempting / lost。preempting 表示持有者须 checkpoint 后 release。"""
        now = self.clock()
        with self.engine.begin() as conn:
            row = self._lock_row(conn, gpu_id)
            if row is None or row["job_id"] != job_id:
                return "lost"
            if row["state"] == "preempting":
                return "preempting"
            conn.execute(update(gpu_leases).where(gpu_leases.c.gpu_id == gpu_id).values(heartbeat_at=now))
            return "ok"

    def release(self, gpu_id: str, job_id: str) -> bool:
        now = self.clock()
        with self.engine.begin() as conn:
            row = self._lock_row(conn, gpu_id)
            conn.execute(delete(gpu_lease_waiters).where(and_(
                gpu_lease_waiters.c.gpu_id == gpu_id, gpu_lease_waiters.c.job_id == job_id)))
            if row is None or row["job_id"] != job_id:
                return False
            reason = "preempted" if row["state"] == "preempting" else "released"
            self._close_history(conn, gpu_id, job_id, reason, now)
            conn.execute(delete(gpu_leases).where(gpu_leases.c.gpu_id == gpu_id))
            return True

    def status(self) -> list[dict]:
        with self.engine.connect() as conn:
            leases = [dict(r) for r in conn.execute(select(gpu_leases).order_by(gpu_leases.c.gpu_id)).mappings()]
            waiters = [dict(r) for r in conn.execute(
                select(gpu_lease_waiters).order_by(gpu_lease_waiters.c.priority.desc(),
                                                   gpu_lease_waiters.c.enqueued_at)).mappings()]
        for lease in leases:
            lease["waiters"] = [w for w in waiters if w["gpu_id"] == lease["gpu_id"]]
        return leases

    def gpu_hours(self, since: dt.datetime, until: dt.datetime | None = None) -> dict[str, float]:
        """按租户汇总 GPU-Hour（SPEC §11.5：Σ GPU 数 × 运行秒数 / 3600；Lease 粒度 = 1 卡）。"""
        until = until or self.clock()
        out: dict[str, float] = {}
        with self.engine.connect() as conn:
            rows = conn.execute(select(gpu_lease_history).where(
                gpu_lease_history.c.acquired_at < until)).mappings()
            for r in rows:
                start = max(as_utc(r["acquired_at"]), since)
                end = min(as_utc(r["released_at"]) or until, until)
                if end > start:
                    out[r["tenant"]] = out.get(r["tenant"], 0.0) + (end - start).total_seconds() / 3600
        return out

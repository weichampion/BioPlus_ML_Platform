"""异步任务调度：优先级队列 + 租户公平 + 容量控制 + 可暂停（SPEC §17.7 C-20）。

调度资源：批处理推理槽位（全局 `capacity`，对应 GPU 批队列令牌）。

领取顺序（`claim`）
1. 租约过期的 running 任务（worker 崩溃）优先回收，保证不丢；
2. 全局 running 数 ≥ capacity → 不领取（排队）；
3. 候选 = queued，按 优先级 desc → 该租户当前 running 数 asc（公平）→ created_at asc；
4. 租户 running 数 ≥ 其 max_concurrent_jobs 时跳过（urgent 不受租户上限约束，但仍受全局容量约束）。

暂停（抢占的执行面）：`request_pause` 只置 `preempt_requested`；worker 在调度下一页前看到标记，
等在途页完成后把任务放回 queued（已完成页保留在 job_pages，恢复时跳过，FR-JOB-01），不会丢进度。
"""

from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict
from dataclasses import dataclass

from sqlalchemy import and_, or_, select, update
from sqlalchemy.engine import Engine

from .db import as_utc, utcnow
from .schema import jobs, quotas

PRIORITIES = ("low", "normal", "high", "urgent")
RANK = {p: i for i, p in enumerate(PRIORITIES)}
USER_PRIORITIES = ("low", "normal", "high")          # urgent 只能经审批获得
DEFAULT_TENANT_LIMIT = 2


def rank(priority: str | None) -> int:
    return RANK.get(priority or "normal", RANK["normal"])


@dataclass(frozen=True)
class SchedulerConfig:
    capacity: int = 8                  # 全局同时运行的异步任务数（批处理槽位）
    default_tenant_limit: int = DEFAULT_TENANT_LIMIT
    lease_s: int = 120


class JobScheduler:
    def __init__(self, engine: Engine, config: SchedulerConfig | None = None, clock=utcnow) -> None:
        self.engine = engine
        self.cfg = config or SchedulerConfig()
        self.clock = clock

    # ------------------------------------------------------------------ 查询
    def _tenant_limits(self, conn) -> dict[str, int]:
        return {r.tenant_id: int(r.max_concurrent_jobs)
                for r in conn.execute(select(quotas.c.tenant_id, quotas.c.max_concurrent_jobs))}

    def _active_running(self, conn, now) -> list[dict]:
        return [dict(r) for r in conn.execute(
            select(jobs.c.job_id, jobs.c.tenant, jobs.c.priority, jobs.c.started_at, jobs.c.locked_until,
                   jobs.c.preempt_requested, jobs.c.pages_done, jobs.c.pages_total, jobs.c.task_name)
            .where(jobs.c.status == "running", jobs.c.locked_until.isnot(None), jobs.c.locked_until >= now)
        ).mappings()]

    def _queued(self, conn) -> list[dict]:
        return [dict(r) for r in conn.execute(
            select(jobs.c.job_id, jobs.c.tenant, jobs.c.priority, jobs.c.created_at, jobs.c.paused_count,
                   jobs.c.task_name).where(jobs.c.status == "queued")
        ).mappings()]

    @staticmethod
    def _order(queued: list[dict], running_by_tenant: Counter) -> list[dict]:
        return sorted(queued, key=lambda j: (-rank(j["priority"]), running_by_tenant[j["tenant"]],
                                             as_utc(j["created_at"]), j["job_id"]))

    # ------------------------------------------------------------------ 领取
    def claim(self, owner: str) -> dict | None:
        now = self.clock()
        until = now + dt.timedelta(seconds=self.cfg.lease_s)
        with self.engine.begin() as conn:
            # 1) 崩溃回收：running 但租约过期
            stale = conn.execute(select(jobs.c.job_id).where(
                jobs.c.status == "running", or_(jobs.c.locked_until.is_(None), jobs.c.locked_until < now))
                .order_by(jobs.c.created_at).limit(1)).scalar()
            candidates: list[str] = [stale] if stale else []
            if not candidates:
                running = self._active_running(conn, now)
                if len(running) >= self.cfg.capacity:
                    return None
                by_tenant = Counter(r["tenant"] for r in running)
                limits = self._tenant_limits(conn)
                for j in self._order(self._queued(conn), by_tenant):
                    limit = limits.get(j["tenant"], self.cfg.default_tenant_limit)
                    if j["priority"] != "urgent" and by_tenant[j["tenant"]] >= limit:
                        continue
                    candidates.append(j["job_id"])
                    if len(candidates) >= 5:
                        break
            for jid in candidates:
                free = or_(jobs.c.locked_until.is_(None), jobs.c.locked_until < now)
                res = conn.execute(update(jobs).where(
                    jobs.c.job_id == jid, jobs.c.status.in_(["queued", "running"]), free
                ).values(status="running", locked_by=owner, locked_until=until, attempt=jobs.c.attempt + 1))
                if res.rowcount == 1:               # CAS：多 worker 竞争时只有一个成功
                    conn.execute(update(jobs).where(jobs.c.job_id == jid, jobs.c.started_at.is_(None))
                                 .values(started_at=now))
                    return dict(conn.execute(select(jobs).where(jobs.c.job_id == jid)).mappings().first())
        return None

    # ------------------------------------------------------------------ 排队信息
    def queue_position(self, job_id: str) -> dict | None:
        now = self.clock()
        with self.engine.connect() as conn:
            row = conn.execute(select(jobs.c.job_id, jobs.c.tenant, jobs.c.status, jobs.c.priority)
                               .where(jobs.c.job_id == job_id)).mappings().first()
            if row is None:
                return None
            running = self._active_running(conn, now)
            by_tenant = Counter(r["tenant"] for r in running)
            limits = self._tenant_limits(conn)
            info = {"capacity": self.cfg.capacity, "running": len(running),
                    "tenant_running": by_tenant[row["tenant"]],
                    "tenant_limit": limits.get(row["tenant"], self.cfg.default_tenant_limit)}
            if row["status"] != "queued":
                return {**info, "position": None, "ahead": 0}
            order = [j["job_id"] for j in self._order(self._queued(conn), by_tenant)]
        pos = order.index(job_id)
        return {**info, "position": pos + 1, "ahead": pos,
                "blocked_by": ("capacity" if len(running) >= self.cfg.capacity else
                               "tenant_limit" if row["priority"] != "urgent"
                               and info["tenant_running"] >= info["tenant_limit"] else None)}

    def tenant_queued(self, tenant: str) -> int:
        with self.engine.connect() as conn:
            return sum(1 for j in self._queued(conn) if j["tenant"] == tenant)

    def snapshot(self) -> dict:
        """管理端：容量、按优先级 / 租户的运行与排队、等待时长。"""
        now = self.clock()
        with self.engine.connect() as conn:
            running = self._active_running(conn, now)
            queued = self._queued(conn)
            limits = self._tenant_limits(conn)
        tenants: dict = defaultdict(lambda: {"running": 0, "queued": 0, "paused": 0})
        for r in running:
            tenants[r["tenant"]]["running"] += 1
        for q in queued:
            tenants[q["tenant"]]["queued"] += 1
            if q["paused_count"]:
                tenants[q["tenant"]]["paused"] += 1
        waits = [(now - as_utc(q["created_at"])).total_seconds() for q in queued]
        return {
            "capacity": self.cfg.capacity,
            "running": len(running),
            "queued": len(queued),
            "utilization": round(len(running) / self.cfg.capacity, 4) if self.cfg.capacity else None,
            "running_by_priority": dict(Counter(r["priority"] for r in running)),
            "queued_by_priority": dict(Counter(q["priority"] for q in queued)),
            "oldest_wait_s": round(max(waits), 1) if waits else 0.0,
            "pausing": sum(1 for r in running if r["preempt_requested"]),
            "tenants": [{"tenant": t, **v, "limit": limits.get(t, self.cfg.default_tenant_limit)}
                        for t, v in sorted(tenants.items())],
            "running_jobs": [{k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in r.items()
                              if k != "locked_until"} for r in running],
        }

    # ------------------------------------------------------------------ 抢占执行面
    def has_free_slot(self) -> bool:
        with self.engine.connect() as conn:
            return len(self._active_running(conn, self.clock())) < self.cfg.capacity

    def select_victims(self, for_priority: str, needed: int = 1) -> list[dict]:
        """为高优任务腾出槽位：优先级严格更低的 running 任务，按 优先级 asc → 启动时间 desc（损失最小）。"""
        with self.engine.connect() as conn:
            running = [r for r in self._active_running(conn, self.clock()) if not r["preempt_requested"]]
        lower = [r for r in running if rank(r["priority"]) < rank(for_priority)]
        lower.sort(key=lambda r: (rank(r["priority"]), -(as_utc(r["started_at"]) or self.clock()).timestamp()))
        return lower[:needed]

    def request_pause(self, job_ids: list[str], reason: str) -> int:
        if not job_ids:
            return 0
        with self.engine.begin() as conn:
            res = conn.execute(update(jobs).where(and_(jobs.c.job_id.in_(job_ids), jobs.c.status == "running"))
                               .values(preempt_requested=True, pause_reason=reason))
            return res.rowcount

    def set_priority(self, job_id: str, priority: str) -> bool:
        if priority not in RANK:
            raise ValueError(priority)
        with self.engine.begin() as conn:
            return conn.execute(update(jobs).where(jobs.c.job_id == job_id).values(priority=priority)).rowcount == 1

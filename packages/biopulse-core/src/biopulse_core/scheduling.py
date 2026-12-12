"""异步任务调度：高并发优先级队列 + 租户公平 + 容量控制 + 防饥饿老化 + 批量无锁竞争领取（SPEC §17.7 C-20 / C-24）。

调度资源：批处理推理槽位（全局 `capacity`，对应 GPU 批队列令牌）。

领取顺序（`claim` / `claim_batch`）
1. 租约过期的 running 任务（worker 崩溃）优先回收（PG 下 `FOR UPDATE SKIP LOCKED`），保证不丢；
2. 全局 running 数 ≥ capacity → 不领取（排队）；PG 事务级咨询锁保证多副本并发领取绝不超发容量或租户配额；
3. 候选 = queued，按 有效优先级（含可选防饥饿老化提升）desc → 该租户当前 running 数 asc（公平）→ created_at asc；
4. 租户 running 数 ≥ 其 max_concurrent_jobs 时跳过（urgent 不受租户上限约束，但仍受全局容量约束）；
5. `claim_batch(owner, max_jobs)` 单事务批量领取多任务并动态累加租户在途计数，支撑单 worker 异步并发池。

暂停（抢占的执行面）：`request_pause` 只置 `preempt_requested`；worker 在调度下一页前看到标记，
等在途页完成后把任务放回 queued（已完成页保留在 job_pages，恢复时跳过，FR-JOB-01），不会丢进度。
"""

from __future__ import annotations

import datetime as dt
import os
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass

from sqlalchemy import and_, func, or_, select, text, update
from sqlalchemy.engine import Engine

from .db import as_utc, utcnow
from .schema import jobs, quotas

PRIORITIES = ("low", "normal", "high", "urgent")
RANK = {p: i for i, p in enumerate(PRIORITIES)}
USER_PRIORITIES = ("low", "normal", "high")          # urgent 只能经审批获得
DEFAULT_TENANT_LIMIT = 2
_PG_SCHED_ADVISORY_KEY = 78192026


def rank(priority: str | None) -> int:
    return RANK.get(priority or "normal", RANK["normal"])


@dataclass(frozen=True)
class SchedulerConfig:
    capacity: int = 8                  # 全局同时运行的异步任务数（批处理槽位）
    default_tenant_limit: int = DEFAULT_TENANT_LIMIT
    lease_s: int = 120
    aging_s: float = 0.0               # >0 时启用防饥饿老化：每等待 aging_s 提升 1 档有效优先级（最高到 high）

    @classmethod
    def from_env(cls) -> SchedulerConfig:
        return cls(
            capacity=int(os.environ.get("JOB_MAX_RUNNING", "8")),
            default_tenant_limit=int(os.environ.get("JOB_DEFAULT_TENANT_LIMIT", str(DEFAULT_TENANT_LIMIT))),
            lease_s=int(os.environ.get("JOB_LEASE_SECONDS", "120")),
            aging_s=float(os.environ.get("JOB_AGING_SECONDS", "0")),
        )


class JobScheduler:
    def __init__(self, engine: Engine, config: SchedulerConfig | None = None, clock=utcnow) -> None:
        self.engine = engine
        self.cfg = config or SchedulerConfig()
        self.clock = clock
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 查询与排序
    def _tenant_limits(self, conn) -> dict[str, int]:
        return {r.tenant_id: int(r.max_concurrent_jobs)
                for r in conn.execute(select(quotas.c.tenant_id, quotas.c.max_concurrent_jobs))}

    def _active_running(self, conn, now) -> list[dict]:
        return [dict(r) for r in conn.execute(
            select(jobs.c.job_id, jobs.c.tenant, jobs.c.priority, jobs.c.started_at, jobs.c.locked_until,
                   jobs.c.preempt_requested, jobs.c.pages_done, jobs.c.pages_total, jobs.c.task_name)
            .where(jobs.c.status == "running", jobs.c.locked_until.isnot(None), jobs.c.locked_until >= now)
        ).mappings()]

    def _active_running_counts(self, conn, now) -> Counter:
        rows = conn.execute(
            select(jobs.c.tenant, func.count())
            .where(jobs.c.status == "running", jobs.c.locked_until.isnot(None), jobs.c.locked_until >= now)
            .group_by(jobs.c.tenant)
        ).all()
        return Counter({r[0]: int(r[1]) for r in rows})

    def _queued(self, conn) -> list[dict]:
        return [dict(r) for r in conn.execute(
            select(jobs.c.job_id, jobs.c.tenant, jobs.c.priority, jobs.c.created_at, jobs.c.paused_count,
                   jobs.c.task_name).where(jobs.c.status == "queued")
        ).mappings()]

    def effective_rank(self, job: dict, now: dt.datetime | None = None) -> int:
        base = rank(job.get("priority"))
        if self.cfg.aging_s <= 0 or base >= RANK["high"]:
            return base
        now = now or self.clock()
        created = as_utc(job.get("created_at")) or now
        wait_s = max(0.0, (now - created).total_seconds())
        boost = int(wait_s // self.cfg.aging_s)
        return min(RANK["high"], base + boost)

    def _order_with_now(self, queued: list[dict], running_by_tenant: Counter, now: dt.datetime) -> list[dict]:
        return sorted(
            queued,
            key=lambda j: (
                -self.effective_rank(j, now),
                -rank(j["priority"]),
                running_by_tenant[j["tenant"]],
                as_utc(j["created_at"]),
                j["job_id"],
            ),
        )

    @staticmethod
    def _order(queued: list[dict], running_by_tenant: Counter) -> list[dict]:
        return sorted(queued, key=lambda j: (-rank(j["priority"]), running_by_tenant[j["tenant"]],
                                             as_utc(j["created_at"]), j["job_id"]))

    # ------------------------------------------------------------------ 领取（单条 & 批量）
    def claim_batch(self, owner: str, max_jobs: int = 1) -> list[dict]:
        """原子领取最多 `max_jobs` 个任务；多进程/多线程并发下严格遵守全局容量与租户上限。"""
        if max_jobs <= 0:
            return []
        now = self.clock()
        until = now + dt.timedelta(seconds=self.cfg.lease_s)
        claimed: list[dict] = []
        with self._lock, self.engine.begin() as conn:
            is_pg = conn.dialect.name == "postgresql"
            if is_pg:
                conn.execute(text(f"SELECT pg_advisory_xact_lock({_PG_SCHED_ADVISORY_KEY})"))

            # 1) 崩溃回收：running 但租约过期
            stale_q = (
                select(jobs.c.job_id)
                .where(jobs.c.status == "running", or_(jobs.c.locked_until.is_(None), jobs.c.locked_until < now))
                .order_by(jobs.c.created_at)
                .limit(max_jobs)
            )
            if is_pg:
                stale_q = stale_q.with_for_update(skip_locked=True)
            stale_ids = [r[0] for r in conn.execute(stale_q).all()]
            for jid in stale_ids:
                free = or_(jobs.c.locked_until.is_(None), jobs.c.locked_until < now)
                res = conn.execute(update(jobs).where(
                    jobs.c.job_id == jid, jobs.c.status == "running", free
                ).values(status="running", locked_by=owner, locked_until=until, attempt=jobs.c.attempt + 1))
                if res.rowcount == 1:
                    conn.execute(update(jobs).where(jobs.c.job_id == jid, jobs.c.started_at.is_(None))
                                 .values(started_at=now))
                    claimed.append(dict(conn.execute(select(jobs).where(jobs.c.job_id == jid)).mappings().first()))
            if len(claimed) >= max_jobs:
                return claimed

            # 2) 计算当前真实运行数与剩余容量
            by_tenant = self._active_running_counts(conn, now)
            total_running = sum(by_tenant.values())
            free_slots = min(max_jobs - len(claimed), self.cfg.capacity - total_running)
            if free_slots <= 0:
                return claimed

            # 3) 按有效优先级 + 动态租户公平度挑选候选，边挑边更新 by_tenant 以保证批量公平
            limits = self._tenant_limits(conn)
            pool = list(self._queued(conn))
            picked_ids: list[str] = []
            while pool and len(picked_ids) < free_slots:
                ordered = self._order_with_now(pool, by_tenant, now)
                chosen = None
                for j in ordered:
                    limit = limits.get(j["tenant"], self.cfg.default_tenant_limit)
                    if j["priority"] != "urgent" and by_tenant[j["tenant"]] >= limit:
                        continue
                    chosen = j
                    break
                if chosen is None:
                    break
                picked_ids.append(chosen["job_id"])
                by_tenant[chosen["tenant"]] += 1
                pool = [x for x in pool if x["job_id"] != chosen["job_id"]]

            for jid in picked_ids:
                if is_pg:
                    locked = conn.execute(
                        select(jobs.c.job_id)
                        .where(jobs.c.job_id == jid, jobs.c.status == "queued")
                        .with_for_update(skip_locked=True)
                    ).scalar()
                    if not locked:
                        continue
                free = or_(jobs.c.locked_until.is_(None), jobs.c.locked_until < now)
                res = conn.execute(update(jobs).where(
                    jobs.c.job_id == jid, jobs.c.status == "queued", free
                ).values(status="running", locked_by=owner, locked_until=until, attempt=jobs.c.attempt + 1))
                if res.rowcount == 1:
                    conn.execute(update(jobs).where(jobs.c.job_id == jid, jobs.c.started_at.is_(None))
                                 .values(started_at=now))
                    claimed.append(dict(conn.execute(select(jobs).where(jobs.c.job_id == jid)).mappings().first()))
        return claimed

    def claim(self, owner: str) -> dict | None:
        claimed = self.claim_batch(owner, max_jobs=1)
        return claimed[0] if claimed else None

    def renew_many(self, owner: str, job_ids: list[str]) -> int:
        """批量续期正在执行的异步任务租约，减少高并发 worker 心跳往返。"""
        if not job_ids:
            return 0
        until = self.clock() + dt.timedelta(seconds=self.cfg.lease_s)
        with self.engine.begin() as conn:
            res = conn.execute(
                update(jobs)
                .where(jobs.c.job_id.in_(job_ids), jobs.c.status == "running", jobs.c.locked_by == owner)
                .values(locked_until=until)
            )
            return int(res.rowcount or 0)

    # ------------------------------------------------------------------ 排队信息（O(1) 计数 & 批量位置）
    def queue_positions(self, job_ids: list[str]) -> dict[str, dict]:
        """单次读取批量计算多个任务的排队位置，消除 GET /v1/queue 的 N+1 全表扫描。"""
        if not job_ids:
            return {}
        now = self.clock()
        with self.engine.connect() as conn:
            rows = {
                r["job_id"]: dict(r)
                for r in conn.execute(
                    select(jobs.c.job_id, jobs.c.tenant, jobs.c.status, jobs.c.priority)
                    .where(jobs.c.job_id.in_(job_ids))
                ).mappings()
            }
            if not rows:
                return {}
            by_tenant = self._active_running_counts(conn, now)
            total_running = sum(by_tenant.values())
            limits = self._tenant_limits(conn)
            need_order = any(r["status"] == "queued" for r in rows.values())
            pos_map: dict[str, int] = {}
            if need_order:
                ordered = self._order_with_now(self._queued(conn), by_tenant, now)
                pos_map = {j["job_id"]: idx for idx, j in enumerate(ordered)}
        out: dict[str, dict] = {}
        for jid, row in rows.items():
            t_run = by_tenant[row["tenant"]]
            t_lim = limits.get(row["tenant"], self.cfg.default_tenant_limit)
            info = {"capacity": self.cfg.capacity, "running": total_running,
                    "tenant_running": t_run, "tenant_limit": t_lim}
            if row["status"] != "queued" or jid not in pos_map:
                out[jid] = {**info, "position": None, "ahead": 0}
            else:
                pos = pos_map[jid]
                out[jid] = {
                    **info,
                    "position": pos + 1,
                    "ahead": pos,
                    "blocked_by": (
                        "capacity" if total_running >= self.cfg.capacity else
                        "tenant_limit" if row["priority"] != "urgent" and t_run >= t_lim else None
                    ),
                }
        return out

    def queue_position(self, job_id: str) -> dict | None:
        return self.queue_positions([job_id]).get(job_id)

    def tenant_queued(self, tenant: str) -> int:
        """索引直查（`idx_jobs_tenant_status`），高并发提交任务时 O(1) 背压判定。"""
        with self.engine.connect() as conn:
            n = conn.execute(
                select(func.count()).select_from(jobs).where(jobs.c.tenant == tenant, jobs.c.status == "queued")
            ).scalar()
            return int(n or 0)

    def snapshot(self) -> dict:
        """管理端：容量、按优先级 / 租户的运行与排队、等待时长、老化提权统计。"""
        now = self.clock()
        with self.engine.connect() as conn:
            running = self._active_running(conn, now)
            queued = self._queued(conn)
            limits = self._tenant_limits(conn)
        tenants: dict = defaultdict(lambda: {"running": 0, "queued": 0, "paused": 0})
        for r in running:
            tenants[r["tenant"]]["running"] += 1
        aged = 0
        for q in queued:
            tenants[q["tenant"]]["queued"] += 1
            if q["paused_count"]:
                tenants[q["tenant"]]["paused"] += 1
            if self.effective_rank(q, now) > rank(q["priority"]):
                aged += 1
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
            "aging_s": self.cfg.aging_s,
            "aged_boosted": aged,
            "tenants": [{"tenant": t, **v, "limit": limits.get(t, self.cfg.default_tenant_limit)}
                        for t, v in sorted(tenants.items())],
            "running_jobs": [{k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in r.items()
                              if k != "locked_until"} for r in running],
        }

    # ------------------------------------------------------------------ 抢占执行面
    def has_free_slot(self) -> bool:
        now = self.clock()
        with self.engine.connect() as conn:
            return sum(self._active_running_counts(conn, now).values()) < self.cfg.capacity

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

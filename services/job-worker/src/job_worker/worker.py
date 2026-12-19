"""异步任务执行（SPEC §6.2 / §17.7 C-20 / C-24 高并发扩展）。

- PG 是任务真相源：worker 以租约（locked_until）批量领取 queued / 租约过期的 running 任务，崩溃后可被接管；
- C-24 高并发增强：
  1) 单 worker 多槽位异步并发池（`worker_concurrency`）+ 单事务批量领取（`claim_batch`）；
  2) Redis Lua 原子分布式信号量（单次 RTT 原子淘汰过期令牌 + 容量检查 + 授予，非阻塞线程调用）；
  3) 事件流即时唤醒（消费 `biopulse.job.created` 唤醒空闲 worker，消除 1s 轮询空转延迟）；
  4) 任务级后台心跳续租，防止单页长耗时推理导致租约误过期；
- FR-JOB-01：已完成页记录在 job_pages，续跑时跳过；
- FR-JOB-02：单页失败（重试 3 次后）不阻塞整份任务，结果标记 partial，失败页进 DLQ；
- FR-JOB-03：调度每一页前检查取消标记；
- FR-SERVE-02：异步路径落对象存储（silver-pages 页图、gold-predictions 结果）。
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import json
import logging
import random
import time
import uuid
from dataclasses import dataclass

from biopulse_core.db import utcnow
from biopulse_core.events import TOPIC_DLQ, TOPIC_JOB_CREATED, TOPIC_SCHEDULING
from biopulse_core.scheduling import JobScheduler, SchedulerConfig
from biopulse_core.schema import job_pages, jobs, webhooks
from biopulse_core.storage import content_key, parse_uri
from sqlalchemy import and_, insert, select, update

from . import pdf
from .inferencer import PageError
from .webhook import deliver

log = logging.getLogger(__name__)

_SEMAPHORE_ACQUIRE_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local token = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, '-inf', now - ttl)
if redis.call('ZCARD', key) < limit then
  redis.call('ZADD', key, now, token)
  redis.call('EXPIRE', key, math.ceil(ttl) + 60)
  return 1
end
return 0
"""


@dataclass
class WorkerConfig:
    owner: str = "worker-0"
    lease_s: int = 120
    max_inflight_pages: int = 4
    page_attempts: int = 3
    retry_base_s: float = 0.5
    start_wait_s: float = 300.0         # 按需推理服务冷启动最多等这么久（C-40）
    gpu_tokens: int = 8                 # 全局批处理并发上限（跨 worker）
    dpi: int = 200
    capacity: int = 8                   # 全局同时运行的异步任务数（调度槽位，SPEC §17.7 C-20）
    worker_concurrency: int = 4         # 单 worker 进程同时并发处理的任务数（C-24）
    aging_s: float = 0.0                # 防饥饿老化秒数（C-24）
    poll_idle_s: float = 0.2            # 空闲兜底轮询间隔（配合事件即时唤醒）


class RedisSemaphore:
    """跨进程计数信号量：Lua 原子脚本 + ZSET TTL 自动回收（防止 worker 崩溃泄漏令牌及高并发竞态）。"""

    def __init__(self, redis_client, key: str, limit: int, ttl_s: int = 60) -> None:
        self.redis, self.key, self.limit, self.ttl_s = redis_client, key, limit, ttl_s
        try:
            self._acquire_script = redis_client.register_script(_SEMAPHORE_ACQUIRE_LUA)
        except Exception:  # noqa: BLE001
            self._acquire_script = None

    def _try_acquire_sync(self, token: str, now: float) -> bool:
        if self._acquire_script is not None:
            ok = self._acquire_script(keys=[self.key], args=[now, self.ttl_s, self.limit, token])
            return bool(int(ok))
        self.redis.zremrangebyscore(self.key, 0, now - self.ttl_s)
        self.redis.zadd(self.key, {token: now})
        rank = self.redis.zrank(self.key, token)
        if rank is not None and rank < self.limit:
            return True
        self.redis.zrem(self.key, token)
        return False

    async def acquire(self, timeout_s: float = 30.0) -> str:
        token = uuid.uuid4().hex
        deadline = time.monotonic() + timeout_s
        backoff = 0.01
        while True:
            ok = await asyncio.to_thread(self._try_acquire_sync, token, time.time())
            if ok:
                return token
            if time.monotonic() > deadline:
                raise TimeoutError("gpu queue tokens exhausted")
            jitter = random.uniform(0.0, 0.015)  # noqa: S311
            await asyncio.sleep(min(0.08, backoff) + jitter)
            backoff = min(0.08, backoff * 1.5)

    def release(self, token: str) -> None:
        self.redis.zrem(self.key, token)

    async def release_async(self, token: str) -> None:
        await asyncio.to_thread(self.redis.zrem, self.key, token)


class JobWorker:
    def __init__(self, *, engine, store, redis_client, bus, inferencer, config: WorkerConfig | None = None,
                 http_client=None, sleep=time.sleep, scheduler: JobScheduler | None = None) -> None:
        self.engine, self.store, self.redis, self.bus = engine, store, redis_client, bus
        self.infer = inferencer
        self.cfg = config or WorkerConfig()
        self.tokens = RedisSemaphore(redis_client, "gpu_tokens:batch", self.cfg.gpu_tokens)
        self.http_client = http_client
        self.sleep = sleep
        self.scheduler = scheduler or JobScheduler(
            engine,
            SchedulerConfig(capacity=self.cfg.capacity, lease_s=self.cfg.lease_s, aging_s=self.cfg.aging_s),
        )

    # ------------------------------------------------------------------ 领取
    def claim(self) -> dict | None:
        """优先级 + 租户公平 + 容量（biopulse_core.scheduling）；崩溃任务优先回收。"""
        return self.scheduler.claim(self.cfg.owner)

    def claim_batch(self, max_jobs: int) -> list[dict]:
        return self.scheduler.claim_batch(self.cfg.owner, max_jobs=max_jobs)

    def _renew(self, job_id: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(jobs).where(jobs.c.job_id == job_id, jobs.c.locked_by == self.cfg.owner).values(
                locked_until=utcnow() + dt.timedelta(seconds=self.cfg.lease_s)))

    def _flags(self, job_id: str) -> tuple[bool, bool]:
        """(取消, 暂停) 标记：每调度一页前检查（FR-JOB-03 / C-21）。"""
        with self.engine.connect() as conn:
            row = conn.execute(select(jobs.c.cancel_requested, jobs.c.preempt_requested)
                               .where(jobs.c.job_id == job_id)).first()
        return (bool(row[0]), bool(row[1])) if row else (False, False)

    def _done_pages(self, job_id: str) -> dict[int, dict]:
        with self.engine.connect() as conn:
            return {r["page_no"]: dict(r) for r in conn.execute(
                select(job_pages).where(job_pages.c.job_id == job_id)).mappings()}

    # ------------------------------------------------------------------ 执行（单步 & 高并发异步池）
    async def _execute_claimed(self, job: dict) -> None:
        jid = job["job_id"]
        hb_interval = max(1.0, self.cfg.lease_s / 3.0)

        async def _heartbeat() -> None:
            while True:
                await asyncio.sleep(hb_interval)
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._renew, jid)

        hb_task = asyncio.create_task(_heartbeat())
        try:
            await self.process(job)
        except Exception as exc:  # noqa: BLE001 - 整体失败：释放租约，下次重试；超过 3 次标记失败
            log.exception("job %s failed", jid)
            final = job["attempt"] + 1 >= 3
            with self.engine.begin() as conn:
                conn.execute(update(jobs).where(jobs.c.job_id == jid).values(
                    locked_by=None, locked_until=None,
                    **({"status": "failed", "error_code": "internal_error", "error_message": str(exc)[:500],
                        "finished_at": utcnow()} if final else {})))
            if final:
                self.bus.publish(TOPIC_DLQ, jid, {"kind": "job", "job_id": jid, "error": str(exc)})
        finally:
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await hb_task

    async def run_once(self) -> bool:
        job = await asyncio.to_thread(self.claim)
        if job is None:
            return False
        await self._execute_claimed(job)
        return True

    def _wait_wakeup_event(self, block_ms: int) -> bool:
        """监听 `biopulse.job.created` 事件流即时唤醒，减少高并发突发流量下的首包排队等待。"""
        group = f"job-worker-wakeup-{self.cfg.owner}"
        try:
            msgs = self.bus.consume(TOPIC_JOB_CREATED, group, self.cfg.owner, count=32, block_ms=block_ms)
            for mid, _ in msgs:
                self.bus.ack(TOPIC_JOB_CREATED, group, mid)
            return bool(msgs)
        except Exception:  # noqa: BLE001
            return False

    async def run_pool(self, *, stop_event: asyncio.Event | None = None,
                       drain_when_idle: bool = False) -> int:
        """高并发异步执行池：单 worker 维持最多 `worker_concurrency` 个在途任务并动态补位。"""
        active: set[asyncio.Task] = set()
        processed = 0
        max_slots = max(1, self.cfg.worker_concurrency)
        while True:
            if stop_event is not None and stop_event.is_set() and not active:
                break
            free = 0 if (stop_event is not None and stop_event.is_set()) else (max_slots - len(active))
            if free > 0:
                claimed = await asyncio.to_thread(self.claim_batch, free)
                for job in claimed:
                    t = asyncio.create_task(self._execute_claimed(job))
                    active.add(t)
                    t.add_done_callback(active.discard)
                processed += len(claimed)
            if active:
                _done, _ = await asyncio.wait(active, timeout=self.cfg.poll_idle_s,
                                              return_when=asyncio.FIRST_COMPLETED)
                continue
            if drain_when_idle:
                break
            if stop_event is not None and stop_event.is_set():
                break
            block_ms = max(20, int(self.cfg.poll_idle_s * 1000))
            woke = await asyncio.to_thread(self._wait_wakeup_event, block_ms)
            if not woke:
                await asyncio.sleep(0.02)
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        return processed

    async def process(self, job: dict) -> None:
        jid = job["job_id"]
        bucket, key = parse_uri(job["input_uri"])
        data = await asyncio.to_thread(self.store.get_bytes, bucket, key)
        total = await asyncio.to_thread(pdf.page_count, data, job["input_kind"])
        with self.engine.begin() as conn:
            conn.execute(update(jobs).where(jobs.c.job_id == jid).values(pages_total=total))
        done = await asyncio.to_thread(self._done_pages, jid)
        todo = [i for i in range(total) if done.get(i, {}).get("status") != "done"]
        sem = asyncio.Semaphore(self.cfg.max_inflight_pages)
        canceled = asyncio.Event()
        paused = asyncio.Event()

        async def one(page_no: int) -> None:
            async with sem:
                if canceled.is_set() or paused.is_set():
                    return
                cancel, pause = await asyncio.to_thread(self._flags, jid)
                if cancel:                                   # FR-JOB-03
                    canceled.set()
                    return
                if pause:                                    # 被审批过的加急任务抢占：停止调度新页
                    paused.set()
                    return
                await self._page(job, data, page_no)
                await asyncio.to_thread(self._renew, jid)

        await asyncio.gather(*(one(i) for i in todo))
        if paused.is_set() and not canceled.is_set():
            await asyncio.to_thread(self._pause, job)
            return
        await asyncio.to_thread(self._finish, job, total, canceled.is_set())

    def _pause(self, job: dict) -> None:
        """在途页已完成并记账；任务放回队列，已完成页在恢复时跳过（FR-JOB-01）。"""
        with self.engine.begin() as conn:
            conn.execute(update(jobs).where(jobs.c.job_id == job["job_id"]).values(
                status="queued", preempt_requested=False, paused_count=jobs.c.paused_count + 1,
                last_paused_at=utcnow(), locked_by=None, locked_until=None))
        self.bus.publish(TOPIC_SCHEDULING, job["job_id"], {"event": "job.paused", "job_id": job["job_id"],
                                                           "tenant": job["tenant"]})

    async def _page(self, job: dict, data: bytes, page_no: int) -> None:
        jid = job["job_id"]
        opts = dict(job["options"] or {})
        dpi = int(opts.pop("dpi", self.cfg.dpi))
        png = await asyncio.to_thread(pdf.render_page, data, job["input_kind"], page_no, dpi)
        page_key = content_key(hashlib.sha256(png).hexdigest(), "png", f"{pdf.RENDER_VERSION}")
        exists = await asyncio.to_thread(self.store.exists, "silver-pages", page_key)
        if not exists:
            await asyncio.to_thread(self.store.put_bytes, "silver-pages", page_key, png)
        image_uri = self.store.uri("silver-pages", page_key)
        last: PageError | None = None
        attempt, wait_until = 0, time.monotonic() + self.cfg.start_wait_s
        while attempt < self.cfg.page_attempts:
            token = await self.tokens.acquire()
            try:
                body = await self.infer(task=job["task_name"], image=png, tenant=job["tenant"], job_id=jid,
                                        page_no=page_no, image_uri=image_uri, options=opts)
                items = [{**r, "job_id": jid, "page_no": page_no, "model_version": body["model"]["version"],
                          "image_uri": image_uri} for r in body["results"]]
                await asyncio.to_thread(self._record_page, jid, page_no, "done",
                                        {"items": items, "model": body["model"]}, None, attempt + 1)
                await asyncio.to_thread(self._count_pages, job["tenant"])
                return
            except PageError as exc:
                last = exc
                if not exc.retryable:
                    break
            finally:
                await self.tokens.release_async(token)
            if last.starting and time.monotonic() < wait_until:     # 推理服务在启动：等它，不算一次失败
                await asyncio.sleep(min(last.starting, max(0.0, wait_until - time.monotonic())))
                continue
            await asyncio.sleep(self.cfg.retry_base_s * (2 ** attempt))
            attempt += 1
        await asyncio.to_thread(self._record_page, jid, page_no, "failed", None,
                                f"{last.code}: {last.message}" if last else "unknown", self.cfg.page_attempts)
        await asyncio.to_thread(self.bus.publish, TOPIC_DLQ, f"{jid}:{page_no}",
                                {"kind": "page", "job_id": jid, "page_no": page_no,
                                 "error": last.code if last else "unknown"})

    def _record_page(self, job_id, page_no, status, result, error, attempt) -> None:
        values = dict(status=status, result=result, error=error, attempt=attempt, updated_at=utcnow())
        where = and_(job_pages.c.job_id == job_id, job_pages.c.page_no == page_no)
        with self.engine.begin() as conn:
            prev = conn.execute(select(job_pages.c.status).where(where)).scalar()
            if prev == "done":
                return                                   # 幂等：已完成页不重复计数
            if prev is None:
                conn.execute(insert(job_pages).values(job_id=job_id, page_no=page_no, **values))
            else:
                conn.execute(update(job_pages).where(where).values(**values))
            delta_failed = (1 if status == "failed" else 0) - (1 if prev == "failed" else 0)
            delta = {"pages_failed": jobs.c.pages_failed + delta_failed}
            if status == "done":
                delta.update(pages_done=jobs.c.pages_done + 1, items_found=jobs.c.items_found + len(result["items"]))
            conn.execute(update(jobs).where(jobs.c.job_id == job_id).values(**delta))

    def _count_pages(self, tenant: str) -> None:
        """与 API 的日页数配额共用计数键（SPEC §5.6）。"""
        try:
            key = f"quota:{tenant}:pages:{dt.datetime.now(dt.UTC):%Y%m%d}"
            if int(self.redis.incr(key)) == 1:
                self.redis.expire(key, 2 * 86400)
        except Exception:  # noqa: BLE001 - 计数失败不影响任务本身
            log.warning("page quota counter update failed", exc_info=True)

    def _finish(self, job: dict, total: int, canceled: bool) -> None:
        jid = job["job_id"]
        pages = self._done_pages(jid)
        ok = [pages[i] for i in sorted(pages) if pages[i]["status"] == "done"]
        failed = [i for i in sorted(pages) if pages[i]["status"] == "failed"]
        rows = [item for p in ok for item in p["result"]["items"]]
        raw = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows).encode()
        key = f"{job['tenant']}/{jid}/{hashlib.sha256(raw).hexdigest()[:16]}.jsonl"
        self.store.put_bytes("gold-predictions", key, raw)
        if canceled:
            status, code, msg = "canceled", None, None
        elif ok:
            status, code, msg = "succeeded", None, None
        else:
            status, code, msg = "failed", "all_pages_failed", f"{len(failed)} pages failed"
        with self.engine.begin() as conn:
            conn.execute(update(jobs).where(jobs.c.job_id == jid).values(
                status=status, partial=bool(failed) or (canceled and bool(ok)), results_uri=self.store.uri(
                    "gold-predictions", key), error_code=code, error_message=msg, finished_at=utcnow(),
                locked_by=None, locked_until=None))
        self._notify(job, status, len(ok), failed, total)

    def _notify(self, job: dict, status: str, pages_ok: int, failed: list[int], total: int) -> None:
        payload = {"event": "job.finished", "job_id": job["job_id"], "status": status, "pages_total": total,
                   "pages_done": pages_ok, "pages_failed": failed, "results_url": f"/v1/jobs/{job['job_id']}/results"}
        targets = []
        with self.engine.connect() as conn:
            for w in conn.execute(select(webhooks).where(webhooks.c.tenant == job["tenant"],
                                                         webhooks.c.active.is_(True))).mappings():
                if "job.finished" in (w["events"] or []):
                    targets.append((w["url"], w["secret"]))
        for url, secret in targets:
            ok, errors = deliver(url, secret, payload, client=self.http_client, sleep=self.sleep)
            if not ok:
                self.bus.publish(TOPIC_DLQ, job["job_id"], {"kind": "webhook", "url": url, "errors": errors})

"""异步任务执行（SPEC §6.2）。

- PG 是任务真相源：worker 以租约（locked_until）领取 queued / 租约过期的 running 任务，崩溃后可被接管；
- FR-JOB-01：已完成页记录在 job_pages，续跑时跳过；
- FR-JOB-02：单页失败（重试 3 次后）不阻塞整份任务，结果标记 partial，失败页进 DLQ；
- FR-JOB-03：调度每一页前检查取消标记；
- FR-ARCH-03：受 MAX_INFLIGHT_PAGES 与全局 GPU 队列令牌（Redis 信号量）双重限制；
- FR-SERVE-02：异步路径落对象存储（silver-pages 页图、gold-predictions 结果）。
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass

from biopulse_core.db import utcnow
from biopulse_core.events import TOPIC_DLQ, TOPIC_SCHEDULING
from biopulse_core.scheduling import JobScheduler, SchedulerConfig
from biopulse_core.schema import job_pages, jobs, webhooks
from biopulse_core.storage import content_key, parse_uri
from sqlalchemy import and_, insert, select, update

from . import pdf
from .inferencer import PageError
from .webhook import deliver

log = logging.getLogger(__name__)


@dataclass
class WorkerConfig:
    owner: str = "worker-0"
    lease_s: int = 120
    max_inflight_pages: int = 4
    page_attempts: int = 3
    retry_base_s: float = 0.5
    gpu_tokens: int = 8                 # 全局批处理并发上限（跨 worker）
    dpi: int = 200
    capacity: int = 8                   # 全局同时运行的异步任务数（调度槽位，SPEC §17.7 C-20）


class RedisSemaphore:
    """跨进程计数信号量：ZSET 记录持有者，过期自动回收（防止 worker 崩溃泄漏令牌）。"""

    def __init__(self, redis_client, key: str, limit: int, ttl_s: int = 60) -> None:
        self.redis, self.key, self.limit, self.ttl_s = redis_client, key, limit, ttl_s

    async def acquire(self, timeout_s: float = 30.0) -> str:
        token = uuid.uuid4().hex
        deadline = time.monotonic() + timeout_s
        while True:
            now = time.time()
            self.redis.zremrangebyscore(self.key, 0, now - self.ttl_s)
            self.redis.zadd(self.key, {token: now})
            if self.redis.zrank(self.key, token) < self.limit:
                return token
            self.redis.zrem(self.key, token)
            if time.monotonic() > deadline:
                raise TimeoutError("gpu queue tokens exhausted")
            await asyncio.sleep(0.05)

    def release(self, token: str) -> None:
        self.redis.zrem(self.key, token)


class JobWorker:
    def __init__(self, *, engine, store, redis_client, bus, inferencer, config: WorkerConfig | None = None,
                 http_client=None, sleep=time.sleep, scheduler: JobScheduler | None = None) -> None:
        self.engine, self.store, self.redis, self.bus = engine, store, redis_client, bus
        self.infer = inferencer
        self.cfg = config or WorkerConfig()
        self.tokens = RedisSemaphore(redis_client, "gpu_tokens:batch", self.cfg.gpu_tokens)
        self.http_client = http_client
        self.sleep = sleep
        self.scheduler = scheduler or JobScheduler(engine, SchedulerConfig(capacity=self.cfg.capacity,
                                                                           lease_s=self.cfg.lease_s))

    # ------------------------------------------------------------------ 领取
    def claim(self) -> dict | None:
        """优先级 + 租户公平 + 容量（biopulse_core.scheduling）；崩溃任务优先回收。"""
        return self.scheduler.claim(self.cfg.owner)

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

    # ------------------------------------------------------------------ 执行
    async def run_once(self) -> bool:
        job = self.claim()
        if job is None:
            return False
        try:
            await self.process(job)
        except Exception as exc:  # noqa: BLE001 - 整体失败：释放租约，下次重试；超过 3 次标记失败
            log.exception("job %s failed", job["job_id"])
            final = job["attempt"] + 1 >= 3
            with self.engine.begin() as conn:
                conn.execute(update(jobs).where(jobs.c.job_id == job["job_id"]).values(
                    locked_by=None, locked_until=None,
                    **({"status": "failed", "error_code": "internal_error", "error_message": str(exc)[:500],
                        "finished_at": utcnow()} if final else {})))
            if final:
                self.bus.publish(TOPIC_DLQ, job["job_id"], {"kind": "job", "job_id": job["job_id"], "error": str(exc)})
        return True

    async def process(self, job: dict) -> None:
        jid = job["job_id"]
        bucket, key = parse_uri(job["input_uri"])
        data = await asyncio.to_thread(self.store.get_bytes, bucket, key)
        total = await asyncio.to_thread(pdf.page_count, data, job["input_kind"])
        with self.engine.begin() as conn:
            conn.execute(update(jobs).where(jobs.c.job_id == jid).values(pages_total=total))
        done = self._done_pages(jid)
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
        if not self.store.exists("silver-pages", page_key):
            await asyncio.to_thread(self.store.put_bytes, "silver-pages", page_key, png)
        image_uri = self.store.uri("silver-pages", page_key)
        last: PageError | None = None
        for attempt in range(self.cfg.page_attempts):
            token = await self.tokens.acquire()
            try:
                body = await self.infer(task=job["task_name"], image=png, tenant=job["tenant"], job_id=jid,
                                        page_no=page_no, image_uri=image_uri, options=opts)
                items = [{**r, "job_id": jid, "page_no": page_no, "model_version": body["model"]["version"],
                          "image_uri": image_uri} for r in body["results"]]
                self._record_page(jid, page_no, "done", {"items": items, "model": body["model"]}, None, attempt + 1)
                self._count_pages(job["tenant"])
                return
            except PageError as exc:
                last = exc
                if not exc.retryable:
                    break
            finally:
                self.tokens.release(token)
            await asyncio.sleep(self.cfg.retry_base_s * (2 ** attempt))
        self._record_page(jid, page_no, "failed", None, f"{last.code}: {last.message}" if last else "unknown",
                          self.cfg.page_attempts)
        self.bus.publish(TOPIC_DLQ, f"{jid}:{page_no}", {"kind": "page", "job_id": jid, "page_no": page_no,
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

"""同步推理编排（SPEC §10.1）。

Client → (cache) → admission/降级 → 插件 ServingPipeline（分阶段调用 Triton）→ 后处理 → response

约束
- FR-SERVE-01：同步路径不落对象存储、不写 PG；预测事件经非阻塞发布器旁路输出；
- FR-API-05 / FR-SERVE-10：总 deadline 2.8s，Triton 单次 ≤ 1.8s，任一阶段超时 → 504，不返回半成品；
- FR-SERVE-09：并发上限（交互 128 / 批 32）；FR-SERVE-11：降级分级打点并在响应头标记；
- 路由：按 doc_id 稳定分流（crc32 % 100 < weight），缓存 key 含 triton 版本（FR-SERVE-08）。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from dataclasses import dataclass, field

from biopulse_chem_ops.image import ImageError, decode_image
from biopulse_core.errors import ApiError
from biopulse_core.events import TOPIC_PREDICTION
from biopulse_core.ids import new_id
from biopulse_tasks import get_plugin

from . import metrics
from .backend import BackendError
from .cache import ResultCache
from .routes_cache import RouteCache, mock_route

API_DEADLINE_S = 2.8
TRITON_TIMEOUT_S = 1.8
LIMITS = {"interactive": 128, "batch": 32}


@dataclass
class Ctx:
    """插件 ServingPipeline 使用的受控上下文（biopulse_tasks.protocols.InferenceContext）。"""
    spec: object
    backend: object
    release: object
    priority: str
    options: dict
    deadline: float
    timings_ms: dict = field(default_factory=dict)

    def remaining_s(self) -> float:
        return self.deadline - time.monotonic()

    async def infer(self, triton_name: str, inputs: dict) -> dict:
        remaining = self.remaining_s()
        if remaining <= 0:
            raise TimeoutError
        stage = self.spec.runtime.stage_of(triton_name)
        t0 = time.perf_counter()
        out = await self.backend.infer(self.spec, triton_name, self.release.version_of(triton_name), inputs,
                                       priority=self.priority, timeout_s=min(TRITON_TIMEOUT_S, remaining))
        dt_s = time.perf_counter() - t0
        self.timings_ms[stage] = self.timings_ms.get(stage, 0) + int(dt_s * 1000)
        metrics.STAGE.labels(self.spec.task_type.value, stage).observe(dt_s)
        return out

    async def run_cpu(self, fn, *args):
        return await asyncio.to_thread(fn, *args)


class CircuitBreaker:
    """连续失败 N 次后开路 cooldown 秒：直接 503，避免把故障 Triton 压垮（L4）。"""

    def __init__(self, threshold: int = 5, cooldown_s: float = 5.0) -> None:
        self.threshold, self.cooldown_s = threshold, cooldown_s
        self.failures = 0
        self.open_until = 0.0

    def allow(self) -> bool:
        return time.monotonic() >= self.open_until

    def record(self, ok: bool) -> None:
        if ok:
            self.failures = 0
            return
        self.failures += 1
        if self.failures >= self.threshold:
            self.open_until = time.monotonic() + self.cooldown_s
            self.failures = 0


class Orchestrator:
    def __init__(self, *, specs, backend, routes: RouteCache, cache: ResultCache, publisher, spool=None,
                 mock: bool = False, limits: dict[str, int] | None = None) -> None:
        self.specs = specs
        self.backend = backend
        self.routes = routes
        self.cache = cache
        self.publisher = publisher
        self.spool = spool
        self.mock = mock
        self.limits = limits or dict(LIMITS)
        self.inflight = {k: 0 for k in self.limits}
        self.breaker = CircuitBreaker()

    # ---------------------------------------------------------------- 准入 / 降级
    def _admit(self, priority: str) -> str | None:
        limit = self.limits[priority]
        n = self.inflight[priority]
        if n >= limit:
            raise ApiError("rate_limited", "inference queue is full", retry_after=1,
                           details={"queue": priority, "use_async": priority == "batch"})
        ratio = n / limit
        if ratio >= 0.9 and priority == "batch":
            # L3：批请求转异步
            raise ApiError("rate_limited", "batch traffic shed; submit as async job", retry_after=2,
                           details={"degraded": "L3", "use_async": True})
        if ratio >= 0.7:
            return "L1"            # 降 beam
        return None

    def resolve_route(self, spec):
        cfg = self.routes.get(spec.model_key)
        if cfg is None:
            if self.mock:
                return mock_route(spec)
            raise ApiError("model_unavailable", f"no release serving task {spec.name}", retry_after=30)
        return cfg

    # ---------------------------------------------------------------- 主流程
    async def recognize(self, *, task: str, image_bytes: bytes, tenant: str, priority: str = "interactive",
                        options: dict | None = None, doc_id: str | None = None, no_cache: bool = False,
                        trace_id: str | None = None, job_id: str | None = None, page_no: int | None = None,
                        image_uri: str | None = None, request_id: str | None = None) -> tuple[dict, dict]:
        t_start = time.monotonic()
        request_id = request_id or new_id("req")
        options = dict(options or {})
        priority = priority if priority in self.limits else "interactive"
        try:
            spec = self.specs.get(task)
        except KeyError as exc:
            raise ApiError("not_found", f"unknown task {task}") from exc
        plugin = get_plugin(spec.task_type)
        if not self.breaker.allow():
            raise ApiError("model_unavailable", "inference backend unavailable (circuit open)", retry_after=5,
                           details={"degraded": "L4"})

        image_sha = hashlib.sha256(image_bytes).hexdigest()
        neg = self.cache.negative(image_sha)
        if neg:
            raise ApiError(neg["code"], neg["message"])

        cfg = self.resolve_route(spec)
        arm, release = cfg.pick(doc_id or image_sha)
        labels = dict(task_type=spec.task_type.value, model=spec.model_key, model_version=release.semantic_version,
                      tenant=tenant, arm=arm)

        degraded = self._admit(priority)
        if degraded == "L1":
            options["beam"] = 1
            metrics.DEGRADED.labels(spec.model_key, arm, "L1").inc()
        options_hash = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
        cache_key = ResultCache.key(spec.name, image_sha, release.cache_tag(), spec.input.preprocess, options_hash)

        headers = {"X-Request-Id": request_id, "X-Model-Version": release.semantic_version,
                   "X-Runtime": release.runtime}
        if not no_cache:
            hit = self.cache.get(cache_key)
            if hit is not None:
                body = {**hit, "request_id": request_id, "cached": True}
                headers["X-Cache"] = "hit"
                headers["X-Elapsed-Ms"] = str(int((time.monotonic() - t_start) * 1000))
                metrics.REQUESTS.labels(route="infer", status="200", **labels).inc()
                return body, headers

        self.inflight[priority] += 1
        metrics.INFLIGHT.labels(priority).set(self.inflight[priority])
        try:
            queue_ms = int((time.monotonic() - t_start) * 1000)
            metrics.QUEUE_WAIT.labels(priority).observe(queue_ms / 1000)
            ctx = Ctx(spec=spec, backend=self.backend, release=release, priority=priority, options=options,
                      deadline=t_start + API_DEADLINE_S, timings_ms={"queue": queue_ms})
            try:
                t0 = time.perf_counter()
                image = await asyncio.to_thread(decode_image, image_bytes)
                ctx.timings_ms["decode"] = int((time.perf_counter() - t0) * 1000)
            except ImageError as exc:
                self.cache.set_negative(image_sha, exc.code, str(exc))
                raise ApiError(exc.code, str(exc)) from exc
            try:
                results = await asyncio.wait_for(plugin.serving(spec).run(ctx, image), timeout=ctx.remaining_s())
                self.breaker.record(True)
            except TimeoutError as exc:
                raise ApiError("inference_timeout", "inference deadline exceeded") from exc
            except BackendError as exc:
                self.breaker.record(False)
                if exc.timeout:
                    raise ApiError("inference_timeout", "triton timeout") from exc
                raise ApiError("model_unavailable", "inference backend error", retry_after=2) from exc
        finally:
            self.inflight[priority] -= 1
            metrics.INFLIGHT.labels(priority).set(self.inflight[priority])

        for r in results:
            r["item_id"] = new_id("it")
            if degraded:
                r.setdefault("warnings", []).append("beam_reduced" if degraded == "L1" else "degraded")
        total_ms = int((time.monotonic() - t_start) * 1000)
        ctx.timings_ms["total"] = total_ms
        body = {"request_id": request_id, "task_type": spec.task_type.value,
                "model": {"name": spec.model_key, "version": release.semantic_version, "runtime": release.runtime},
                "cached": False, "degraded": degraded, "results": results, "timings_ms": ctx.timings_ms,
                "image_sha256": image_sha}
        if not degraded:          # 降级结果不进缓存，避免把低质量结果固化
            self.cache.set(cache_key, {k: v for k, v in body.items() if k != "request_id"})
        headers.update({"X-Cache": "miss", "X-Elapsed-Ms": str(total_ms)})
        if degraded:
            headers["X-Degraded"] = degraded

        metrics.REQUESTS.labels(route="infer", status="200", **labels).inc()
        metrics.LATENCY.labels("infer", labels["task_type"], labels["model"], labels["model_version"], arm).observe(
            total_ms / 1000)
        self._emit(spec, release, arm, tenant, results, image_bytes, image_sha, trace_id, job_id, page_no, total_ms,
                   image_uri)
        return body, headers

    # ---------------------------------------------------------------- 旁路：事件 + 复核图像
    def _emit(self, spec, release, arm, tenant, results, image_bytes, image_sha, trace_id, job_id, page_no,
              latency_ms, image_uri=None) -> None:
        threshold = spec.review.confidence_threshold
        need_image = False
        for r in results:
            conf = float(r.get("confidence", 0.0))
            metrics.CONFIDENCE.labels(spec.task_type.value, spec.model_key, arm).observe(conf)
            if "valid" in r:
                metrics.RDKIT_VALID.labels(spec.model_key, arm, "valid" if r["valid"] else "invalid").inc()
            audit = random.random() < spec.review.audit_sample_rate   # noqa: S311 - 抽样不是安全用途
            review = conf < threshold or r.get("valid") is False or audit
            need_image = need_image or review
            self.publisher.publish_nowait(TOPIC_PREDICTION, r["item_id"], {
                "item_id": r["item_id"], "tenant": tenant, "task": spec.name, "task_type": spec.task_type.value,
                "model": spec.model_key, "model_version": release.semantic_version, "release_id": release.release_id,
                "arm": arm, "prediction": r, "confidence": conf, "latency_ms": latency_ms, "trace_id": trace_id,
                "image_sha256": image_sha, "image_uri": image_uri, "job_id": job_id, "page_no": page_no,
                "review_reason": ("audit" if audit else "low_confidence" if conf < threshold
                                  else "invalid" if r.get("valid") is False else None),
            })
        # 待复核样本的原图在响应返回后异步落 bronze（不在请求关键路径上，FR-SERVE-01）
        if need_image and self.spool is not None and image_uri is None:
            self.spool.submit(image_sha, image_bytes)

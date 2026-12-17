"""ocsr-api 应用工厂。

统一错误结构 `{code, message, request_id, retryable, details}`（SPEC §5.1）；
每个响应带 `X-Request-Id`；透传 `traceparent`。
"""

from __future__ import annotations

import logging
import os
import random
import time
from contextlib import asynccontextmanager

from biopulse_core.config import Settings
from biopulse_core.errors import ApiError
from biopulse_core.ids import new_id
from biopulse_core.logjson import setup_logging
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import metrics
from .routers import (
    admin,
    code_runs,
    datasets,
    infer,
    jobs,
    model_services,
    notebooks,
    review,
    run_datasets,
    scheduling,
    uploads,
    workspaces,
)
from .state import AppState, build_state

log = logging.getLogger("ocsr-api")

_HTTP_TO_CODE = {400: "invalid_request", 401: "unauthenticated", 403: "forbidden", 404: "not_found",
                 405: "invalid_request", 409: "conflict", 413: "payload_too_large", 422: "validation_failed",
                 429: "rate_limited", 503: "dependency_unavailable"}


def create_app(settings: Settings | None = None, state: AppState | None = None) -> FastAPI:
    settings = settings or Settings.from_env("ocsr-api")
    settings.assert_safe()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bp = state or build_state(settings)
        background = code_runs.start_background(app.state.bp, model_services.sync_all)
        yield
        background.set()
        app.state.bp.close()

    app = FastAPI(title="BioPulse API", version="1.0.0", lifespan=lifespan,
                  description="BioPulse 多任务 ML 平台公共 API（SPEC §5）。")
    origins = [o for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["*"],
                       allow_headers=["*"], expose_headers=["X-Request-Id", "X-Model-Version", "X-Cache",
                                                            "X-Elapsed-Ms", "X-Degraded", "Retry-After",
                                                            "X-RateLimit-Limit", "X-RateLimit-Remaining"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or new_id("req")
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-Id"] = rid
        elapsed = int((time.perf_counter() - t0) * 1000)
        if response.status_code >= 400 or random.random() < 0.01:   # noqa: S311 - INFO 采样 1%，错误 100%
            p = getattr(request.state, "principal", None)
            log.log(logging.WARNING if response.status_code >= 500 else logging.INFO, "request",
                    extra={"request_id": rid, "status": response.status_code, "elapsed_ms": elapsed,
                           "tenant": getattr(p, "tenant", None), "trace_id": request.headers.get("traceparent")})
        return response

    def _error(request: Request, err: ApiError) -> JSONResponse:
        rid = getattr(request.state, "request_id", new_id("req"))
        headers = dict(err.headers)
        if err.retry_after is not None:
            headers["Retry-After"] = str(err.retry_after)
        headers["X-Request-Id"] = rid
        metrics.REQUESTS.labels(request.url.path.split("/")[2] if request.url.path.count("/") > 1 else "root",
                                str(err.status), "", "", "", getattr(getattr(request.state, "principal", None),
                                                                     "tenant", ""), "").inc()
        return JSONResponse(err.body(rid), status_code=err.status, headers=headers)

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return _error(request, exc)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return _error(request, ApiError("validation_failed", "request validation failed",
                                        details={"errors": exc.errors()[:20]}))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        code = _HTTP_TO_CODE.get(exc.status_code, "internal_error")
        return _error(request, ApiError(code, str(exc.detail)))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error", extra={"request_id": getattr(request.state, "request_id", None)})
        return _error(request, ApiError("internal_error", "internal error"))

    @app.get("/healthz", response_class=PlainTextResponse, tags=["ops"])
    def healthz():
        return "ok"

    @app.get("/readyz", tags=["ops"])
    async def readyz(request: Request):
        st: AppState = request.app.state.bp
        checks = {}
        try:
            st.redis.ping()
            checks["redis"] = True
        except Exception:  # noqa: BLE001
            checks["redis"] = False
        checks["backend"] = await st.orchestrator.backend.ready()
        ok = checks["backend"]           # Redis 不可用时降级为本地兜底，不判 not ready（SPEC §13.1）
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    def prom(request: Request):
        metrics.EVENTS_DROPPED.set(request.app.state.bp.publisher.dropped)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    for r in (infer.router, jobs.router, uploads.router, review.router, admin.router, datasets.router,
              scheduling.router, workspaces.router, notebooks.router, code_runs.router, model_services.router,
              run_datasets.router):
        app.include_router(r)
    return app


def main() -> None:  # pragma: no cover
    import uvicorn

    setup_logging("ocsr-api")
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", "8080")),  # noqa: S104
                proxy_headers=True)


if __name__ == "__main__":  # pragma: no cover
    main()

"""独立的 ONNX 推理服务（C-40，Deployment `ocsr-infer`）：从 API 里拆出来的 GPU 部分。

API 只用 CPU、一直运行；这个服务按需启动（见 on_demand.py），空闲时缩到 0，不占显存。
模型仓库与 API 原来的本地后端相同（`{name}/{version}/model.onnx`），动态微批也原样保留。

协议（只在集群内使用）：
- POST /v1/infer/{name}/{version}：请求体和响应体都是 numpy `.npz`（不允许 pickle）；
  头 X-Priority（interactive / batch）、X-Timeout-Ms、X-Max-Batch。
- POST /v1/prewarm：{"models": [[name, version], ...]}，加载会话（CUDA 冷加载近 10 秒，不能放在请求里）。
- GET /health：就绪且 CUDA 可用时 200；`active` = 有在途请求。

启动：uvicorn ocsr_api.infer_server:app --port 8090
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from .backend import NPZ, BackendError, OnnxLocalBackend, pack, unpack


class Prewarm(BaseModel):
    models: list[tuple[str, int]] = Field(default_factory=list, max_length=64)


def create_app(backend: OnnxLocalBackend | None = None) -> FastAPI:
    be = backend or OnnxLocalBackend(os.environ.get("MODEL_REPOSITORY", "/models"))
    app = FastAPI(title="BioPulse ONNX inference", docs_url=None, redoc_url=None)
    inflight = {"n": 0}

    @app.get("/health")
    async def health():
        return {"ok": True, "active": inflight["n"] > 0, "sessions": sorted(be.stats["providers"]),
                "batches": be.stats["batches"], "items": be.stats["items"]}

    @app.post("/v1/prewarm")
    async def prewarm(body: Prewarm):
        failed = {}
        for name, version in body.models:
            try:
                await asyncio.to_thread(be._session, name, version)
            except BackendError as exc:
                failed[f"{name}:{version}"] = str(exc)
        return {"loaded": sorted(be.stats["providers"]), "failed": failed}

    @app.post("/v1/infer/{name}/{version}")
    async def infer(name: str, version: int, request: Request):
        h = request.headers
        timeout_s = max(0.05, int(h.get("x-timeout-ms") or 2800) / 1000)
        spec = SimpleNamespace(runtime=SimpleNamespace(max_batch=int(h.get("x-max-batch") or 64)))
        try:
            inputs = unpack(await request.body())
        except (ValueError, OSError) as exc:
            raise HTTPException(400, f"bad npz body: {exc}") from exc
        inflight["n"] += 1
        try:
            out = await be.infer(spec, name, version, inputs, priority=h.get("x-priority") or "batch",
                                 timeout_s=timeout_s)
        except BackendError as exc:
            if exc.timeout:
                raise HTTPException(504, str(exc)) from exc
            raise HTTPException(404 if "not found" in str(exc) else 500, str(exc)) from exc
        finally:
            inflight["n"] -= 1
        return Response(pack(out), media_type=NPZ)

    return app


def __getattr__(name: str):  # uvicorn ocsr_api.infer_server:app —— 只有真正启动服务时才建后端（要 GPU）
    if name == "app":
        return create_app()
    raise AttributeError(name)

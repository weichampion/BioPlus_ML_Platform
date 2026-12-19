"""逐页推理调用方式。

- `HttpPageInferencer`（生产）：以服务账号调用 ocsr-api 的同步接口，`X-Request-Priority: batch`；
- `LocalPageInferencer`（开发/测试）：进程内直接使用 Orchestrator。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx


@dataclass
class PageError(Exception):
    code: str
    message: str
    retryable: bool
    starting: float = 0.0           # > 0：按需推理服务正在启动（C-40），这么多秒后再试，不算失败次数


class HttpPageInferencer:  # pragma: no cover - 需要运行中的 API
    def __init__(self, base_url: str, credentials: dict[str, str], timeout_s: float = 30.0,
                 max_connections: int = 256) -> None:
        limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=min(64, max_connections))
        self.client = httpx.AsyncClient(base_url=base_url, timeout=timeout_s, limits=limits,
                                        headers={**credentials, "X-Request-Priority": "batch"})

    async def __call__(self, *, task, image, tenant, job_id, page_no, image_uri, options):
        r = await self.client.post(
            f"/v1/tasks/{task}/infer", files={"image": ("page.png", image, "image/png")},
            data={"options": json.dumps(options)} if options else None,
            headers={"X-Tenant": tenant, "X-Job-Id": job_id, "X-Page-No": str(page_no), "X-Image-Uri": image_uri,
                     "X-Doc-Id": f"{job_id}:{page_no}"})
        if r.status_code == 200:
            return r.json()
        try:
            err = r.json()
        except ValueError:
            err = {"code": "internal_error", "message": r.text[:200], "retryable": True}
        starting = float(r.headers.get("retry-after") or 15) if (err.get("details") or {}).get("starting") else 0.0
        raise PageError(err.get("code", "internal_error"), err.get("message", ""), bool(err.get("retryable")),
                        starting)


class LocalPageInferencer:
    def __init__(self, orchestrator) -> None:
        self.orch = orchestrator

    async def __call__(self, *, task, image, tenant, job_id, page_no, image_uri, options):
        from biopulse_core.errors import ApiError  # noqa: PLC0415

        try:
            body, _ = await self.orch.recognize(task=task, image_bytes=image, tenant=tenant, priority="batch",
                                                options=options, doc_id=f"{job_id}:{page_no}", job_id=job_id,
                                                page_no=page_no, image_uri=image_uri)
            return body
        except ApiError as exc:
            starting = float(exc.retry_after or 15) if exc.details.get("starting") else 0.0
            raise PageError(exc.code, exc.message, exc.retryable, starting) from exc

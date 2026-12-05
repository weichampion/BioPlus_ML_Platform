"""同步识别（SPEC §5.3）。

- `POST /v1/ocr/structure`：OCSR 单图（契约端点）；
- `POST /v1/tasks/{task}/infer`：任意 TaskSpec 的单图同步推理（新增任务不改路由代码，FR-TASK-06 验收）。
"""

from __future__ import annotations

import json

from biopulse_core.errors import ApiError
from fastapi import APIRouter, Depends, File, Form, Header, Request, UploadFile
from fastapi.responses import JSONResponse

from ..auth import Principal
from ..deps import get_state, principal
from ..idempotency import fingerprint
from ..state import AppState

router = APIRouter(tags=["inference"])
MAX_IMAGE_BYTES = 20 * 1024 * 1024


async def read_limited(upload: UploadFile, limit: int) -> bytes:
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise ApiError("payload_too_large", f"file exceeds {limit} bytes")
    return data


def parse_options(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        opts = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ApiError("invalid_request", "options must be a JSON object") from exc
    if not isinstance(opts, dict):
        raise ApiError("invalid_request", "options must be a JSON object")
    if "beam" in opts and not (isinstance(opts["beam"], int) and 1 <= opts["beam"] <= 5):
        raise ApiError("invalid_request", "beam must be 1..5")
    return opts


async def _infer(task: str, request: Request, image: UploadFile, options: str | None, p: Principal, st: AppState,
                 priority: str, idem_key: str | None, no_cache: bool, doc_id: str | None) -> JSONResponse:
    if priority not in ("interactive", "batch"):
        raise ApiError("invalid_request", "X-Request-Priority must be interactive|batch")
    data = await read_limited(image, MAX_IMAGE_BYTES)
    opts = parse_options(options)
    decision = st.quota.enforce_rate(p.tenant, priority)
    fp = fingerprint(task, data, json.dumps(opts, sort_keys=True))
    if idem_key:
        replay = st.idem.begin(p.tenant, f"infer:{task}", idem_key, fp)
        if replay:
            return JSONResponse(replay.body, status_code=replay.status,
                                headers={**replay.headers, "X-Idempotent-Replay": "true"})
    # job-worker（服务账号）逐页调用时透传任务上下文，用于预测事件与复核队列关联原页图
    job_ctx = {}
    if p.has("service"):
        page = request.headers.get("x-page-no")
        job_ctx = {"job_id": request.headers.get("x-job-id"), "page_no": int(page) if page else None,
                   "image_uri": request.headers.get("x-image-uri")}
    try:
        body, headers = await st.orchestrator.recognize(
            task=task, image_bytes=data, tenant=p.tenant, priority=priority, options=opts, doc_id=doc_id,
            no_cache=no_cache, trace_id=request.headers.get("traceparent"), request_id=request.state.request_id,
            **job_ctx)
    except ApiError as exc:
        if idem_key:
            st.idem.release(p.tenant, f"infer:{task}", idem_key)
        exc.headers = {**decision.headers(), **exc.headers}
        raise
    headers.update(decision.headers())
    if idem_key:
        st.idem.complete(p.tenant, f"infer:{task}", idem_key, fp, 200, body, headers)
    return JSONResponse(body, headers=headers)


@router.post("/v1/ocr/structure")
async def recognize_structure(
    request: Request,
    image: UploadFile = File(..., description="PNG/JPEG/TIFF ≤ 20MB / ≤ 40MP"),
    options: str | None = Form(default=None, description='JSON，如 {"beam":3,"mode":"page"}'),
    idempotency_key: str | None = Header(default=None),
    x_request_priority: str = Header(default="interactive"),
    x_no_cache: bool = Header(default=False),
    x_doc_id: str | None = Header(default=None),
    p: Principal = Depends(principal),
    st: AppState = Depends(get_state),
):
    return await _infer("ocsr", request, image, options, p, st, x_request_priority, idempotency_key, x_no_cache,
                        x_doc_id)


@router.post("/v1/tasks/{task}/infer")
async def infer_task(
    task: str,
    request: Request,
    image: UploadFile = File(...),
    options: str | None = Form(default=None),
    idempotency_key: str | None = Header(default=None),
    x_request_priority: str = Header(default="interactive"),
    x_no_cache: bool = Header(default=False),
    x_doc_id: str | None = Header(default=None),
    p: Principal = Depends(principal),
    st: AppState = Depends(get_state),
):
    return await _infer(task, request, image, options, p, st, x_request_priority, idempotency_key, x_no_cache,
                        x_doc_id)

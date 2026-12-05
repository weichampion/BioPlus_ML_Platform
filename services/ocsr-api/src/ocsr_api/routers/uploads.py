"""预签名上传（SPEC §4.3：先 presign，再直传 MinIO，最后 complete）。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re

from biopulse_core.errors import ApiError
from biopulse_core.ids import new_id
from biopulse_core.storage import LocalObjectStore, content_key
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..auth import Principal
from ..deps import get_state, principal
from ..state import AppState
from .jobs import MAX_PDF_BYTES, sniff_kind

router = APIRouter(tags=["uploads"])
TTL_S = 24 * 3600


class PresignBody(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = "application/octet-stream"
    size: int = Field(gt=0, le=MAX_PDF_BYTES)


@router.post("/v1/uploads/presign")
def presign(body: PresignBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    upload_id = new_id("up")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", body.filename)[-100:]
    key = f"{p.tenant}/{upload_id}/{safe}"
    signed = st.store.presign_put("uploads", key, expires=900, content_type=body.content_type)
    st.redis.set(f"upload:{p.tenant}:{upload_id}", json.dumps(
        {"state": "pending", "key": key, "size": body.size, "content_type": body.content_type}), ex=TTL_S)
    return {"upload_id": upload_id, **signed}


@router.post("/v1/uploads/{upload_id}/complete")
async def complete(upload_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    raw = st.redis.get(f"upload:{p.tenant}:{upload_id}")
    if not raw:
        raise ApiError("not_found", "upload not found or expired")
    rec = json.loads(raw)
    if rec["state"] == "completed":
        return {"upload_id": upload_id, "sha256": rec["sha256"], "size": rec["size"], "kind": rec["kind"]}
    if not st.store.exists("uploads", rec["key"]):
        raise ApiError("conflict", "object not uploaded yet")
    data = await asyncio.to_thread(st.store.get_bytes, "uploads", rec["key"])
    if len(data) != rec["size"]:
        raise ApiError("conflict", f"size mismatch: declared {rec['size']} got {len(data)}")
    kind = sniff_kind(data)
    sha = hashlib.sha256(data).hexdigest()
    bronze_key = content_key(sha, "pdf" if kind == "pdf" else "", "inputs")   # FR-DATA-01 内容寻址
    if not st.store.exists("bronze", bronze_key):
        await asyncio.to_thread(st.store.put_bytes, "bronze", bronze_key, data)
    rec.update(state="completed", sha256=sha, kind=kind, bronze_key=bronze_key)
    st.redis.set(f"upload:{p.tenant}:{upload_id}", json.dumps(rec), ex=TTL_S)
    return {"upload_id": upload_id, "sha256": sha, "size": len(data), "kind": kind}


# ---- dev：本地对象存储的预签名端点（生产直连 MinIO，不经过 API）----
def _local(st: AppState) -> LocalObjectStore:
    if not isinstance(st.store, LocalObjectStore):
        raise ApiError("not_found", "dev object endpoint disabled")
    return st.store


@router.put("/dev-objects/{bucket}/{key:path}", include_in_schema=False)
async def dev_put(bucket: str, key: str, request: Request, exp: int = Query(...), sig: str = Query(...),
                  st: AppState = Depends(get_state)):
    store = _local(st)
    if not store.verify_presigned("PUT", bucket, key, exp, sig):
        raise ApiError("forbidden", "bad signature")
    data = await request.body()
    if len(data) > MAX_PDF_BYTES:
        raise ApiError("payload_too_large", "object too large")
    store.put_bytes(bucket, key, data, overwrite=True)
    return Response(status_code=200)


@router.get("/dev-objects/{bucket}/{key:path}", include_in_schema=False)
def dev_get(bucket: str, key: str, exp: int = Query(...), sig: str = Query(...), st: AppState = Depends(get_state)):
    store = _local(st)
    if not store.verify_presigned("GET", bucket, key, exp, sig):
        raise ApiError("forbidden", "bad signature")
    try:
        return Response(store.get_bytes(bucket, key), media_type="application/octet-stream")
    except FileNotFoundError as exc:
        raise ApiError("not_found", "object not found") from exc

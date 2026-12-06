"""异步任务（SPEC §5.4 / §6.2 / FR-API-01..03 / FR-SERVE-02）。

任务状态以 PG 为准（FR-API-04：API 重启不影响进行中任务）；`biopulse.job.created` 事件只用于唤醒与下游消费。
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json

from biopulse_core.audit import write_audit
from biopulse_core.errors import ApiError
from biopulse_core.events import TOPIC_JOB_CREATED
from biopulse_core.ids import new_id
from biopulse_core.scheduling import USER_PRIORITIES
from biopulse_core.schema import jobs, webhooks
from biopulse_core.storage import content_key, parse_uri
from biopulse_tasks import get_plugin
from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, HttpUrl
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError

from ..auth import Principal
from ..deps import get_state, principal
from ..idempotency import fingerprint
from ..state import AppState
from .infer import parse_options

router = APIRouter(tags=["jobs"])
MAX_PDF_BYTES = 200 * 1024 * 1024
TERMINAL = {"succeeded", "failed", "canceled"}


def sniff_kind(data: bytes) -> str:
    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff" or data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image"
    raise ApiError("invalid_request", "file must be a PDF or PNG/JPEG/TIFF image")


def job_view(row: dict) -> dict:
    def iso(v):
        return v.isoformat() if v is not None else None
    done = row["status"] == "succeeded"
    return {
        "job_id": row["job_id"], "task": row["task_name"], "task_type": row["task_type"], "status": row["status"],
        "partial": bool(row["partial"]),
        "progress": {"pages_total": row["pages_total"], "pages_done": row["pages_done"],
                     "pages_failed": row["pages_failed"], "items_found": row["items_found"]},
        "created_at": iso(row["created_at"]), "started_at": iso(row["started_at"]),
        "finished_at": iso(row["finished_at"]), "cancel_requested": bool(row["cancel_requested"]),
        "error": {"code": row["error_code"], "message": row["error_message"]} if row["error_code"] else None,
        "results_url": f"/v1/jobs/{row['job_id']}/results" if done else None,
        "poll_url": f"/v1/jobs/{row['job_id']}",
        "priority": row.get("priority") or "normal",
        "scheduling": {"paused_count": int(row.get("paused_count") or 0), "pause_reason": row.get("pause_reason"),
                       "last_paused_at": iso(row.get("last_paused_at")),
                       "pausing": bool(row.get("preempt_requested"))},
    }


def get_job(st: AppState, p: Principal, job_id: str) -> dict:
    with st.engine.connect() as conn:
        row = conn.execute(select(jobs).where(jobs.c.job_id == job_id, jobs.c.tenant == p.tenant)).mappings().first()
    if row is None:
        raise ApiError("not_found", "job not found")
    return dict(row)


class CreateJobJson(BaseModel):
    upload_id: str
    task: str = "ocsr"
    options: dict = Field(default_factory=dict)
    webhook_url: HttpUrl | None = None
    priority: str = "normal"


def check_priority(priority: str) -> str:
    """用户可选 low / normal / high；urgent 只能通过加急申请经管理员审批获得（C-21）。"""
    if priority == "urgent":
        raise ApiError("forbidden", "urgent priority requires an approved expedite request (POST /v1/preemptions)")
    if priority not in USER_PRIORITIES:
        raise ApiError("invalid_request", f"priority must be one of {list(USER_PRIORITIES)}")
    return priority


@router.post("/v1/jobs", status_code=202)
async def create_job(request: Request, idempotency_key: str | None = Header(default=None),
                     p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """multipart（file + task + options）或 JSON（upload_id，来自预签名直传）。"""
    st.quota.enforce_rate(p.tenant, "batch")
    q = st.quota.quota(p.tenant)
    if st.quota.pages_used(p.tenant) >= q.daily_pages:
        raise ApiError("quota_exceeded", "daily page quota exhausted", retry_after=3600)
    queued = st.scheduler.tenant_queued(p.tenant)
    if queued >= q.max_queued_jobs:                     # 排队背压：提交过多时拒绝而不是无限堆积
        raise ApiError("rate_limited", "too many queued jobs for this tenant", retry_after=30,
                       details={"queued": queued, "max_queued_jobs": q.max_queued_jobs, "reason": "queue_full"})
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("multipart/form-data"):
        if int(request.headers.get("content-length") or 0) > MAX_PDF_BYTES + 1024 * 1024:
            raise ApiError("payload_too_large", "PDF exceeds 200MB")
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise ApiError("invalid_request", "missing file")
        data = await upload.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise ApiError("payload_too_large", "PDF exceeds 200MB")
        task = str(form.get("task") or "ocsr")
        options = parse_options(form.get("options"))
        webhook = form.get("webhook_url") or None
        priority = check_priority(str(form.get("priority") or "normal"))
        kind = sniff_kind(data)
        key = content_key(hashlib.sha256(data).hexdigest(), "pdf" if kind == "pdf" else "", "inputs")
        if not st.store.exists("bronze", key):
            await asyncio.to_thread(st.store.put_bytes, "bronze", key, data)
        sha = key.rsplit("/", 1)[-1].split(".")[0]
    else:
        body = CreateJobJson.model_validate(await request.json())
        up = st.redis.get(f"upload:{p.tenant}:{body.upload_id}")
        if not up:
            raise ApiError("not_found", "upload not found or expired")
        up = json.loads(up)
        if up.get("state") != "completed":
            raise ApiError("conflict", "upload is not completed")
        task, options, webhook = body.task, body.options, (str(body.webhook_url) if body.webhook_url else None)
        priority = check_priority(body.priority)
        key, sha, kind = up["bronze_key"], up["sha256"], up["kind"]
    try:
        spec = st.specs.get(task)
    except KeyError as exc:
        raise ApiError("not_found", f"unknown task {task}") from exc

    fp = fingerprint(task, sha, json.dumps(options, sort_keys=True))
    job_id = new_id("job")
    values = dict(job_id=job_id, tenant=p.tenant, task_type=spec.task_type.value, task_name=spec.name,
                  status="queued", idempotency_key=idempotency_key, request_sha256=fp,
                  input_uri=st.store.uri("bronze", key), input_sha256=sha, input_kind=kind, options=options,
                  webhook_url=webhook, created_by=p.sub, priority=priority)
    try:
        with st.engine.begin() as conn:
            conn.execute(insert(jobs).values(**values))
            write_audit(conn, actor=p.sub, tenant=p.tenant, action="job.create", resource=job_id,
                        detail={"task": task, "kind": kind})
    except IntegrityError:
        # FR-API-01：同 Idempotency-Key 返回同一个 job
        with st.engine.connect() as conn:
            row = conn.execute(select(jobs).where(jobs.c.tenant == p.tenant,
                                                  jobs.c.idempotency_key == idempotency_key)).mappings().first()
        if row is None:
            raise
        if row["request_sha256"] != fp:
            raise ApiError("conflict", "Idempotency-Key reused with a different request") from None
        return JSONResponse({"job_id": row["job_id"], "status": row["status"],
                             "poll_url": f"/v1/jobs/{row['job_id']}"}, status_code=202,
                            headers={"X-Idempotent-Replay": "true"})
    st.publisher.publish_nowait(TOPIC_JOB_CREATED, job_id, {"job_id": job_id, "tenant": p.tenant, "task": task})
    return {"job_id": job_id, "status": "queued", "poll_url": f"/v1/jobs/{job_id}", "estimated_seconds": None,
            "priority": priority, "queue": st.scheduler.queue_position(job_id)}


@router.get("/v1/jobs")
def list_jobs(status: str | None = None, limit: int = Query(20, ge=1, le=100), cursor: str | None = None,
              p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    q = select(jobs).where(jobs.c.tenant == p.tenant).order_by(jobs.c.job_id.desc()).limit(limit)
    if status:
        q = q.where(jobs.c.status == status)
    if cursor:
        q = q.where(jobs.c.job_id < cursor)
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(q).mappings()]
    return {"items": [job_view(r) for r in rows], "next_cursor": rows[-1]["job_id"] if len(rows) == limit else None}


@router.get("/v1/jobs/{job_id}")
def get_job_status(job_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    view = job_view(get_job(st, p, job_id))
    view["queue"] = st.scheduler.queue_position(job_id)      # 排队位置 / 容量 / 租户并发上限
    return view


@router.delete("/v1/jobs/{job_id}", status_code=202)
def cancel_job(job_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """FR-JOB-03：worker 在调度每一页前检查取消标记（≤ 5s 停止调度新页）。"""
    row = get_job(st, p, job_id)
    if row["status"] in TERMINAL:
        raise ApiError("conflict", f"job already {row['status']}")
    with st.engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.job_id == job_id, jobs.c.status == "queued")
                     .values(status="canceled", cancel_requested=True, finished_at=dt.datetime.now(dt.UTC)))
        conn.execute(update(jobs).where(jobs.c.job_id == job_id, jobs.c.status == "running")
                     .values(cancel_requested=True))
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="job.cancel", resource=job_id)
    return {"job_id": job_id, "status": "canceling"}


@router.get("/v1/jobs/{job_id}/results")
def job_results(job_id: str, format: str = Query("jsonl", pattern="^(jsonl|csv|sdf)$"),
                p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    row = get_job(st, p, job_id)
    if row["status"] != "succeeded" or not row["results_uri"]:
        raise ApiError("conflict", f"job is {row['status']}")
    plugin = get_plugin(row["task_type"])
    if format not in plugin.export_formats():
        raise ApiError("invalid_request", f"{row['task_type']} supports {plugin.export_formats()}")
    bucket, key = parse_uri(row["results_uri"])
    raw = st.store.get_bytes(bucket, key)
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    data, media = plugin.export_rows(rows, format)
    with st.engine.begin() as conn:   # FR-SEC-02：导出记录操作人、时间、范围
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="job.export", resource=job_id,
                    detail={"format": format, "rows": len(rows)})
    return Response(data, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{job_id}.{format}"'})


@router.get("/v1/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request, p: Principal = Depends(principal),
                     st: AppState = Depends(get_state)):
    """SSE 进度流（JobProgress 组件）；断线后客户端重连即可继续（AC-WEB-03）。"""
    get_job(st, p, job_id)

    async def gen():
        last = None
        while True:
            if await request.is_disconnected():
                return
            view = job_view(await asyncio.to_thread(get_job, st, p, job_id))
            payload = json.dumps(view)
            if payload != last:
                yield f"event: progress\ndata: {payload}\n\n"
                last = payload
            if view["status"] in TERMINAL:
                return
            await asyncio.sleep(1.0)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


class WebhookBody(BaseModel):
    url: HttpUrl
    secret: str = Field(min_length=16, max_length=256)
    events: list[str] = Field(default_factory=lambda: ["job.finished"])


@router.post("/v1/webhooks", status_code=201)
def register_webhook(body: WebhookBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """FR-API-02：回调带 HMAC 签名（X-BioPulse-Signature），重试 3 次指数退避（job-worker 执行）。"""
    if body.url.scheme != "https" and st.settings.is_production_like():
        raise ApiError("invalid_request", "webhook url must be https")
    wid = new_id("wh")
    with st.engine.begin() as conn:
        conn.execute(insert(webhooks).values(webhook_id=wid, tenant=p.tenant, url=str(body.url), secret=body.secret,
                                             events=body.events))
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="webhook.create", resource=wid,
                    detail={"url": str(body.url)})
    return {"webhook_id": wid}

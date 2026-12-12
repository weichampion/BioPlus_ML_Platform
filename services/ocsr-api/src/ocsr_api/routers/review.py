"""复核队列与反馈（SPEC §7.7 / FR-PROD-03 / FR-DATA-15/16 / FR-WEB-02）。"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from biopulse_core.audit import write_audit
from biopulse_core.db import utcnow
from biopulse_core.errors import ApiError
from biopulse_core.events import TOPIC_FEEDBACK
from biopulse_core.schema import labels, review_items
from biopulse_tasks import get_plugin
from biopulse_tasks.validation import validate
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import and_, func, insert, or_, select, update

from ..auth import Principal, require
from ..deps import get_state, principal
from ..label_studio import LabelStudioBridge, LabelStudioError
from ..spool import review_image_key
from ..state import AppState

router = APIRouter(tags=["review"])
REVIEWERS = ("annotator", "ml-engineer", "admin")
CLAIM_TTL = dt.timedelta(minutes=30)


def item_view(row: dict, st: AppState, with_image: bool = False) -> dict:
    out = {k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in row.items()}
    if with_image and row.get("image_uri"):
        bucket, _, key = row["image_uri"].partition("://")[2].partition("/")
        if st.store.exists(bucket, key):
            out["image_url"] = st.store.presign_get(bucket, key)
    return out


@router.get("/v1/review/items")
def list_items(status: str = "pending", task: str | None = None, source: str | None = None,
               min_conf: float | None = Query(None, ge=0, le=1), max_conf: float | None = Query(None, ge=0, le=1),
               limit: int = Query(50, ge=1, le=200), cursor: str | None = None,
               p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *REVIEWERS)
    q = (select(review_items).where(review_items.c.tenant == p.tenant)
         .order_by(review_items.c.item_id.desc()).limit(limit))
    if status != "all":
        q = q.where(review_items.c.status == status)
    if task:
        q = q.where(review_items.c.task_name == task)
    if source:
        q = q.where(review_items.c.source == source)
    if min_conf is not None:
        q = q.where(review_items.c.confidence >= min_conf)
    if max_conf is not None:
        q = q.where(review_items.c.confidence <= max_conf)
    if cursor:
        q = q.where(review_items.c.item_id < cursor)
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(q).mappings()]
        counts = dict(conn.execute(select(review_items.c.status, func.count()).where(
            review_items.c.tenant == p.tenant).group_by(review_items.c.status)).all())
    return {"items": [item_view(r, st) for r in rows], "counts": counts,
            "next_cursor": rows[-1]["item_id"] if len(rows) == limit else None}


class ClaimBody(BaseModel):
    limit: int = Field(20, ge=1, le=100)
    task: str | None = None


@router.post("/v1/review/items/claim")
def claim(body: ClaimBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """批量领取：pending 或领取超时（30min）的条目。"""
    require(p, *REVIEWERS)
    now = utcnow()
    claimable = or_(review_items.c.status == "pending",
                    and_(review_items.c.status == "claimed", review_items.c.claimed_at < now - CLAIM_TTL))
    with st.engine.begin() as conn:
        q = select(review_items.c.item_id).where(review_items.c.tenant == p.tenant, claimable)
        if body.task:
            q = q.where(review_items.c.task_name == body.task)
        q = q.order_by(review_items.c.priority_score.desc(), review_items.c.created_at).limit(body.limit)
        if conn.dialect.name != "sqlite":
            q = q.with_for_update(skip_locked=True)
        ids = [r[0] for r in conn.execute(q)]
        if ids:
            conn.execute(update(review_items).where(review_items.c.item_id.in_(ids)).values(
                status="claimed", claimed_by=p.sub, claimed_at=now, updated_at=now))
        rows = [dict(r) for r in conn.execute(select(review_items).where(review_items.c.item_id.in_(ids))).mappings()]
    return {"items": [item_view(r, st) for r in rows]}


@router.get("/v1/review/items/{item_id}")
def get_item(item_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *REVIEWERS)
    with st.engine.connect() as conn:
        row = conn.execute(select(review_items).where(review_items.c.item_id == item_id,
                                                      review_items.c.tenant == p.tenant)).mappings().first()
        hist = [dict(r) for r in conn.execute(select(labels).where(labels.c.item_id == item_id)
                                              .order_by(labels.c.label_version)).mappings()]
    if row is None:
        raise ApiError("not_found", "review item not found")
    spec = st.specs.get(row["task_name"])
    plugin = get_plugin(spec.task_type)
    out = item_view(dict(row), st, with_image=True)
    out["labels"] = [item_view(h, st) for h in hist]
    out["ui"] = plugin.ui_renderer(spec).schema()
    out["label_schema"] = plugin.label_schema(spec)
    return out


class FeedbackBody(BaseModel):
    item_id: str
    verdict: Literal["accepted", "corrected", "rejected"]
    payload: dict | None = Field(default=None, description="修正后的标签，结构由 TaskSpec label schema 定义")
    task: str | None = Field(default=None, description="item 不在复核队列时（如结果页直接修正）必填")
    prediction: dict | None = None
    note: str | None = Field(default=None, max_length=1000)


@router.post("/v1/feedback", status_code=202)
def feedback(body: FeedbackBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """人工修正 → labels（留痕：原值/新值/谁/何时）→ biopulse.feedback.v1（≤5min 进入数据闭环）。"""
    now = utcnow()
    with st.engine.begin() as conn:
        item = conn.execute(select(review_items).where(review_items.c.item_id == body.item_id,
                                                       review_items.c.tenant == p.tenant)).mappings().first()
        task_name = item["task_name"] if item else body.task
        if not task_name:
            raise ApiError("invalid_request", "task is required for items outside the review queue")
        spec = st.specs.get(task_name)
        plugin = get_plugin(spec.task_type)
        prediction = dict(item["prediction"]) if item else (body.prediction or {})
        if body.verdict == "corrected":
            if not body.payload:
                raise ApiError("invalid_request", "payload is required when verdict=corrected")
            errors = validate(body.payload, plugin.label_schema(spec))         # FR-DATA-04
            if errors:
                raise ApiError("validation_failed", "label payload does not match TaskSpec schema",
                               details={"errors": errors[:20]})
            payload = body.payload
        elif body.verdict == "accepted":
            payload = {k: prediction[k] for k in plugin.label_schema(spec).get("properties", {}) if k in prediction}
        else:
            payload = {}
        version = int(conn.execute(select(func.coalesce(func.max(labels.c.label_version), 0)).where(
            labels.c.item_id == body.item_id)).scalar()) + 1
        previous = conn.execute(select(labels.c.payload).where(labels.c.item_id == body.item_id)
                                .order_by(labels.c.label_version.desc()).limit(1)).scalar()
        conn.execute(insert(labels).values(
            item_id=body.item_id, label_version=version, task_type=spec.task_type.value, tenant=p.tenant,
            payload=payload, previous_payload=previous if previous is not None else prediction, source="human",
            confidence=1.0 if body.verdict != "rejected" else None, review_status=body.verdict, annotator_id=p.sub))
        if item:
            conn.execute(update(review_items).where(review_items.c.item_id == body.item_id).values(
                status=body.verdict, updated_at=now))
        write_audit(conn, actor=p.sub, tenant=p.tenant, action=f"feedback.{body.verdict}", resource=body.item_id,
                    detail={"label_version": version})
    st.publisher.publish_nowait(TOPIC_FEEDBACK, body.item_id, {
        "item_id": body.item_id, "tenant": p.tenant, "task": spec.name, "task_type": spec.task_type.value,
        "verdict": body.verdict, "payload": payload, "prediction": prediction, "label_version": version,
        "annotator": p.sub, "model_version": item["model_version"] if item else prediction.get("model_version")})
    return {"item_id": body.item_id, "label_version": version, "status": body.verdict}


def review_image_uri(st: AppState, image_sha: str) -> str:
    return st.store.uri("bronze", review_image_key(image_sha))


class LabelStudioSyncBody(BaseModel):
    task: str | None = None
    limit: int = Field(20, ge=1, le=200)
    project_title: str | None = None


@router.post("/v1/review/label-studio/sync")
def sync_label_studio(body: LabelStudioSyncBody, p: Principal = Depends(principal),
                      st: AppState = Depends(get_state)):
    """融合 K8s 集群 Label Studio 服务（C-25）：把待复核队列样本连同预签名图片推送到 Label Studio 项目。"""
    require(p, "ml-engineer", "admin")
    bridge = getattr(st, "label_studio", None) or LabelStudioBridge.from_env()
    if bridge is None:
        raise ApiError("dependency_unavailable", "Label Studio integration is not configured", retry_after=60)
    q = (select(review_items)
         .where(review_items.c.tenant == p.tenant, review_items.c.status == "pending")
         .order_by(review_items.c.priority_score.desc(), review_items.c.created_at)
         .limit(body.limit))
    if body.task:
        q = q.where(review_items.c.task_name == body.task)
    with st.engine.connect() as conn:
        rows = [item_view(dict(r), st, with_image=True) for r in conn.execute(q).mappings()]
    if not rows:
        return {"pushed": 0, "project_id": None}
    task_name = rows[0]["task_name"]
    spec = st.specs.get(task_name)
    title = body.project_title or f"BioPulse-{p.tenant}-{task_name}"
    try:
        pid = bridge.ensure_project(title, spec.task_type.value, list(spec.output.classes or []))
        pushed = bridge.push_items(pid, [r for r in rows if r["task_name"] == task_name])
    except LabelStudioError as exc:
        raise ApiError("dependency_unavailable", str(exc), retry_after=30) from exc
    with st.engine.begin() as conn:
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="review.label_studio_sync",
                    resource=f"ls-project:{pid}", detail={"pushed": pushed, "task": task_name})
    return {"project_id": pid, "project_title": title, "pushed": pushed}

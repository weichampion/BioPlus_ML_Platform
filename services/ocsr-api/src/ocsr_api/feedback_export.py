"""复核结果 → 数据集源清单（FR-DATA-15）：把人工接受 / 修正的样本写成与原始数据同格式的 JSONL。

只导出本租户、本任务；每个样本取最新一版标签，最新结论为「拒绝」的不导出。不写入复核人身份。
"""

from __future__ import annotations

import json

from biopulse_core.schema import labels, review_items
from biopulse_tasks import TaskSpec, get_plugin
from biopulse_tasks.validation import validate
from sqlalchemy import select


def export_feedback(engine, store, *, tenant: str, spec: TaskSpec, version: str) -> tuple[str, int]:
    schema = get_plugin(spec.task_type).label_schema(spec)
    latest: dict[str, dict] = {}
    with engine.connect() as conn:
        for r in conn.execute(
                select(labels.c.item_id, labels.c.label_version, labels.c.payload, labels.c.review_status,
                       labels.c.created_at, review_items.c.image_uri)
                .select_from(labels.join(review_items, review_items.c.item_id == labels.c.item_id))
                .where(review_items.c.tenant == tenant, review_items.c.task_name == spec.name,
                       labels.c.source == "human").order_by(labels.c.label_version)).mappings():
            latest[r["item_id"]] = dict(r)
    lines = []
    for item_id, r in sorted(latest.items()):
        if r["review_status"] not in ("accepted", "corrected") or not r["image_uri"] or validate(r["payload"], schema):
            continue
        lines.append(json.dumps({
            "source_uri": r["image_uri"], "source": "online-review", "license": "internal",
            "meta": {"label_source": "human", "review_item_id": item_id, "reviewed_at": r["created_at"].isoformat()},
            "annotations": [{"page_no": 0, "bbox": None, "label": r["payload"]}]}, ensure_ascii=False))
    key = f"manifests/feedback/{tenant}/{spec.name}/{version}.jsonl"
    if lines:
        store.put_bytes("bronze", key, ("\n".join(lines) + "\n").encode(), overwrite=True)
    return store.uri("bronze", key), len(lines)

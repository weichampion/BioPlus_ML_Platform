"""HardExampleMiner + 预测落库（SPEC §7.4 / §7.7）。

生产形态是 Flink 作业（checkpoint 60s、RocksDB）；MVP（SPEC §16.1：单人 MVP 砍 Flink）用本消费者代替：
- 消费 `biopulse.prediction.v1`：写 `predictions`（幂等：prediction_id = item_id）；
- 需复核的样本（低置信度 / 非法 / 审计抽样）写 `review_items`，并计算选样分数；
- 处理失败的消息进 DLQ，不静默丢弃（FR-DATA-09 精神）。
"""

from __future__ import annotations

import logging

from biopulse_core.events import TOPIC_DLQ, TOPIC_PREDICTION
from biopulse_core.schema import predictions, review_items
from biopulse_core.storage import content_key
from sqlalchemy import insert, select

log = logging.getLogger(__name__)
GROUP = "hard-example-miner"


def selection_score(payload: dict) -> float:
    """SPEC §7.7：score = 0.5·uncertainty + 0.3·diversity + 0.2·novelty。

    v1：uncertainty = 1 - confidence；diversity/novelty 需要 embedding 服务，暂以
    "非法输出"与"审计抽样"作为代理信号（非法 = 新颖失败模式，审计 = 无偏样本）。
    """
    conf = float(payload.get("confidence") or 0.0)
    pred = payload.get("prediction") or {}
    uncertainty = 1.0 - conf
    diversity = 1.0 if pred.get("valid") is False else 0.0
    novelty = 1.0 if payload.get("review_reason") == "audit" else 0.0
    return round(0.5 * uncertainty + 0.3 * diversity + 0.2 * novelty, 6)


class HardExampleMiner:
    def __init__(self, *, engine, bus, store, consumer: str = "miner-0") -> None:
        self.engine, self.bus, self.store, self.consumer = engine, bus, store, consumer

    def _image_uri(self, payload: dict) -> str | None:
        if payload.get("image_uri"):
            return payload["image_uri"]
        sha = payload.get("image_sha256")
        return self.store.uri("bronze", content_key(sha, "", prefix="images")) if sha else None

    def handle(self, payload: dict) -> bool:
        item_id = payload["item_id"]
        with self.engine.begin() as conn:
            if conn.execute(select(predictions.c.prediction_id).where(
                    predictions.c.prediction_id == item_id)).first() is None:
                conn.execute(insert(predictions).values(
                    prediction_id=item_id, item_id=item_id, tenant=payload.get("tenant"),
                    task_type=payload["task_type"], model_name=payload["model"],
                    model_version=payload["model_version"], payload=payload["prediction"],
                    confidence=payload.get("confidence"), latency_ms=payload.get("latency_ms"),
                    trace_id=payload.get("trace_id")))
            reason = payload.get("review_reason")
            if not reason:
                return False
            if conn.execute(select(review_items.c.item_id).where(review_items.c.item_id == item_id)).first():
                return False
            conn.execute(insert(review_items).values(
                item_id=item_id, tenant=payload["tenant"], task_type=payload["task_type"], task_name=payload["task"],
                source=reason, status="pending", prediction=payload["prediction"],
                model_version=payload["model_version"], confidence=payload.get("confidence"),
                image_uri=self._image_uri(payload), job_id=payload.get("job_id"), page_no=payload.get("page_no"),
                priority_score=selection_score(payload)))
        return True

    def run_once(self, count: int = 200, block_ms: int = 1000) -> int:
        n = 0
        for msg_id, ev in self.bus.consume(TOPIC_PREDICTION, GROUP, self.consumer, count=count, block_ms=block_ms):
            try:
                if self.handle(ev.payload):
                    n += 1
            except Exception as exc:  # noqa: BLE001
                log.exception("miner failed for %s", ev.event_id)
                self.bus.publish(TOPIC_DLQ, ev.key, {"kind": "prediction", "event_id": ev.event_id, "error": str(exc)})
            self.bus.ack(TOPIC_PREDICTION, GROUP, msg_id)
        return n

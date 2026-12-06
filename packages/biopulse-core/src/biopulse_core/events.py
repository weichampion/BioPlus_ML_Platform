"""事件总线（SPEC §7.4）。

- 生产：Redpanda（Kafka 协议，aiokafka / confluent-kafka）；
- 本地/测试：Redis Streams（支持消费组，与 Kafka 语义足够接近）或内存。

所有事件统一信封：`{event_id, topic, key, ts, payload}`；`event_id` 用于下游幂等 upsert（FR-DATA-08）。
在线同步路径只调用 `publish_nowait`，绝不阻塞请求（FR-SERVE-01）。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Protocol

from .ids import ulid

log = logging.getLogger(__name__)

TOPIC_PREDICTION = "biopulse.prediction.v1"
TOPIC_FEEDBACK = "biopulse.feedback.v1"
TOPIC_JOB_CREATED = "biopulse.job.created"
TOPIC_EXPOSURE = "biopulse.exposure.v1"
TOPIC_DRIFT = "biopulse.drift.v1"
TOPIC_DLQ = "biopulse.dlq.v1"
TOPIC_TRAINING = "biopulse.training.v1"
TOPIC_RELEASE = "biopulse.release.v1"
TOPIC_SCHEDULING = "biopulse.scheduling.v1"   # 加急申请 / 审批 / 暂停 / 恢复

# SPEC §7.4：分区 / 保留（供 rpk 建 topic 与文档引用）
TOPICS: dict[str, dict] = {
    TOPIC_PREDICTION: {"partitions": 12, "retention": "7d", "key": "item_id"},
    TOPIC_FEEDBACK: {"partitions": 6, "retention": "30d", "key": "item_id"},
    TOPIC_JOB_CREATED: {"partitions": 6, "retention": "7d", "key": "job_id"},
    TOPIC_EXPOSURE: {"partitions": 6, "retention": "30d", "key": "experiment_id"},
    TOPIC_DRIFT: {"partitions": 3, "retention": "30d", "key": "window"},
    TOPIC_DLQ: {"partitions": 3, "retention": "14d", "key": "original"},
    TOPIC_TRAINING: {"partitions": 3, "retention": "30d", "key": "training_job_id"},
    TOPIC_RELEASE: {"partitions": 3, "retention": "30d", "key": "release_id"},
    TOPIC_SCHEDULING: {"partitions": 3, "retention": "30d", "key": "request_id"},
}


@dataclass(frozen=True)
class Event:
    event_id: str
    topic: str
    key: str
    ts: float
    payload: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(
            {"event_id": self.event_id, "topic": self.topic, "key": self.key, "ts": self.ts,
             "payload": self.payload},
            ensure_ascii=False, separators=(",", ":"), default=str,
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> Event:
        d = json.loads(raw)
        return cls(d["event_id"], d["topic"], d["key"], float(d["ts"]), d["payload"])


def make_event(topic: str, key: str, payload: dict[str, Any], event_id: str | None = None) -> Event:
    return Event(event_id or ulid(), topic, key, time.time(), payload)


class EventBus(Protocol):
    def publish(self, topic: str, key: str, payload: dict[str, Any], event_id: str | None = None) -> Event: ...

    def consume(self, topic: str, group: str, consumer: str, count: int = 100,
                block_ms: int = 1000) -> list[tuple[str, Event]]: ...

    def ack(self, topic: str, group: str, message_id: str) -> None: ...


class MemoryEventBus:
    """进程内实现，测试使用；按消费组维护游标。"""

    def __init__(self) -> None:
        self._topics: dict[str, list[Event]] = defaultdict(list)
        self._offsets: dict[tuple[str, str], int] = defaultdict(int)
        self._lock = threading.Lock()

    def publish(self, topic, key, payload, event_id=None):
        ev = make_event(topic, key, payload, event_id)
        with self._lock:
            self._topics[topic].append(ev)
        return ev

    def consume(self, topic, group, consumer, count=100, block_ms=0):
        with self._lock:
            start = self._offsets[(topic, group)]
            batch = self._topics[topic][start:start + count]
            self._offsets[(topic, group)] = start + len(batch)
            return [(str(start + i), ev) for i, ev in enumerate(batch)]

    def ack(self, topic, group, message_id):
        return None

    def all(self, topic: str) -> list[Event]:
        return list(self._topics[topic])


class RedisStreamEventBus:
    """Redis Streams 实现：XADD + 消费组；本地开发与 CI 使用。"""

    def __init__(self, redis_client, maxlen: int = 100_000) -> None:
        self.redis = redis_client
        self.maxlen = maxlen
        self._groups: set[tuple[str, str]] = set()

    def publish(self, topic, key, payload, event_id=None):
        ev = make_event(topic, key, payload, event_id)
        self.redis.xadd(topic, {"data": ev.to_json()}, maxlen=self.maxlen, approximate=True)
        return ev

    def _ensure_group(self, topic: str, group: str) -> None:
        if (topic, group) in self._groups:
            return
        try:
            self.redis.xgroup_create(topic, group, id="0", mkstream=True)
        except Exception as exc:  # BUSYGROUP
            if "BUSYGROUP" not in str(exc):
                raise
        self._groups.add((topic, group))

    def consume(self, topic, group, consumer, count=100, block_ms=1000):
        self._ensure_group(topic, group)
        resp = self.redis.xreadgroup(group, consumer, {topic: ">"}, count=count,
                                     block=block_ms or None)
        out: list[tuple[str, Event]] = []
        for _stream, messages in resp or []:
            for msg_id, fields in messages:
                raw = fields.get("data") or fields.get(b"data")
                out.append((msg_id if isinstance(msg_id, str) else msg_id.decode(), Event.from_json(raw)))
        return out

    def ack(self, topic, group, message_id):
        self.redis.xack(topic, group, message_id)


class KafkaEventBus:  # pragma: no cover - 需要 Redpanda
    """Redpanda/Kafka 实现（同步 producer，适合 worker/controller；API 走 AsyncPublisher 包装）。"""

    def __init__(self, bootstrap: str) -> None:
        from kafka import KafkaConsumer, KafkaProducer  # noqa: PLC0415  kafka-python

        self._consumer_cls = KafkaConsumer
        self.bootstrap = bootstrap
        self.producer = KafkaProducer(bootstrap_servers=bootstrap, acks="all", linger_ms=5,
                                      enable_idempotence=True)
        self._consumers: dict[tuple[str, str], Any] = {}

    def publish(self, topic, key, payload, event_id=None):
        ev = make_event(topic, key, payload, event_id)
        self.producer.send(topic, key=key.encode(), value=ev.to_json().encode())
        return ev

    def consume(self, topic, group, consumer, count=100, block_ms=1000):
        c = self._consumers.get((topic, group))
        if c is None:
            c = self._consumer_cls(topic, bootstrap_servers=self.bootstrap, group_id=group,
                                   enable_auto_commit=False, auto_offset_reset="earliest")
            self._consumers[(topic, group)] = c
        polled = c.poll(timeout_ms=block_ms, max_records=count)
        out = []
        for _tp, records in polled.items():
            for r in records:
                out.append((f"{r.partition}:{r.offset}", Event.from_json(r.value)))
        return out

    def ack(self, topic, group, message_id):
        c = self._consumers.get((topic, group))
        if c is not None:
            c.commit()


class AsyncPublisher:
    """非阻塞发布器：有界队列 + 后台线程（FR-SERVE-01 同步路径不阻塞）。

    事件总线不可用时进入本地 spool（SPEC §13.1：Redpanda 不可用 → 本地 spool），
    队列满时丢弃并计数，由指标告警。
    """

    def __init__(self, bus: EventBus, maxsize: int = 10_000) -> None:
        self.bus = bus
        self.maxsize = maxsize
        self._q: deque[tuple[str, str, dict, str | None]] = deque()
        self._cv = threading.Condition()
        self._stop = False
        self.dropped = 0
        self.published = 0
        self._thread = threading.Thread(target=self._run, name="event-publisher", daemon=True)
        self._thread.start()

    def publish_nowait(self, topic: str, key: str, payload: dict, event_id: str | None = None) -> bool:
        with self._cv:
            if len(self._q) >= self.maxsize:
                self.dropped += 1
                return False
            self._q.append((topic, key, payload, event_id))
            self._cv.notify()
        return True

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._cv.wait(timeout=1.0)
                if self._stop and not self._q:
                    return
                item = self._q.popleft()
            try:
                self.bus.publish(*item)
                self.published += 1
            except Exception:
                log.warning("event publish failed; spooling", exc_info=True)
                with self._cv:
                    self._q.appendleft(item)
                time.sleep(0.5)

    def flush(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._cv:
                if not self._q:
                    return
            time.sleep(0.01)

    def close(self) -> None:
        self.flush()
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout=2)


def make_event_bus(kind: str, *, redis_client=None, kafka_bootstrap: str = "") -> EventBus:
    if kind == "memory":
        return MemoryEventBus()
    if kind == "redis":
        if redis_client is None:
            raise ValueError("redis event bus requires a redis client")
        return RedisStreamEventBus(redis_client)
    if kind == "kafka":
        return KafkaEventBus(kafka_bootstrap)
    raise ValueError(f"unknown EVENT_BUS={kind}")

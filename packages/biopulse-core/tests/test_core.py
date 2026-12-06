from __future__ import annotations

import datetime as dt
import uuid

import pytest
from biopulse_core.db import make_engine, utcnow
from biopulse_core.errors import ApiError
from biopulse_core.events import AsyncPublisher, MemoryEventBus, RedisStreamEventBus
from biopulse_core.ids import ulid
from biopulse_core.lease import GpuLeaseManager
from biopulse_core.redisx import make_redis
from biopulse_core.routing import ReleaseRef, RouteConflict, RouteWriter, StageRef
from biopulse_core.storage import LocalObjectStore, ObjectExistsError, put_content_addressed


class Clock:
    def __init__(self):
        self.now = dt.datetime(2026, 12, 5, 8, 0, tzinfo=dt.UTC)

    def __call__(self):
        return self.now

    def advance(self, **kw):
        self.now += dt.timedelta(**kw)


@pytest.fixture()
def leases(tmp_path):
    clock = Clock()
    alerts = []
    mgr = GpuLeaseManager(make_engine(f"sqlite:///{tmp_path}/l.db", create_schema=True), grace_seconds=120,
                          on_alert=lambda n, d: alerts.append(n), clock=clock)
    return mgr, clock, alerts


def test_ulid_sortable():
    a, b = ulid(1000), ulid(2000)
    assert len(a) == 26 and a < b


def test_api_error_envelope():
    e = ApiError("rate_limited", "slow down")
    assert e.status == 429 and e.retryable and e.body("r1")["request_id"] == "r1"
    with pytest.raises(ValueError):
        ApiError("made_up")


def test_lease_mutual_exclusion_and_queue(leases):
    """FR-TEN-09：两团队不双跑；拿不到排队，按优先级授予。"""
    mgr, clock, _ = leases
    assert mgr.acquire("3090", tenant="a", job_id="j1", priority=5000, preemptible=False).state == "acquired"
    assert mgr.acquire("3090", tenant="b", job_id="j2", priority=4000).state == "busy"
    assert mgr.acquire("3090", tenant="c", job_id="j3", priority=4500).state == "busy"
    assert mgr.acquire("3090", tenant="a", job_id="j1", priority=5000).state == "renewed"
    assert mgr.release("3090", "j1")
    # 队首是 j3（优先级更高），j2 不能插队
    assert mgr.acquire("3090", tenant="b", job_id="j2", priority=4000).state == "queued"
    assert mgr.acquire("3090", tenant="c", job_id="j3", priority=4500).state == "acquired"


def test_lease_expiry_after_3x_ttl(leases):
    """FR-TEN-10：心跳丢失 3×TTL 后自动释放。"""
    mgr, clock, alerts = leases
    mgr.acquire("3090", tenant="a", job_id="j1", priority=5000, ttl=60, preemptible=False)
    clock.advance(seconds=170)
    assert mgr.acquire("3090", tenant="b", job_id="j2", priority=1000).state == "busy"
    clock.advance(seconds=20)
    assert mgr.acquire("3090", tenant="b", job_id="j2", priority=1000).state == "acquired"
    assert "lease_expired" in alerts and mgr.heartbeat("3090", "j1") == "lost"


def test_preemption_protocol(leases):
    """FR-TEN-11 / FR-TEN-07；抢占需审批（C-21）：没有 allow_preempt 时高优作业只排队。"""
    mgr, clock, alerts = leases
    mgr.acquire("3090", tenant="a", job_id="low", priority=4000)
    assert mgr.acquire("3090", tenant="b", job_id="high", priority=5000).state == "busy"
    assert mgr.heartbeat("3090", "low") == "ok"                            # 未审批：持有者不受影响
    r = mgr.acquire("3090", tenant="b", job_id="high", priority=5000, allow_preempt=True)
    assert r.state == "preempting" and r.holder_job == "low"
    assert mgr.heartbeat("3090", "low") == "preempting"
    assert mgr.release("3090", "low")                                     # 持有者 checkpoint 后释放
    assert mgr.acquire("3090", tenant="b", job_id="high", priority=5000).state == "acquired"
    mgr.release("3090", "high")
    # 1h 内同一作业不再被抢占
    mgr.acquire("3090", tenant="a", job_id="low", priority=4000)
    assert mgr.acquire("3090", tenant="b", job_id="high2", priority=5000, allow_preempt=True).state == "busy"
    # grace 超时强制接管
    clock.advance(hours=2)
    mgr.heartbeat("3090", "low")
    assert mgr.acquire("3090", tenant="b", job_id="high2", priority=5000, allow_preempt=True).state == "preempting"
    clock.advance(seconds=121)
    assert mgr.acquire("3090", tenant="b", job_id="high2", priority=5000).state == "acquired"
    assert "preempt_grace_exceeded" in alerts
    clock.advance(minutes=30)
    hours = mgr.gpu_hours(clock.now - dt.timedelta(days=1), clock.now)
    assert hours["a"] > 1.9 and hours["b"] == pytest.approx(0.5)


def test_preemption_limit_makes_job_unpreemptible(leases):
    mgr, clock, alerts = leases
    for i in range(3):
        mgr.acquire("3090", tenant="a", job_id="victim", priority=1000)
        assert mgr.acquire("3090", tenant="b", job_id=f"h{i}", priority=5000, allow_preempt=True).state == "preempting"
        mgr.release("3090", "victim")
        mgr.acquire("3090", tenant="b", job_id=f"h{i}", priority=5000)
        mgr.release("3090", f"h{i}")
        clock.advance(hours=2)
    mgr.acquire("3090", tenant="a", job_id="victim", priority=1000)
    assert mgr.acquire("3090", tenant="b", job_id="h9", priority=5000, allow_preempt=True).state == "busy"
    assert "preemption_limit" in alerts
    assert mgr.preempt_for("3090", "h9").state == "refused"                # 审批也不能突破 FR-TEN-07


def ref(rid, ver):
    return ReleaseRef(rid, ver, (StageRef("encoder", "m_encoder", int(ver.replace(".", ""))),))


def test_route_cas_promote_rollback():
    w = RouteWriter(make_redis(f"fakeredis://{uuid.uuid4().hex}"))
    w.init_stable("m", ref("a", "1.0.0"))
    with pytest.raises(RouteConflict):
        w.init_stable("m", ref("a", "1.0.0"))
    w.set_canary("m", ref("b", "1.1.0"), 10)
    cfg = w.get("m")
    arms = {cfg.pick(f"doc-{i}")[0] for i in range(200)}
    assert arms == {"stable", "canary"}
    assert cfg.pick("same")[0] == cfg.pick("same")[0]                      # 同文档稳定分流
    w.promote("m", "b")
    cfg = w.get("m")
    assert cfg.stable.release_id == "b" and cfg.previous.release_id == "a" and cfg.generation == 3
    w.rollback("m", "b")
    assert w.get("m").stable.release_id == "a"
    with pytest.raises(ValueError):
        w.set_weight("m", "zzz", 50)


def test_object_store_content_addressing(tmp_path):
    s = LocalObjectStore(tmp_path, signing_secret="k")
    key, sha = put_content_addressed(s, "bronze", b"hello", "txt")
    assert key.endswith(f"{sha}.txt") and s.get_bytes("bronze", key) == b"hello"
    assert put_content_addressed(s, "bronze", b"hello", "txt") == (key, sha)
    s.put_bytes("bronze", "fixed", b"1")
    with pytest.raises(ObjectExistsError):
        s.put_bytes("bronze", "fixed", b"2")                               # FR-DATA-01 禁止同名覆盖
    with pytest.raises(ValueError):
        s.put_bytes("bronze", "../../etc/passwd", b"x")
    url = s.presign_put("uploads", "a/b.pdf")["url"]
    exp, sig = url.split("exp=")[1].split("&sig=")
    assert s.verify_presigned("PUT", "uploads", "a/b.pdf", int(exp), sig)
    assert not s.verify_presigned("GET", "uploads", "a/b.pdf", int(exp), sig)


def test_event_buses():
    bus = RedisStreamEventBus(make_redis(f"fakeredis://{uuid.uuid4().hex}"))
    pub = AsyncPublisher(bus)
    for i in range(5):
        pub.publish_nowait("t", str(i), {"i": i})
    pub.flush()
    got = bus.consume("t", "g", "c1", count=3, block_ms=0)
    got += bus.consume("t", "g", "c2", count=10, block_ms=0)
    assert [e.payload["i"] for _, e in got] == [0, 1, 2, 3, 4]
    pub.close()
    mem = MemoryEventBus()
    mem.publish("x", "k", {"a": 1}, event_id="e1")
    assert mem.consume("x", "g", "c")[0][1].event_id == "e1" and mem.consume("x", "g", "c") == []
    assert utcnow().tzinfo is not None

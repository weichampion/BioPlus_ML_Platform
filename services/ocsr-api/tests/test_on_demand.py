"""按需启动的 GPU 服务（C-40）：仲裁器租约 + 扩缩容的对齐、API 侧等待启动、独立推理服务的协议。"""

from __future__ import annotations

import asyncio
import io
import json
import time

import fakeredis
import httpx
import numpy as np
import pytest
from api_testkit import png
from ocsr_api.backend import BackendError, DecimerHttpBackend, HybridBackend, MockBackend, RemoteOnnxBackend
from ocsr_api.infer_server import create_app
from ocsr_api.on_demand import OnDemand


class Cluster:
    """假的 K8s scale 子资源 + 仲裁器租约接口"""

    def __init__(self, beat: str = "ok") -> None:
        self.replicas, self.leases, self.beat, self.calls = 0, {}, beat, []

    def k8s(self, req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/apis/apps/v1/namespaces/bp-online/deployments/ocsr-infer/scale"
        if req.method == "PATCH":
            assert req.headers["content-type"] == "application/merge-patch+json"
            self.replicas = json.loads(req.content)["spec"]["replicas"]
            self.calls.append(f"scale {self.replicas}")
        return httpx.Response(200, json={"spec": {"replicas": self.replicas}})

    def arbiter(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if req.method == "GET" and path == "/v1/leases":
            return httpx.Response(200, json={"items": list(self.leases.values())})
        if req.method == "POST" and path == "/v1/leases":
            body = json.loads(req.content)
            assert body["pod_selector"] == {"namespace": "bp-online",
                                            "labelSelector": "gpu-arbiter.io/holder=ocsr-infer"}
            assert body["gpumem_mb"] == 1100 and body["node"] == "llm1" and body["preemptible"] is False
            assert body["priority"] < 50000          # 仲裁器拒绝 elastic-inference 及以上
            self.leases["ls-1"] = {"lease_id": "ls-1", "holder": body["holder"], "state": "HELD", "created_at": 1}
            self.calls.append("lease")
            return httpx.Response(200, json=self.leases["ls-1"])
        if req.method == "POST" and path.endswith("/heartbeat"):
            return httpx.Response(200, json={"state": self.beat})
        if req.method == "DELETE":
            self.leases.pop(path.rsplit("/", 1)[1])
            self.calls.append("release")
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected {req.method} {path}")


def _ctrl(cluster: Cluster, redis=None) -> OnDemand:
    return OnDemand("ocsr-infer", namespace="bp-online", node="llm1", gpumem_mb=1100, arbiter_url="http://arb",
                    redis=redis or fakeredis.FakeRedis(decode_responses=True), idle_s=600,
                    k8s=httpx.Client(base_url="http://k8s", transport=httpx.MockTransport(cluster.k8s)),
                    arbiter=httpx.Client(base_url="http://arb", transport=httpx.MockTransport(cluster.arbiter)))


def test_on_demand_starts_on_use_and_stops_when_idle():
    c = Cluster()
    ctrl = _ctrl(c)
    assert ctrl.reconcile() == "off" and c.calls == []          # 没人用：不申请、不扩容
    ctrl.touch()
    assert ctrl.reconcile() == "up" and c.calls == ["lease", "scale 1"]
    assert ctrl.reconcile() == "up" and c.calls == ["lease", "scale 1"]    # 重复对齐不重复申请
    ctrl.redis.set(ctrl._key, str(time.time() - 601))
    assert ctrl.reconcile() == "off"
    assert c.calls[-2:] == ["scale 0", "release"] and c.leases == {}


def test_on_demand_waits_for_memory_and_stops_when_lease_is_lost():
    c = Cluster(beat="queued")
    ctrl = _ctrl(c)
    ctrl.touch()
    assert ctrl.reconcile() == "queued" and c.replicas == 0       # 显存没批下来之前不扩容
    c.beat = "ok"
    assert ctrl.reconcile() == "up" and c.replicas == 1
    c.beat = "lost"                                               # 仲裁器重启 / 回收
    assert ctrl.reconcile() == "off" and c.replicas == 0


def test_replicas_share_the_last_use_time():
    redis = fakeredis.FakeRedis(decode_responses=True)
    a, b = _ctrl(Cluster(), redis), _ctrl(Cluster(), redis)
    a.touch()
    assert b.wanted()                                             # 另一个副本看得到，不会把服务停掉


# ----------------------------------------------------------------------------- 独立推理服务
class FakeOnnx:
    def __init__(self) -> None:
        self.stats = {"providers": {}, "batches": 0, "items": 0}

    def _session(self, name, version):
        if name == "missing":
            raise BackendError(f"model {name}:{version} not found in local repository")
        self.stats["providers"][f"{name}:{version}"] = "CUDAExecutionProvider"

    async def infer(self, spec, name, version, inputs, *, priority, timeout_s):
        self._session(name, version)
        assert spec.runtime.max_batch == 8 and priority == "interactive"
        return {"logits": inputs["x"] * 2, "label": np.array([3], dtype=np.int64)}


def _remote(app, ctrl=None) -> RemoteOnnxBackend:
    client = httpx.AsyncClient(base_url="http://infer", transport=httpx.ASGITransport(app=app))
    return RemoteOnnxBackend("http://infer", ctrl, client=client)


class _Spec:
    class runtime:  # noqa: N801
        max_batch = 8


def test_remote_backend_round_trip_and_prewarm():
    onnx = FakeOnnx()
    be = _remote(create_app(onnx))
    be.models.add(("cls", 2))

    async def run():
        x = np.arange(6, dtype=np.float32).reshape(1, 6)
        out = await be.infer(_Spec, "cls", 3, {"x": x}, priority="interactive", timeout_s=2.0)
        assert np.array_equal(out["logits"], x * 2) and out["label"].dtype == np.int64
        with pytest.raises(BackendError) as e:
            await be.infer(_Spec, "missing", 1, {"x": x}, priority="interactive", timeout_s=2.0)
        assert not e.value.retryable

    asyncio.run(run())
    assert set(onnx.stats["providers"]) == {"cls:2", "cls:3"}     # 启动后先加载路由里的模型


def test_npz_body_never_unpickles():
    buf = io.BytesIO()
    np.savez(buf, x=np.array([{"a": 1}], dtype=object))

    async def post():
        async with httpx.AsyncClient(base_url="http://infer",
                                     transport=httpx.ASGITransport(app=create_app(FakeOnnx()))) as c:
            return await c.post("/v1/infer/cls/1", content=buf.getvalue())

    assert asyncio.run(post()).status_code == 400


class Sleeping:
    """一直没起来的按需服务：只记录被叫醒了几次"""

    state = "queued"

    def __init__(self) -> None:
        self.woken = 0

    def touch(self) -> None:
        pass

    def reconcile(self) -> str:
        self.woken += 1
        return self.state


def test_remote_backend_reports_starting_instead_of_failing():
    down = httpx.AsyncClient(base_url="http://infer", transport=httpx.MockTransport(
        lambda _r: (_ for _ in ()).throw(httpx.ConnectError("refused"))))
    ctrl = Sleeping()
    be = RemoteOnnxBackend("http://infer", ctrl, client=down)

    async def run():
        with pytest.raises(BackendError) as e:
            await be.infer(_Spec, "cls", 1, {"x": np.zeros((1, 2), np.float32)}, priority="batch", timeout_s=0.5)
        return e.value

    err = asyncio.run(run())
    assert err.starting and err.queued and ctrl.woken >= 1


def test_api_returns_503_with_reason_while_engine_starts(api, monkeypatch):
    """页面和异步任务据此等待重试；启动中不计入熔断"""
    monkeypatch.setenv("API_DEADLINE_S", "0.6")
    ctrl = Sleeping()
    ctrl.state = "up"
    be = DecimerHttpBackend("http://decimer", max_concurrency=1, ctrl=ctrl)
    be.client = httpx.AsyncClient(base_url="http://decimer", transport=httpx.MockTransport(
        lambda _r: (_ for _ in ()).throw(httpx.ConnectError("refused"))))
    be.gate.client = be.client
    api.state.orchestrator.backend = HybridBackend(MockBackend(), be)
    api.state.orchestrator.external_engines = {"ocsr": "decimer-v2"}
    for _ in range(6):
        r = api.infer(png(1))
        assert r.status_code == 503, r.text
        d = r.json()["details"]
        assert d["starting"] is True and d["queued"] is False and "正在启动" in d["reason"]
        assert r.headers["Retry-After"] == "15"
    key = next(s.model_key for s, _ in api.state.specs.list() if s.name == "ocsr")
    assert key in api.state.orchestrator._breakers and api.state.orchestrator.breaker_for(key).allow()

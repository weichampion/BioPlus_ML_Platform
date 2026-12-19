"""外部 OCSR 引擎（DECIMER）接入：路由标注、容量保护、熔断隔离、批处理 deadline、路由预热。"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import httpx
import numpy as np
import pytest
from api_testkit import png
from biopulse_core.routing import ReleaseRef, RouteWriter, StageRef
from ocsr_api.backend import BackendError, DecimerHttpBackend, HybridBackend, MockBackend
from ocsr_api.orchestrator import Orchestrator
from ocsr_api.routes_cache import RouteCache

ROOT = Path(__file__).resolve().parents[3]
STAGES = [("detector", "ocsr_detector"), ("encoder", "ocsr_encoder"), ("decoder", "ocsr_decoder")]


def _release(n: int) -> ReleaseRef:
    return ReleaseRef("rel-a", "1.0.0", tuple(StageRef(s, name, n) for s, name in STAGES))


def _decimer(handler, concurrency: int = 1) -> DecimerHttpBackend:
    be = DecimerHttpBackend("http://decimer", max_concurrency=concurrency)
    be.client = httpx.AsyncClient(base_url="http://decimer", transport=httpx.MockTransport(handler))
    return be


def _server_module():
    spec = importlib.util.spec_from_file_location("decimer_server", ROOT / "deploy/decimer/server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _use_engine(api, backend) -> None:
    api.state.orchestrator.backend = HybridBackend(MockBackend(), backend)
    api.state.orchestrator.external_engines = {"ocsr": "decimer-v2"}


def test_external_engine_is_labelled_and_real_confidence_passes_through(api):
    _use_engine(api, _decimer(lambda _r: httpx.Response(200, json={
        "smiles_canonical": "c1ccccc1", "valid": True, "confidence": 0.71})))
    r = api.infer(png(1))
    assert r.status_code == 200, r.text
    assert r.headers["X-Model-Version"] == "decimer-v2" and r.headers["X-Runtime"] == "external"
    assert r.json()["results"][0]["confidence"] == pytest.approx(0.71, abs=1e-3)


def test_models_view_reports_external_engine_until_a_release_exists(api):
    """页面据此判断能力可用：外部引擎应答时不能显示"未上线"，也不能伪装成发布版本。"""
    _use_engine(api, MockBackend())
    h = api.token(roles=["admin"])

    def row(path, key):
        return next(m for m in api.client.get(path, headers=h).json()[key] if m["task"] == "ocsr")

    for path, key in (("/v1/models", "models"), ("/v1/admin/overview", "services")):
        assert row(path, key)["external"] == "decimer-v2" and row(path, key)["stable"] is None
    RouteWriter(api.state.redis).init_stable("ocsr", _release(2026121201))
    api.state.routes.refresh("ocsr")
    assert row("/v1/models", "models")["external"] is None and row("/v1/models", "models")["stable"]


def test_released_model_takes_over_from_external_engine(api):
    """自研模型发布后不得再由 DECIMER 冒名应答。"""
    def boom(_r):
        raise AssertionError("external engine must not be called")

    _use_engine(api, _decimer(boom))
    RouteWriter(api.state.redis).init_stable("ocsr", _release(2026121201))
    api.state.routes.refresh("ocsr")
    r = api.infer(png(2))
    assert r.status_code == 200 and r.headers["X-Model-Version"] == "1.0.0"


def test_overload_is_429_and_never_opens_breaker(api):
    class Full:
        async def infer(self, *_a, **_k):
            raise BackendError("at capacity", overloaded=True)

    _use_engine(api, Full())
    for i in range(8):                                   # 超过熔断阈值 5
        r = api.infer(png(20 + i))
        assert r.status_code == 429 and r.json()["details"]["reason"] == "engine_at_capacity"
        assert int(r.headers["Retry-After"]) >= 1


def test_breaker_is_isolated_per_model(api):
    api.backend.fail = {"ocsr_detector"}
    codes = {api.infer(png(40 + i)).status_code for i in range(6)}
    assert codes == {503}
    assert not api.state.orchestrator.breaker_for("ocsr").allow()
    assert api.infer(png(50), task="pathology-classification").status_code == 200


def test_decimer_429_means_overloaded():
    async def run():
        seen = {}

        def full(r):
            seen.update(r.headers)
            return httpx.Response(429)

        with pytest.raises(BackendError) as e:
            await _decimer(full)._predict_crop(np.zeros((3, 32, 32), dtype=np.float32), 1.5, "batch")
        return e.value, seen

    err, headers = asyncio.run(run())
    assert err.overloaded and not err.timeout
    assert 0 < int(headers["x-timeout-ms"]) <= 1500 and headers["x-request-priority"] == "batch"


def test_engine_scheduler_admits_by_deadline_and_prefers_interactive():
    mod = _server_module()

    async def run():
        order = []

        async def infer(name):
            await asyncio.sleep(0.05)
            order.append(name)
            return name

        s = mod.Scheduler(infer, workers=1, latency_s=0.05)
        tasks = [asyncio.create_task(s.submit("b0", 1, 5))]
        await asyncio.sleep(0.01)                        # b0 已占用唯一 worker
        tasks += [asyncio.create_task(s.submit("b1", 1, 5)), asyncio.create_task(s.submit("i1", 0, 5))]
        await asyncio.sleep(0.01)
        with pytest.raises(mod.AtCapacity):              # 前面有 b0 + i1，0.06s 内等不到
            await s.submit("i2", 0, 0.06)
        await asyncio.gather(*tasks)
        s.close()
        return order

    assert asyncio.run(run()) == ["b0", "i1", "b1"]


def test_batch_deadline_is_independent(api, monkeypatch):
    monkeypatch.setenv("API_DEADLINE_S", "0.2")
    monkeypatch.setenv("BATCH_DEADLINE_S", "20")
    api.backend.latency_ms = 150                         # 三阶段合计约 0.45s
    assert api.infer(png(60)).status_code == 504
    assert api.infer(png(61), headers={"X-Request-Priority": "batch"}).status_code == 200


def test_route_is_prepared_before_it_becomes_visible(api):
    seen = []
    cache = RouteCache(api.state.redis, prepare=lambda cfg: seen.append((cfg.generation, cfg.model in cache._routes)))
    RouteWriter(api.state.redis).init_stable("ocsr", _release(7))
    cache.refresh("ocsr")
    cache.refresh("ocsr")                                # 同一 generation 不重复预热
    assert seen == [(1, False)]
    assert isinstance(api.state.orchestrator, Orchestrator)


def test_decimer_server_confidence_is_not_constant():
    mod = _server_module()
    good, bad = mod.sequence_confidence([0.99, 0.98], True), mod.sequence_confidence([0.9, 0.3], True)
    assert good > 0.95 > bad
    assert mod.sequence_confidence([0.99, 0.99], False) == mod.INVALID_CONFIDENCE_CAP
    assert mod.sequence_confidence([], True) == 0.0
    assert mod.canonicalize("C1CC")["valid"] is False and mod.canonicalize("")["valid"] is False


def test_decimer_server_http_contract():
    from fastapi.testclient import TestClient

    async def infer(data):
        return {"error": "invalid image"} if data == b"bad" else {"smiles_canonical": "C", "valid": True,
                                                                  "confidence": 0.9}

    with TestClient(_server_module().create_app(infer)) as c:
        def post(data, **headers):
            return c.post("/predict", files={"image": ("a.png", data, "image/png")}, headers=headers)

        assert c.get("/health").json()["workers"] == 1
        assert post(b"ok", **{"X-Timeout-Ms": "2500"}).json()["smiles_canonical"] == "C"
        assert post(b"bad").status_code == 422
        # 空闲时即使估计耗时高于时限也必须放行，否则引擎会永久停在拒绝状态
        assert post(b"ok", **{"X-Timeout-Ms": "100"}).status_code == 200


def test_api_ready_without_decimer():
    """DECIMER 按需启动，没起来时 API 照样就绪"""
    import asyncio

    class Down(MockBackend):
        async def ready(self):
            return False

    assert asyncio.run(HybridBackend(MockBackend(), Down()).ready()) is True

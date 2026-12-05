"""同步识别契约（SPEC §5.3 / §5.5 / §10.4 / FR-SERVE-*）。"""

from __future__ import annotations

from api_testkit import png
from biopulse_core.routing import ReleaseRef, RouteWriter, StageRef
from biopulse_core.schema import quotas, tenants
from ocsr_api import orchestrator


def test_requires_auth_and_uses_error_envelope(api):
    r = api.client.post("/v1/ocr/structure", files={"image": ("x.png", png(), "image/png")})
    assert r.status_code == 401
    body = r.json()
    assert body["code"] == "unauthenticated" and body["retryable"] is False
    assert body["request_id"] == r.headers["X-Request-Id"]


def test_ocsr_sync_result_and_cache(api):
    r = api.infer(png(1))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["task_type"] == "ocsr" and body["model"]["version"] == "0.0.0-mock"
    assert r.headers["X-Model-Version"] == "0.0.0-mock" and r.headers["X-Cache"] == "miss"
    assert body["results"], body
    first = body["results"][0]
    for k in ("item_id", "smiles", "smiles_canonical", "inchikey", "confidence", "valid", "bbox", "warnings"):
        assert k in first
    assert {"queue", "decode", "detector", "encoder", "decoder", "total"} <= set(body["timings_ms"])
    again = api.infer(png(1))
    assert again.headers["X-Cache"] == "hit" and again.json()["cached"] is True
    assert again.json()["results"] == body["results"]


def test_invalid_and_small_images(api):
    r = api.infer(b"not an image at all")
    assert r.status_code == 400 and r.json()["code"] == "invalid_image"
    r = api.infer(png(size=(10, 10)))
    assert r.status_code == 422 and r.json()["code"] == "image_too_small"


def test_rate_limit_headers(api):
    with api.state.engine.begin() as conn:
        conn.execute(tenants.insert().values(tenant_id="tiny", name="Tiny"))
        conn.execute(quotas.insert().values(tenant_id="tiny", interactive_rps=1, interactive_burst=2, batch_rps=1,
                                            daily_pages=10))
    h = api.token(tenant="tiny")
    codes = [api.infer(png(i), headers=h).status_code for i in range(3)]
    assert codes[:2] == [200, 200] and codes[2] == 429
    r = api.infer(png(9), headers=h)
    assert r.json()["code"] == "rate_limited" and int(r.headers["Retry-After"]) >= 1
    assert r.headers["X-RateLimit-Limit"] == "2"


def test_idempotency_replay_and_conflict(api):
    h = {"Idempotency-Key": "k-1"}
    a = api.infer(png(2), headers=h)
    b = api.infer(png(2), headers=h)
    assert b.headers.get("X-Idempotent-Replay") == "true" and a.json()["request_id"] == b.json()["request_id"]
    c = api.infer(png(3), headers=h)
    assert c.status_code == 409 and c.json()["code"] == "conflict"


def test_tenant_cross_check(api):
    r = api.infer(png(), headers={"X-Tenant": "other"})
    assert r.status_code == 403
    ok = api.client.post("/v1/ocr/structure", files={"image": ("x.png", png(), "image/png")},
                         headers={**api.token(tenants=["acme", "other"]), "X-Tenant": "other"})
    assert ok.status_code == 200


def test_classification_generic_endpoint(api):
    r = api.infer(png(4), task="pathology-classification")
    assert r.status_code == 200, r.text
    res = r.json()["results"][0]
    assert res["label"] in {"tumor", "normal", "stroma", "necrosis"} and len(res["top_k"]) == 4


def test_routes_canary_and_cache_isolation(api):
    """FR-SERVE-08：灰度切换后缓存 key 随 triton 版本变化，不会脏读。"""
    writer = RouteWriter(api.state.redis)
    stages = [("detector", "ocsr_detector"), ("encoder", "ocsr_encoder"), ("decoder", "ocsr_decoder")]

    def ref(rid, ver, n):
        return ReleaseRef(rid, ver, tuple(StageRef(s, name, n) for s, name in stages))

    writer.init_stable("ocsr", ref("rel-a", "1.0.0", 2026120501))
    api.state.routes.refresh("ocsr")
    assert api.infer(png(5)).headers["X-Model-Version"] == "1.0.0"
    writer.set_canary("ocsr", ref("rel-b", "1.1.0", 2026120502), 100)
    api.state.routes.refresh("ocsr")
    r = api.infer(png(5))
    assert r.headers["X-Model-Version"] == "1.1.0" and r.headers["X-Cache"] == "miss"
    assert ("ocsr_encoder", 2026120502) in api.backend.calls


def test_deadline_returns_504_without_partial(api, monkeypatch):
    monkeypatch.setattr(orchestrator, "API_DEADLINE_S", 0.2)
    api.backend.latency_ms = 500
    r = api.infer(png(6), headers={"X-No-Cache": "true"})
    assert r.status_code == 504 and r.json()["code"] == "inference_timeout" and "results" not in r.json()


def test_backend_failure_maps_to_503(api):
    api.backend.fail = {"ocsr_detector"}
    r = api.infer(png(7))
    assert r.status_code == 503 and r.json()["retryable"] is True


def test_low_confidence_prediction_events(api):
    for i in range(8):
        api.infer(png(10 + i))
    api.state.publisher.flush()
    events = api.state.bus.consume("biopulse.prediction.v1", "t", "c", count=100, block_ms=0)
    assert events
    payload = events[0][1].payload
    assert {"item_id", "tenant", "model_version", "arm", "confidence", "review_reason"} <= set(payload)


def test_platform_service_account_can_act_for_tenant(api):
    svc = api.token(sub="job-worker", tenant="platform", roles=["service"], tenants=["*"])
    r = api.client.post("/v1/ocr/structure", files={"image": ("x.png", png(8), "image/png")},
                        headers={**svc, "X-Tenant": "acme", "X-Job-Id": "job-1", "X-Page-No": "0"})
    assert r.status_code == 200
    user = api.token(sub="eve", tenant="evil", roles=["viewer"], tenants=["*"])
    r = api.client.post("/v1/ocr/structure", files={"image": ("x.png", png(8), "image/png")},
                        headers={**user, "X-Tenant": "acme"})
    assert r.status_code == 403

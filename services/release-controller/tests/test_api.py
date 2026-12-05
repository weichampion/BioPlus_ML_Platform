from __future__ import annotations

from fastapi.testclient import TestClient
from rc_testkit import make_source
from release_controller.app import create_app

H = {"X-Internal-Token": "tok", "X-Actor": "alice"}


def body(env, run_id: str, version: str = "1.0.0") -> dict:
    return {"training_run_id": run_id, "task": "ocsr", "semantic_version": version, "mlflow_run_id": "m",
            "dataset_version": "ocsr-v1.3", "git_sha": "abc", "source_uri": str(make_source(
                env.tmp, ["detector", "encoder", "decoder"]))}


def test_create_is_idempotent_by_training_run(env):
    """AC-REL-06：同一训练 run 重复触发 → 只有一个 release。"""
    app = create_app(env.settings, reconciler=env.rec, specs=env.specs, run_loop=False)
    with TestClient(app) as c:
        b = body(env, "run-x")
        r1 = c.post("/v1/releases", json=b, headers=H)
        r2 = c.post("/v1/releases", json=b, headers=H)
        assert r1.status_code == 201 and r2.status_code == 200
        assert r1.json()["release_id"] == r2.json()["release_id"]
        assert len(c.get("/v1/releases", headers=H).json()["items"]) == 1
        assert c.post("/v1/releases", json=b).status_code == 401


def test_full_flow_over_http(env):
    app = create_app(env.settings, reconciler=env.rec, specs=env.specs, run_loop=False)
    with TestClient(app) as c:
        first = c.post("/v1/releases", json=body(env, "r1", "1.0.0"), headers=H).json()
        env.rec.run_until_idle()
        second = c.post("/v1/releases", json=body(env, "r2", "1.1.0"), headers=H).json()
        env.rec.run_until_idle()
        rid = second["release_id"]
        assert c.get(f"/v1/releases/{rid}", headers=H).json()["state"] == "CANARY"
        assert c.post(f"/v1/releases/{rid}/weight", json={"weight": 50}, headers=H).json()["canary_weight"] == 50
        assert c.post(f"/v1/releases/{first['release_id']}/promote", headers=H).status_code == 409
        r = c.post(f"/v1/releases/{rid}/rollback", json={"reason": "test"}, headers=H).json()
        assert r["state"] == "ROLLED_BACK"
        assert any(e["actor"] == "alice" for e in r["events"])
        assert c.get("/v1/routes/ocsr", headers=H).json()["stable"]["release_id"] == first["release_id"]
        assert c.post("/v1/releases", json={**body(env, "r3"), "task": "nope"}, headers=H).status_code == 422

"""端到端：训练产物 → 发布（门禁在独立子进程）→ 线上按路由切版本 → 灰度 → 回滚 → 反馈闭环。

覆盖 AC-REL-01/03/06、AC-WEB-04（API 驱动，无 kubectl）、FR-SERVE-08、FR-PROD-03。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest
from api_testkit import Api, png
from biopulse_core.routing import RouteWriter
from biopulse_ml.demo import make_artifact
from biopulse_tasks import load_taskspec_dir
from biopulse_tasks.repo import TaskSpecRepository
from fastapi.testclient import TestClient
from job_worker.miner import HardExampleMiner
from release_controller.app import create_app as create_controller
from release_controller.artifact import ArtifactBuilder, HmacSigner
from release_controller.gates import SubprocessGateRunner
from release_controller.guardrail import StaticSli
from release_controller.machine import ControllerConfig, Deps, Reconciler
from release_controller.model_server import FakeModelServer
from release_controller.store import ReleaseStore
from release_controller.sync import NoopSync

ROOT = Path(__file__).resolve().parents[1]
SPECS = load_taskspec_dir(ROOT / "tasks")


@pytest.fixture()
def platform(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))   # 门禁子进程可 import
    api_tmp = tmp_path / "api"
    api_tmp.mkdir()
    api = Api(api_tmp)
    engine = api.state.engine
    rec = Reconciler(Deps(
        store=ReleaseStore(engine), specs=TaskSpecRepository(engine, ROOT / "tasks").get,
        builder=ArtifactBuilder(tmp_path / "artifacts", HmacSigner("k"), store=api.state.store),
        gates=SubprocessGateRunner(taskspec_dir=str(ROOT / "tasks")), server=FakeModelServer(), sync=NoopSync(),
        routes=RouteWriter(api.state.redis), sli=StaticSli(),
        config=ControllerConfig(owner="e2e", warmup_n=5, require_warmup_samples=True, guardrail_interval_s=0)))
    ctrl = TestClient(create_controller(api.settings, reconciler=rec, run_loop=False))
    api.state.controller_client = ctrl
    yield api, rec, tmp_path
    api.close()


def drive(rec, rid, until, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rec.run_until_idle()
        state = rec.d.store.get(rid)["state"]
        if state in until:
            return state
        time.sleep(0.2)
    raise AssertionError(f"release stuck in {rec.d.store.get(rid)['state']}")


def release(api, tmp, run, version, quality="good"):
    src = make_artifact(SPECS["ocsr"], tmp / f"train-{run}", quality, n=120)
    body = {"training_run_id": run, "task": "ocsr", "semantic_version": version, "mlflow_run_id": f"mlf-{run}",
            "dataset_version": "ocsr-v1.3", "git_sha": "abc1234", "source_uri": str(src)}
    r = api.client.post("/v1/releases", json=body, headers=api.token())
    assert r.status_code == 201, r.text
    again = api.client.post("/v1/releases", json=body, headers=api.token())
    assert again.json()["release_id"] == r.json()["release_id"]                       # AC-REL-06
    return r.json()["release_id"]


def serving_version(api, seed=1):
    api.state.routes.refresh("ocsr")
    return api.infer(png(seed), headers={"X-No-Cache": "true"}).headers["X-Model-Version"]


def test_train_to_serve_canary_rollback(platform):
    api, rec, tmp = platform
    r1 = release(api, tmp, "run-1", "1.0.0")
    assert drive(rec, r1, {"SUCCEEDED", "FAILED", "GATE_FAILED"}) == "SUCCEEDED"
    detail = api.client.get(f"/v1/releases/{r1}", headers=api.token()).json()
    gate_step = next(s for s in detail["steps"] if s["step"] == "GATE_REPORT")
    assert set(gate_step["output"]["reports"]) == {"G1_export", "G2_runtime", "G3_perf", "G4_quality"}
    assert serving_version(api) == "1.0.0"

    # 坏模型：被门禁拦截，线上不受影响（AC-REL-03）
    bad = release(api, tmp, "run-bad", "1.0.1", quality="bad")
    assert drive(rec, bad, {"GATE_FAILED", "FAILED", "CANARY"}) == "GATE_FAILED"
    assert serving_version(api) == "1.0.0"

    # 新模型：自动到 canary（AC-REL-01），API 驱动 5%→100%→promote→rollback（AC-WEB-04）
    r2 = release(api, tmp, "run-2", "1.1.0")
    assert drive(rec, r2, {"CANARY", "FAILED", "GATE_FAILED"}) == "CANARY"
    models = api.client.get("/v1/models", headers=api.token()).json()["models"]
    ocsr = next(m for m in models if m["task"] == "ocsr")
    assert ocsr["canary"]["release_id"] == r2 and ocsr["canary_weight"] == 1
    assert api.client.post(f"/v1/releases/{r2}/weight", json={"weight": 100}, headers=api.token()).status_code == 200
    assert serving_version(api, 2) == "1.1.0"
    assert api.client.post(f"/v1/releases/{r2}/promote", headers=api.token()).json()["state"] == "SUCCEEDED"
    assert serving_version(api, 3) == "1.1.0"
    t0 = time.monotonic()
    rb = api.client.post(f"/v1/releases/{r2}/rollback", json={"reason": "drill"}, headers=api.token())
    assert rb.status_code == 200 and rb.json()["state"] == "ROLLED_BACK" and time.monotonic() - t0 < 10
    assert serving_version(api, 4) == "1.0.0"

    viewer = api.token(sub="v", roles=["viewer"])
    assert api.client.post(f"/v1/releases/{r1}/rollback", headers=viewer).status_code == 403
    assert api.client.post(f"/v1/releases/{r1}/promote", headers=api.token()).status_code == 409


def test_feedback_closes_the_loop(platform):
    api, _, _ = platform
    for i in range(12):
        api.infer(png(100 + i))
    api.state.publisher.flush()
    api.state.spool.flush()
    HardExampleMiner(engine=api.state.engine, bus=api.state.bus, store=api.state.store).run_once(block_ms=0)
    items = api.client.post("/v1/review/items/claim", json={"limit": 5}, headers=api.token()).json()["items"]
    assert items, "low-confidence predictions should reach the review queue"
    detail = api.client.get(f"/v1/review/items/{items[0]['item_id']}", headers=api.token()).json()
    assert "image_url" in detail                                                   # 原图已异步落 bronze
    r = api.client.post("/v1/feedback", json={"item_id": items[0]["item_id"], "verdict": "corrected",
                                               "payload": {"smiles": "CCO"}}, headers=api.token())
    assert r.status_code == 202
    api.state.publisher.flush()
    fb = api.state.bus.consume("biopulse.feedback.v1", "trainer", "c", block_ms=0)
    assert fb and fb[0][1].payload["payload"] == {"smiles": "CCO"}

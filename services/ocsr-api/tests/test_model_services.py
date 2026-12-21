"""在线接口（C-38）：部署 → 首个请求自动启动 → 转发 → 空闲停掉 → 换版本，走真实的 runstore.py / runjob.py。"""
from __future__ import annotations

import datetime as dt
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from biopulse_core.db import utcnow
from biopulse_core.schema import model_services
from ocsr_api.routers import model_services as ms
from sqlalchemy import select, update
from test_code_runs import SVC, env, rig  # noqa: F401
from test_trained_models import INFER, TRAIN, run_env, train

YML = ("command: python3 train.py\nserve: {command: python3 serve.py, port: 9000, health: /health}\n"
       "model: {name: demo}\n")


@pytest.fixture
def served(rig, monkeypatch):  # noqa: F811
    api, cl, h, _, _, tmp, _ = rig
    monkeypatch.setattr(ms, "POLL_S", 0.01)
    monkeypatch.setattr(ms, "WAKE_WAIT_S", 0.3)
    ms._touched.clear()
    rid, _, _ = train(api, cl, h, tmp, {"train.py": TRAIN, "infer.py": INFER, "serve.py": "x = 1",
                                        "biopulse.yaml": YML}, model_name="demo")
    seen = []

    async def body():
        yield b'{"digit": 7}'

    def pod(req):
        if not ready(cl):
            raise httpx.ConnectError("refused")
        seen.append(req)
        return httpx.Response(201, content=body(), headers={"set-cookie": "a=b", "x-model": "v1",
                                                            "content-type": "application/json"})
    api.state.workspace_runtime.serve_transport = httpx.MockTransport(pod)
    m = api.client.get("/v1/trained-models", headers=h).json()["items"][0]
    return api, cl, h, tmp, m, seen, rid


def ready(cl):
    return any(c["status"] == "True" for p in cl.pods for c in p["status"].get("conditions", []))


def pod_of(cl, phase="Running", ok=True, **st):
    cl.pods[:] = [{"metadata": {"creationTimestamp": dt.datetime.now(dt.UTC).isoformat(), "labels": {}}, "status": {
        "phase": phase, "conditions": [{"type": "Ready", "status": str(ok)}],
        "containerStatuses": [{"state": {"running": {}}}], **st}}]


def deploy(api, h, m, **kw):
    return api.client.post("/v1/model-services", headers=h, json={
        "name": "digit", "model_id": m["model_id"], "command": "python3 serve.py", "port": 9000, "health": "/health",
        "gpumem_mb": 0, **kw})


def one(api, h):
    return api.client.get("/v1/model-services", headers=h).json()["items"][0]


def test_deploy_call_sleep_wake(served):
    api, cl, h, tmp, m, seen, rid = served
    assert m["serve"] == {"command": "python3 serve.py", "port": 9000, "health": "/health"}
    r = deploy(api, h, m)
    assert r.status_code == 201, r.text
    sid, key = r.json()["service_id"], r.json()["api_key"]
    assert r.json()["start_error"] is None and key.startswith("bps_")
    tpl = cl.jobs[sid]["spec"]["template"]
    e, ct = run_env(tpl), tpl["spec"]["containers"][0]
    assert (e["PORT"], e["MODEL_DIR"], e["RUN_SERVICE"]) == ("9000", "/data/trained/demo/v1", "1")
    assert ct["readinessProbe"]["httpGet"] == {"path": "/health", "port": 9000}
    assert key not in str(tpl) and tpl["spec"]["automountServiceAccountToken"] is False
    assert cl.svcs[sid]["spec"]["type"] == "ClusterIP"
    row = one(api, h)
    assert row["state"] in ("queued", "starting") and not {"key_sha256", "store_id"} & set(row)

    def call(k=key, path="predict?a=1", **kw):
        return api.client.post(f"/v1/serve/digit/{path}", headers={"Authorization": f"Bearer {k}", "Cookie": "s=1",
                                                                   "X-Tenant": "t"}, content=b"IMG", **kw)
    r = call()
    assert r.status_code == 503 and r.headers["retry-after"] == "15" and "还没有就绪" in r.json()["details"]["reason"]
    pod_of(cl)
    r = call()
    assert r.status_code == 201 and r.json() == {"digit": 7}
    assert r.headers["x-model"] == "v1" and "set-cookie" not in r.headers and "sandbox" in r.headers[
        "content-security-policy"]
    req = seen[-1]
    assert str(req.url) == f"http://{sid}.bp-dev.svc.cluster.local:9000/predict?a=1" and req.content == b"IMG"
    assert not {"authorization", "x-api-key", "cookie", "x-tenant"} & set(req.headers)      # 凭证不给用户代码
    assert one(api, h)["state"] == "ready"
    assert ms._inflight[sid] == 0

    n = len(seen)
    assert call("bps_wrong").status_code == 401 and call("nope").status_code == 401
    assert api.client.post("/v1/serve/digit/predict").status_code == 401
    assert api.client.post("/v1/serve/none/predict", headers={"Authorization": f"Bearer {key}"}).status_code == 401
    viewer = api.token(roles=["viewer"], sub="v")
    assert api.client.post("/v1/serve/digit/predict", headers=viewer).status_code == 403 and len(seen) == n
    assert api.client.post("/v1/serve/digit/predict", headers=h).status_code == 201         # 页面上测试
    assert "authorization" not in seen[-1].headers

    assert api.client.delete(f"/v1/trained-models/{m['model_id']}", headers=h).status_code == 409
    with api.state.engine.begin() as conn:
        conn.execute(update(model_services).values(last_used_at=utcnow() - dt.timedelta(minutes=11)))
    ms.sync_all(api.state)
    assert one(api, h)["state"] == "asleep" and sid not in cl.jobs                           # 空闲 → 归还资源
    cl.pods.clear()
    assert call().status_code == 503 and sid in cl.jobs                                      # 有请求 → 又启动
    new = api.client.post(f"/v1/model-services/{sid}/key", headers=h).json()["api_key"]
    pod_of(cl)
    assert call().status_code == 401 and call(new).status_code == 201

    assert api.client.post(f"/v1/model-services/{sid}/stop", headers=h).status_code == 202
    assert call(new).status_code == 409 and sid not in cl.jobs and one(api, h)["state"] == "off"
    other = api.token(roles=["ml-engineer"], sub="wang")
    assert api.client.delete(f"/v1/model-services/{sid}", headers=other).status_code == 403
    with api.state.engine.connect() as conn:
        store = tmp / "runs" / conn.execute(select(model_services.c.store_id)).scalar()
    assert store.exists()
    assert api.client.delete(f"/v1/model-services/{sid}", headers=h).status_code == 200
    assert not store.exists() and sid not in cl.svcs and (tmp / "runs" / rid).exists()
    assert call(new).status_code == 401 and deploy(api, h, m).status_code == 201             # 名字可以再用


def test_failed_start_is_not_retried_until_asked(served):
    api, cl, h, tmp, m, _, _ = served
    sid = deploy(api, h, m).json()["service_id"]
    with api.state.engine.connect() as conn:
        store = conn.execute(select(model_services.c.store_id)).scalar()
    job = tmp / "runs" / store / "job"
    e = {k: v for k, v in run_env(cl.jobs[sid]["spec"]["template"]).items() if k.startswith("RUN_")}
    base = {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "JOB_DIR": str(job), **e}
    for _ in range(2):                                                                       # 反复启动，日志从头记
        subprocess.run([sys.executable, str(SVC / "runjob.py")], check=True, capture_output=True, timeout=60, env=base)
    pod_of(cl, "Succeeded", False)
    ms.sync_all(api.state)
    got = one(api, h)
    assert got["state"] == "failed" and "服务进程自己退出了" in got["detail"] and sid not in cl.jobs
    text = api.client.get(f"/v1/model-services/{sid}/log", headers=h).json()["text"]
    assert text.count("启动服务") == 1
    r = api.client.post("/v1/serve/digit/x", headers=h)
    assert r.status_code == 503 and "启动失败" in r.json()["details"]["reason"] and sid not in cl.jobs
    cl.pods.clear()
    assert api.client.post(f"/v1/model-services/{sid}/start", headers=h).status_code == 202 and sid in cl.jobs

    pod_of(cl)                                                                               # 就绪过再退出：自动恢复
    ms.sync_all(api.state)
    pod_of(cl, "Failed", False, containerStatuses=[{"state": {"terminated": {"exitCode": 137}}}])
    ms.sync_all(api.state)
    got = one(api, h)
    assert got["state"] == "asleep" and "内存不足" in got["detail"]


def test_change_model_keeps_address_and_key(served):
    api, cl, h, tmp, m, seen, rid = served
    d = deploy(api, h, m, gpumem_mb=2048).json()
    sid, lease = d["service_id"], cl.leases[-1]
    assert lease["holder"] == sid and lease["preemptible"] is False
    assert one(api, h)["state"] == "queued"
    v2 = api.client.post(f"/v1/code-runs/{rid}/model", headers=h, json={"name": "demo-b"}).json()
    body = {"model_id": v2["model_id"], "command": "python3 serve.py", "port": 9001, "health": "", "gpumem_mb": 2048}
    other = api.token(roles=["ml-engineer"], sub="wang")
    assert api.client.patch(f"/v1/model-services/{sid}", headers=other, json=body).status_code == 403
    stores = set(os.listdir(tmp / "runs"))
    r = api.client.patch(f"/v1/model-services/{sid}", headers=h, json=body)
    assert r.status_code == 200 and lease["state"] == "ENDED"
    tpl = cl.leases[-1]["pod_template"]
    assert run_env(tpl)["MODEL_DIR"] == "/data/trained/demo-b/v1" and cl.svcs[sid]["spec"]["ports"][0]["port"] == 9001
    assert tpl["spec"]["containers"][0]["readinessProbe"]["tcpSocket"] == {"port": 9001}
    assert len(os.listdir(tmp / "runs")) == len(stores)                                      # 旧的副本已清理
    assert (one(api, h)["model_name"], one(api, h)["model_version"]) == ("demo-b", 1)
    pod_of(cl)
    r = api.client.post("/v1/serve/digit/p", headers={"X-API-Key": d["api_key"]}, content=b"1")
    assert r.status_code == 201 and seen[-1].url.port == 9001


def test_rejects_bad_input(served, monkeypatch):
    api, cl, h, tmp, m, _, _ = served
    for bad in ({"name": "Bad/x"}, {"port": 80}, {"health": "x y"}, {"command": " "}, {"gpumem_mb": 5},
                {"idle_minutes": 1}):
        assert deploy(api, h, m, **bad).status_code == 422, bad
    assert deploy(api, h, {"model_id": "mdl-none"}).status_code == 404
    n = len(os.listdir(tmp / "runs"))
    assert deploy(api, h, m).status_code == 201 and deploy(api, h, m).status_code == 409
    assert len(os.listdir(tmp / "runs")) == n + 1
    pod_of(cl)
    monkeypatch.setattr(ms, "MAX_BODY", 10)
    assert api.client.post("/v1/serve/digit/p", headers=h, content=b"x" * 11).status_code == 413
    monkeypatch.setattr(ms, "MAX_INFLIGHT", 0)
    assert api.client.post("/v1/serve/digit/p", headers=h, content=b"x").status_code == 429


def test_service_process_stops_cleanly(served):
    """停掉时用户进程收到 SIGTERM；重启沿用同一个目录"""
    api, cl, h, tmp, m, _, _ = served
    deploy(api, h, m, command="echo up; exec sleep 60")
    with api.state.engine.connect() as conn:
        job = tmp / "runs" / conn.execute(select(model_services.c.store_id)).scalar() / "job"
    env_ = {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "JOB_DIR": str(job), "RUN_SERVICE": "1",
            "RUN_COMMAND": "echo up; exec sleep 60"}
    p = subprocess.Popen([sys.executable, str(SVC / "runjob.py")], env=env_, stdout=subprocess.DEVNULL)
    for _ in range(100):
        if (job / "log.txt").exists() and "up\n" in (job / "log.txt").read_text():
            break
        time.sleep(0.1)
    p.send_signal(signal.SIGTERM)
    assert p.wait(10) == 0 and "terminated" in (job / "status.json").read_text()

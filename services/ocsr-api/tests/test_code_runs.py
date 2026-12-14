"""正式运行（C-35）：真实的 runstore.py / runjob.py + K8s、仲裁器替身，走完 提交 → 冻结 → 运行 → 结果。"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from test_workspaces import env  # noqa: F401

SVC = Path(__file__).resolve().parents[3] / "deploy" / "workspaces"


@pytest.fixture
def rig(env, tmp_path, monkeypatch):  # noqa: F811
    api, cl, admin, img = env
    (tmp_path / "homes").mkdir()
    (tmp_path / "runs").mkdir()
    for k, v in {"HOMES": tmp_path / "homes", "RUNS": tmp_path / "runs", "RUNSTORE_TOKEN": "s3cret"}.items():
        monkeypatch.setenv(k, str(v))
    spec = importlib.util.spec_from_file_location("runstore", SVC / "runstore.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.MIN_FREE = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), mod.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    api.state.workspace_runtime.runs = httpx.Client(base_url=f"http://127.0.0.1:{srv.server_port}", trust_env=False,
                                                    headers={"Authorization": "Bearer s3cret"})
    wid = api.client.post("/v1/workspaces", headers=admin,
                          json={"name": "w", "image_id": img["python"], "gpumem_mb": 0}).json()["workspace_id"]
    code = tmp_path / "homes" / wid / "proj"
    code.mkdir(parents=True)
    (code / "train.py").write_text(
        "import json,os\nos.makedirs('out',exist_ok=True)\nopen('out/model.bin','w').write('m'*10)\n"
        "print({'loss': 2.0, 'epoch': 0.5})\nprint(json.dumps({'loss': 1.0, 'epoch': 1.0}))\n"
        "print(json.dumps({'acc': 0.9}))\nprint({'num_beams': 4, 'early': True})\n"
        "print(' 50%|###   | 1/2 [00:01<00:01]\\x1b[A')\nprint('\\x1b[31m红\\x1b[0m')\n")
    yield api, cl, api.token(roles=["ml-engineer"], sub="lin"), wid, code, tmp_path, mod
    srv.shutdown()
    srv.server_close()


def submit(api, h, wid, **kw):
    return api.client.post("/v1/code-runs", headers=h, json={"name": "r", "workspace_id": wid, "dir": "proj",
                                                             "command": "python3 train.py", **kw})


def execute(tmp_path, rid, tpl):
    e = {x["name"]: x["value"] for x in tpl["spec"]["containers"][0]["env"]}
    subprocess.run([sys.executable, str(SVC / "runjob.py")], check=True, capture_output=True, timeout=60, env={
        "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "JOB_DIR": str(tmp_path / "runs" / rid / "job"),
        "PYTHONUNBUFFERED": "1", **{k: v for k, v in e.items() if k.startswith("RUN_")}})


def test_gpu_run_freezes_code_and_keeps_results(rig):
    api, cl, h, wid, code, tmp, _ = rig
    r = submit(api, h, wid, smoke_command="python3 train.py")
    assert r.status_code == 201, r.text
    rid = r.json()["run_id"]
    lease = cl.leases[-1]
    assert (lease["holder"], lease["gpumem_mb"], lease["preemptible"]) == (rid, 6144, False)
    spec = lease["pod_template"]["spec"]
    vols = {m["mountPath"]: (m.get("subPath"), m["readOnly"]) for m in spec["containers"][0]["volumeMounts"]
            if "readOnly" in m}
    assert vols["/home/dev"] == (wid, True) and vols["/job"] == (f"{rid}/job", False)
    assert spec["securityContext"]["runAsNonRoot"] and spec["automountServiceAccountToken"] is False
    assert not any(w in str(spec).upper() for w in ("SECRET", "PASSWORD", "RUNSTORE"))        # 用户代码拿不到任何凭据

    got = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()
    assert (got["status"], got["phase"]) == ("queued", "queued")
    (code / "train.py").write_text("raise SystemExit('改坏了')")                              # 提交后再改不影响
    lease["state"] = "HELD"
    execute(tmp, rid, lease["pod_template"])
    got = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()
    assert got["status"] == "succeeded", got
    assert got["metrics"]["loss"] == 1.0 and got["metrics"]["acc"] == 0.9
    assert [p["loss"] for p in got["points"] if "loss" in p] == [2.0, 1.0]                   # 试跑的不算
    assert [f["path"] for f in got["files"]] == ["out/model.bin"]
    assert "num_beams" not in got["metrics"]
    log = api.client.get(f"/v1/code-runs/{rid}/log", headers=h).json()["text"]
    assert "试跑通过" in log and "\n红\n" in log and "50%" not in log and "\x1b" not in log

    url = api.client.post(f"/v1/code-runs/{rid}/download", headers=h, params={"path": "out/model.bin"}).json()["url"]
    assert api.client.get(url).content == b"m" * 10
    assert api.client.get(url.replace("model.bin", "other.bin")).status_code == 403

    again = api.client.post("/v1/code-runs", headers=h, json={"name": "r2", "workspace_id": wid, "from_run": rid,
                                                              "command": "python3 train.py"}).json()["run_id"]
    a, b = (api.client.get(f"/v1/code-runs/{x}", headers=h).json() for x in (rid, again))
    assert a["code"]["sha256"] == b["code"]["sha256"] and b["files"] == []


def test_failures_are_explained(rig):
    api, cl, h, wid, code, tmp, _ = rig
    (code / "bad.py").write_text("def x(:\n")
    r = submit(api, h, wid)
    assert r.status_code == 422 and "bad.py 第 1 行" in r.json()["details"]["reason"]
    assert not os.listdir(tmp / "runs") and len(cl.leases) == 0
    (code / "bad.py").unlink()

    rid = submit(api, h, wid, smoke_command="python3 -c 'import nope_pkg'").json()["run_id"]
    cl.leases[-1]["state"] = "HELD"
    execute(tmp, rid, cl.leases[-1]["pod_template"])
    got = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()
    assert got["status"] == "failed" and got["failed_at"] == "smoke" and "nope_pkg" in got["reason"]
    assert got["points"] == []

    rid = submit(api, h, wid).json()["run_id"]                                                # Pod 根本没起来
    cl.leases[-1].update(state="ENDED", end_reason="job_start_failed: quota")
    got = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()
    assert got["status"] == "failed" and "quota" in got["reason"]


def test_memory_kill_is_explained(rig):
    api, cl, h, wid, *_ = rig
    rid = submit(api, h, wid, gpumem_mb=0).json()["run_id"]
    cl.pods = [{"metadata": {"labels": {}}, "status": {"phase": "Failed", "containerStatuses": [
        {"state": {"terminated": {"reason": "Error", "exitCode": 137}}}]}}]
    got = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()
    assert got["status"] == "failed" and "内存不足" in got["reason"]


def test_cancel_delete_and_permissions(rig):
    api, cl, h, wid, code, tmp, _ = rig
    rid = submit(api, h, wid).json()["run_id"]
    assert api.client.delete(f"/v1/code-runs/{rid}", headers=h).status_code == 409
    assert api.client.post(f"/v1/code-runs/{rid}/cancel", headers=h).status_code == 202
    assert cl.leases[-1]["state"] == "ENDED"
    assert api.client.get("/v1/code-runs", headers=h).json()["items"][0]["status"] == "canceled"
    other = api.token(roles=["ml-engineer"], sub="wang")
    assert api.client.delete(f"/v1/code-runs/{rid}", headers=other).status_code == 403
    assert api.client.delete(f"/v1/code-runs/{rid}", headers=h).status_code == 200
    assert not (tmp / "runs" / rid).exists()
    viewer = api.token(roles=["viewer"], sub="v")
    assert api.client.get("/v1/code-runs", headers=viewer).status_code == 403
    assert submit(api, viewer, wid).status_code == 403


def test_store_never_leaves_its_directories(rig):
    api, cl, h, wid, code, tmp, _ = rig
    (tmp / "secret.txt").write_text("top")
    (code / "leak").symlink_to(tmp / "secret.txt")
    pre = api.client.get(f"/v1/workspaces/{wid}/run-preview", headers=h, params={"dir": "proj"}).json()
    assert pre["skipped_links"] == ["leak"] and pre["entries"] == ["train.py"]
    assert api.client.get(f"/v1/workspaces/{wid}/run-preview", headers=h,
                          params={"dir": "../../runs"}).status_code == 422
    rid = submit(api, h, wid).json()["run_id"]
    work = tmp / "runs" / rid / "job" / "work"
    (work / "evil").symlink_to(tmp / "secret.txt")                                           # 训练代码造的链接
    (work.parent / "log.txt").symlink_to(tmp / "secret.txt")
    for path in ("evil", "../../manifest.json", "../../../../secret.txt"):
        url = api.client.post(f"/v1/code-runs/{rid}/download", headers=h, params={"path": path}).json()["url"]
        assert api.client.get(url).status_code == 404
    assert api.client.get(f"/v1/code-runs/{rid}/log", headers=h).json()["text"] == ""
    anon = httpx.get(f"{api.state.workspace_runtime.runs.base_url}/runs/{rid}", trust_env=False)
    assert anon.status_code == 401


def test_cpu_run_is_a_plain_job(rig):
    api, cl, h, wid, *_ = rig
    rid = submit(api, h, wid, gpumem_mb=0).json()["run_id"]
    assert rid in cl.jobs and not cl.leases
    assert submit(api, h, wid, gpumem_mb=500).status_code == 422
    assert api.client.get(f"/v1/code-runs/{rid}", headers=h).json()["phase"] == "starting"

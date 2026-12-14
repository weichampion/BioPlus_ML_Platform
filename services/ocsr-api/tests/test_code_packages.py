"""本地上传代码包（C-36）：上传 → 检查 → 直接运行 / 构建镜像后运行。BuildKit 和镜像仓库用替身。"""
from __future__ import annotations

import http.server
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
import threading
import time
import zipfile

import pytest
from test_code_runs import SVC, env, execute, rig  # noqa: F401

TRAIN = "import os\nos.makedirs('out',exist_ok=True)\nopen('out/m.bin','w').write('m')\n" \
        "print({'loss': 0.5, 'step': 1})\n"


def zipped(files: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()


def upload(api, h, data, name="pkg.zip"):
    return api.client.post("/v1/code-packages", headers=h, params={"filename": name}, content=data)


def submit(api, h, pkg, **kw):
    return api.client.post("/v1/code-runs", headers=h, json={"name": "r", "package_id": pkg, "gpumem_mb": 0, **kw})


def wait(api, h, rid, done):
    for _ in range(100):
        got = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()
        if done(got):
            return got
        time.sleep(0.05)
    raise AssertionError(got)


@pytest.fixture
def builder(rig, tmp_path, monkeypatch):  # noqa: F811
    """假的 buildctl：Dockerfile 里有 boom 就失败，有 slow 就一直不结束；仓库返回 config.json 里写的镜像配置"""
    fake, sock, calls = tmp_path / "buildctl", tmp_path / "bk.sock", tmp_path / "calls"
    cfg = {"WorkingDir": "/app", "Entrypoint": ["python"], "Cmd": ["train.py", "--a b"], "Env": ["PATH=/x"]}
    sock.touch()
    fake.write_text(f"""#!{sys.executable}
import json, sys, time
o = dict(a[2:].split("=", 1) for a in sys.argv[2:] if "=" in a)
loc = dict(a.split("=", 2)[1:] for a in sys.argv if a.startswith("--local="))
text = open(loc["dockerfile"] + "/" + o["opt"].split("=", 1)[1]).read()
open({str(calls)!r}, "a").write(text + "\\n---\\n")
print("#1 [internal] load"); print("#2 sha256:abc 1MB / 2MB"); print("#3 0.5 Collecting torch")
if "slow" in text: time.sleep(60)
if "boom" in text:
    print('ERROR: failed to solve: process "/bin/sh -c boom" did not complete successfully: exit code: 127')
    sys.exit(1)
json.dump({{"containerimage.digest": "sha256:d1"}}, open(o["metadata-file"], "w"))
""")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    deleted = []

    class Reg(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = {"config": cfg if "/blobs/" in self.path else {"digest": "sha256:c"}}
            body = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_DELETE(self):
            deleted.append(self.path)
            self.send_response(202)
            self.end_headers()

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Reg)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    mod = rig[-1]
    monkeypatch.setattr(mod, "BUILDCTL", str(fake))
    monkeypatch.setattr(mod, "REGISTRY", f"127.0.0.1:{srv.server_port}")
    monkeypatch.setenv("BUILDKIT_HOST", f"unix://{sock}")
    yield cfg, calls, deleted
    srv.shutdown()


def test_plain_package_runs_on_the_platform_image(rig):  # noqa: F811
    api, cl, h, _, _, tmp, _ = rig
    r = upload(api, h, zipped({"项目/train.py": TRAIN, "项目/outputs/seed.txt": "x", "项目/.git/config": "x",
                               "__MACOSX/x": "",
                               "项目/biopulse.yaml": "command: python3 train.py\ncpu: 2\n"}), "项目.zip")
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["deploy"] == {"mode": "direct", "dockerfile": None, "reason": None, "kind": "python"}
    assert d["config"] == {"command": "python3 train.py", "cpu": 2} and d["skipped"] == [".git"] and d["files"] == 3
    assert submit(api, h, d["package_id"]).status_code == 422                                # 没有命令
    rid = submit(api, h, d["package_id"], command="python3 train.py").json()["run_id"]
    tpl = cl.jobs[rid]["spec"]["template"]
    assert "homes" not in str(tpl["spec"]["volumes"]) and "initContainers" not in tpl["spec"]
    execute(tmp, rid, tpl)
    got = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()
    assert got["status"] == "succeeded" and got["package_name"] == "项目.zip" and got["workspace_name"] is None
    assert [f["path"] for f in got["files"]] == ["out/m.bin"]
    assert api.client.get("/v1/code-runs", headers=h).json()["items"][0]["run_id"] == rid
    again = api.client.post("/v1/code-runs", headers=h, json={"name": "r", "from_run": rid, "gpumem_mb": 0,
                                                              "command": "python3 train.py"})
    assert again.status_code == 201 and len(cl.jobs) == 3


def test_packages_that_cannot_run_are_refused(rig):  # noqa: F811
    api, cl, h, _, _, tmp, mod = rig

    def reason(files):
        d = upload(api, h, zipped(files)).json()
        r = submit(api, h, d["package_id"], command="x")
        assert r.status_code == 422 and r.json()["details"]["reason"] == d["deploy"]["reason"]
        return d["deploy"]["reason"]
    assert "没有 Dockerfile" in reason({"README.md": "x"})
    assert "docker-compose" in reason({"docker-compose.yml": "x"})
    assert "包里没有 deploy/Dockerfile" in reason({"ptp.yaml": "build: {dockerfile: deploy/Dockerfile}"})
    assert "没有启用" in reason({"Dockerfile": "FROM x"})
    assert "没有启用" in reason({"main.py": "", "ptp.yaml": "build: {pip: [requests]}"})

    def refused(data, name="a.zip"):
        r = upload(api, h, data, name)
        assert r.status_code == 422, r.text
        return r.json()["details"]["reason"]
    assert "不安全" in refused(zipped({"../../x.py": ""})) and "不安全" in refused(zipped({"C:/x.py": ""}))
    assert "只支持" in refused(b"Rar!....") and "写得不对" in refused(zipped({"a.py": "", "biopulse.yaml": "a: ["}))
    t = io.BytesIO()
    with tarfile.open(fileobj=t, mode="w:gz") as f:
        link = tarfile.TarInfo("leak")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        f.addfile(link)
    assert "不安全" in refused(t.getvalue(), "a.tar.gz")
    mod.MAX_CODE = 1000
    assert "2 GB" in refused(_deflated({"a.py": "x" * 2000}))
    assert not [x for x in os.listdir(tmp / "runs") if x.startswith("run-")] and len(cl.jobs) <= 1
    viewer = api.token(roles=["viewer"], sub="v")
    assert upload(api, viewer, zipped({"a.py": ""})).status_code == 403


def _deflated(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()


def test_names_from_windows_archives(rig):  # noqa: F811
    api, _, h, _, _, tmp, mod = rig
    raw = zipped({"aaaaaa": "print(1)"}).replace(b"aaaaaa", b"\xd1\xb5\xc1\xb7aa")           # “训练”的 GBK 编码
    d = upload(api, h, raw).json()
    assert [f for f in os.listdir(tmp / "runs" / d["package_id"] / "src")] == ["训练aa"]
    os.utime(tmp / "runs" / d["package_id"], (0, 0))                                        # 过期的会被清理
    upload(api, h, raw)
    assert not (tmp / "runs" / d["package_id"]).exists()
    assert "过期" in submit(api, h, d["package_id"], command="x").json()["details"]["reason"]


def test_dockerfile_package_is_built_then_run(rig, builder):  # noqa: F811
    api, cl, h, _, _, tmp, mod = rig
    cfg, calls, deleted = builder
    d = upload(api, h, zipped({"Dockerfile": "FROM a\nCOPY . /app\n", "train.py": TRAIN, "new.py": "不是 py3.11 !",
                               "ptp.yaml": "resources: {cpu: 500m, memory: 3Gi, gpu: 1, gpumem: 4Gi}"})).json()
    assert d["deploy"]["mode"] == "dockerfile" and d["config"] == {"cpu": 1, "memory_gb": 3, "gpumem_gb": 4}
    rid = submit(api, h, d["package_id"], gpumem_mb=4096).json()["run_id"]
    got = wait(api, h, rid, lambda r: r["build"] == "done")
    assert got["image"].endswith(f"/user-code/{rid}@sha256:d1") and got["command"] == "python train.py '--a b'"
    assert len(cl.leases) == 1
    spec = cl.leases[0]["pod_template"]["spec"]
    main, seed = spec["containers"][0], spec["initContainers"][0]
    at = {m["mountPath"]: m.get("subPath") for m in main["volumeMounts"]}
    assert at["/app"] == f"{rid}/job/work" and main["workingDir"] == "/app"
    assert "/app" not in {m["mountPath"] for m in seed["volumeMounts"]} and seed["command"][-2:] == ["seed", "/app"]
    assert "PATH" not in {e["name"] for e in main["env"]} and seed["securityContext"] == main["securityContext"]
    assert len(spec["volumes"]) == len({v["name"] for v in spec["volumes"]})

    image = tmp / "image"                                                                   # 当作镜像里的 /app
    (image / "sub").mkdir(parents=True)
    (image / "train.py").write_text(TRAIN)
    (image / "sub" / "a.txt").write_text("a")
    job = tmp / "runs" / rid / "job"
    e = {"PATH": os.environ["PATH"], "JOB_DIR": str(job), "RUN_SEEDED": "1", "RUN_COMMAND": "python3 train.py"}
    for args in (["seed", str(image)], []):
        subprocess.run([sys.executable, str(SVC / "runjob.py"), *args], check=True, env=e, capture_output=True)
    cl.leases[0]["state"] = "HELD"
    got = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()
    assert got["status"] == "succeeded", got
    assert [f["path"] for f in got["files"]] == ["out/m.bin"] and (job / "work" / "sub" / "a.txt").exists()
    log = api.client.get(f"/v1/code-runs/{rid}/log", headers=h).json()["text"]
    assert "Collecting torch" in log and "sha256:abc" not in log and "镜像构建完成" in log

    again = api.client.post("/v1/code-runs", headers=h,
                            json={"name": "r", "from_run": rid, "gpumem_mb": 0}).json()["run_id"]
    wait(api, h, again, lambda r: r["build"] == "done")
    assert calls.read_text().count("---") == 1 and again in cl.jobs                          # 复用镜像，不重新构建
    api.client.delete(f"/v1/code-runs/{rid}", headers=h)
    assert deleted == []                                                                    # 还有运行在用这个镜像
    api.client.post(f"/v1/code-runs/{again}/cancel", headers=h)
    api.client.delete(f"/v1/code-runs/{again}", headers=h)
    assert deleted == [f"/v2/user-code/{rid}/manifests/sha256:d1"]


def test_build_config_failures_and_cancel(rig, builder):  # noqa: F811
    api, cl, h, _, _, tmp, mod = rig
    cfg, calls, _ = builder
    cfg["WorkingDir"] = ""
    yml = "entrypoint: [python, main.py]\nbuild: {pip: [pyyaml, 'a>=1'], apt: [libgl1], env: {A: 'x$y'}}\n"
    d = upload(api, h, zipped({"main.py": "", "ptp.yaml": yml})).json()
    assert d["deploy"]["mode"] == "compose" and d["config"]["command"] == "python main.py"
    rid = submit(api, h, d["package_id"], command="python main.py").json()["run_id"]
    got = wait(api, h, rid, lambda r: r["status"] == "failed")
    assert "WORKDIR" in got["reason"]
    text = calls.read_text()
    assert "pip install" in text and "pyyaml 'a>=1'" in text and "libgl1" in text and 'ENV A="x\\$y"' in text

    bad = upload(api, h, zipped({"Dockerfile": "FROM a\nRUN boom\n"})).json()["package_id"]
    rid = submit(api, h, bad).json()["run_id"]
    got = wait(api, h, rid, lambda r: r["status"] == "failed")
    assert got["reason"] == "构建镜像失败：boom 退出码 127，详见日志"

    slow = upload(api, h, zipped({"Dockerfile": "FROM slow\n"})).json()["package_id"]
    rid = submit(api, h, slow).json()["run_id"]
    assert api.client.get(f"/v1/code-runs/{rid}", headers=h).json()["phase"] == "building"
    time.sleep(0.3)
    assert api.client.post(f"/v1/code-runs/{rid}/cancel", headers=h).status_code == 202
    for _ in range(100):
        if not mod.builds:
            break
        time.sleep(0.05)
    assert not mod.builds and api.client.get(f"/v1/code-runs/{rid}", headers=h).json()["status"] == "canceled"
    assert rid not in cl.jobs

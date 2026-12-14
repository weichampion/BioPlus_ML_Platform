"""开发环境（C-32）：权限、镜像白名单、Pod 安全约束、仲裁器 / K8s 交互。"""
from __future__ import annotations

import json

import httpx
import pytest
from ocsr_api.workspace_runtime import LABEL, WorkspaceRuntime, gpu_shortage

REG = "reg.local/notebook/"


class Cluster:
    """最小的 K8s + 仲裁器替身"""

    def __init__(self):
        self.jobs, self.svcs, self.leases, self.pods, self.reject = {}, {}, [], [], None
        self.used = {"limits.cpu": "0", "limits.memory": "0"}
        self.blocked = "回收 model:tts"                    # 默认：正在腾出显存

    def k8s(self, req):
        kind, _, name = req.url.path.partition("/bp-dev/")[2].partition("/")
        store = {"jobs": self.jobs, "services": self.svcs}.get(kind)
        if kind == "resourcequotas":
            hard = {"limits.cpu": "12", "limits.memory": "40Gi"}
            return httpx.Response(200, json={"items": [{"status": {"hard": hard, "used": self.used}}]})
        if kind == "pods":
            return httpx.Response(200, json={"items": self.pods})
        if req.method == "POST":
            o = json.loads(req.content)
            if kind == "services":
                o["spec"]["ports"][0]["nodePort"] = 31000 + len(store)
            store[o["metadata"]["name"]] = o
            return httpx.Response(201, json=o)
        o = store.pop(name, None) if req.method == "DELETE" else store.get(name)
        return httpx.Response(200, json=o) if o else httpx.Response(404, json={"message": "not found"})

    def arb(self, req):
        if self.reject:
            return httpx.Response(400, text=self.reject)
        if req.method == "POST":
            self.leases.append({**json.loads(req.content), "lease_id": f"ls-{len(self.leases)}", "state": "QUEUED",
                                "created_at": len(self.leases), "blocked": self.blocked})
            return httpx.Response(200, json=self.leases[-1])
        if req.method == "DELETE":
            lease = next(x for x in self.leases if req.url.path.endswith(x["lease_id"]))
            lease.update(state="ENDED", end_reason="released")
            return httpx.Response(200, json=lease)
        one = [x for x in self.leases if req.url.path.endswith(x["lease_id"])]
        return httpx.Response(200, json=one[0] if one else {"items": self.leases})


@pytest.fixture
def env(api, monkeypatch):
    monkeypatch.setenv("WORKSPACE_IMAGE_PREFIXES", REG)
    cl = Cluster()
    api.state.workspace_runtime = WorkspaceRuntime(
        "bp-dev", "http://arb", "node-b", "10.0.0.9",
        k8s=httpx.Client(base_url="http://k8s", transport=httpx.MockTransport(cl.k8s)),
        arbiter=httpx.Client(base_url="http://arb", transport=httpx.MockTransport(cl.arb)))
    api.state.workspace_runtime.poll_s = 0
    admin = api.token(roles=["admin"], sub="boss")
    img = {k: api.client.post("/v1/workspace-images", headers=admin,
                              json={"name": k, "kind": k, "image": f"{REG}{k}:1.0"}).json()["image_id"]
           for k in ("python", "java")}
    return api, cl, admin, img


def test_gpu_workspace_goes_through_arbiter_with_locked_down_pod(env):
    api, cl, admin, img = env
    r = api.client.post("/v1/workspaces", headers=admin,
                        json={"name": "bart", "image_id": img["python"]})
    assert r.status_code == 201, r.text
    wid = r.json()["workspace_id"]
    lease = cl.leases[0]
    assert (lease["holder"], lease["gpumem_mb"], lease["namespace"]) == (wid, 6144, "bp-dev")
    assert lease["preemptible"] is False
    assert not cl.jobs                                                  # 有 GPU 时不绕过仲裁器
    spec = lease["pod_template"]["spec"]
    ct = spec["containers"][0]
    assert spec["securityContext"]["runAsNonRoot"] and spec["automountServiceAccountToken"] is False
    assert ct["securityContext"] == {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
    assert not any("hostPath" in v for v in spec["volumes"]) and "hostNetwork" not in spec
    assert ct["resources"]["limits"] == {"cpu": "4", "memory": "16Gi"}
    assert {m["mountPath"]: m["readOnly"] for m in ct["volumeMounts"] if "readOnly" in m} == {
        "/home/dev": False, "/data/models": True, "/opt/notebook": True, "/data/trained": True}
    assert next(m for m in ct["volumeMounts"] if m["name"] == "homes")["subPath"] == wid     # 各用各的目录

    row = api.client.get("/v1/workspaces", headers=admin).json()["items"][0]
    assert row["state"] == "queued"
    assert not {"access_key", "password_hash"} & set(row)


def test_cpu_workspace_creates_job_and_can_restart_after_idle_exit(env):
    api, cl, admin, img = env
    wid = api.client.post("/v1/workspaces", headers=admin, json={
        "name": "j", "image_id": img["java"], "cpu": 2, "memory_gb": 4,
        "gpumem_mb": 0}).json()["workspace_id"]
    assert not cl.leases and list(cl.jobs) == [wid]
    first = cl.jobs[wid]
    cl.pods = [{"metadata": {"labels": {LABEL: wid}, "creationTimestamp": "1"}, "status": {"phase": "Pending"}}]
    bob = api.token(sub="bob", roles=["ml-engineer"])
    assert api.client.post(f"/v1/workspaces/{wid}/start", headers=bob).status_code == 202
    assert cl.jobs[wid] is first                                        # 运行中：幂等
    first["status"], cl.pods = {"succeeded": 1}, []                     # 空闲自动退出
    assert api.client.get("/v1/workspaces", headers=bob).json()["items"][0]["state"] == "stopped"
    assert api.client.post(f"/v1/workspaces/{wid}/start", headers=bob).status_code == 202
    assert cl.jobs[wid] is not first
    cl.pods = [{"metadata": {"labels": {LABEL: wid}, "creationTimestamp": "1"},
                "status": {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}]}}]
    assert api.client.get("/v1/workspaces", headers=bob).json()["items"][0]["state"] == "running"


def test_any_trainer_can_use_but_only_admin_manages(env):
    api, cl, admin, img = env
    wid = api.client.post("/v1/workspaces", headers=admin,
                          json={"name": "a", "image_id": img["python"]}).json()["workspace_id"]
    trainer = api.token(sub="bob", tenant="globex", roles=["ml-engineer"])          # 不限登录名和租户
    viewer = api.token(sub="eve", roles=["viewer"])
    assert len(api.client.get("/v1/workspaces", headers=trainer).json()["items"]) == 1
    assert api.client.post(f"/v1/workspaces/{wid}/open", headers=trainer).status_code == 409   # 还没运行

    def running():
        cl.pods = [{"metadata": {"labels": {LABEL: wid}, "creationTimestamp": "1"},
                    "status": {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}]}}]

    def token():
        env_ = cl.leases[-1]["pod_template"]["spec"]["containers"][0]["env"]
        return next(e["value"] for e in env_ if e["name"] == "NB_TOKEN")

    running()
    first = token()
    assert api.client.post(f"/v1/workspaces/{wid}/start", headers=trainer).status_code == 202   # 已在运行：令牌不变
    r = api.client.post(f"/v1/workspaces/{wid}/open", headers=trainer)
    assert r.json()["url"] == f"http://10.0.0.9:31000/lab?token={first}"
    assert first not in api.client.get("/v1/workspaces", headers=trainer).text
    assert api.client.post(f"/v1/workspaces/{wid}/stop", headers=trainer).status_code == 202
    cl.pods = []
    api.client.post(f"/v1/workspaces/{wid}/start", headers=trainer)
    running()
    assert token() != first and token() in api.client.post(f"/v1/workspaces/{wid}/open", headers=trainer).json()["url"]

    for method, path in (("GET", ""), ("POST", f"/{wid}/open"), ("POST", f"/{wid}/start"), ("POST", f"/{wid}/stop")):
        assert api.client.request(method, f"/v1/workspaces{path}", headers=viewer).status_code == 403
    assert api.client.delete(f"/v1/workspaces/{wid}", headers=trainer).status_code == 403
    assert api.client.post("/v1/workspaces", headers=trainer,
                           json={"name": "x", "image_id": img["python"]}).status_code == 403
    assert api.client.post("/v1/workspace-images", headers=trainer,
                           json={"name": "e", "kind": "python", "image": f"{REG}e:1"}).status_code == 403


def test_image_allowlist_and_disabled_image(env, monkeypatch):
    api, _, admin, img = env

    def add(image):
        return api.client.post("/v1/workspace-images", headers=admin,
                               json={"name": image, "kind": "python", "image": image})

    assert add("docker.io/evil/miner:1").status_code == 422
    monkeypatch.setenv("WORKSPACE_IMAGE_PREFIXES", "")                  # 未配置白名单：一律拒绝
    assert add(f"{REG}ok:1").status_code == 422
    api.client.patch(f"/v1/workspace-images/{img['java']}", headers=admin, json={"enabled": False})
    r = api.client.post("/v1/workspaces", headers=admin, json={"name": "j", "image_id": img["java"]})
    assert r.status_code == 422


def test_cluster_rejection_is_reported_and_leaves_no_record(env):
    api, cl, admin, img = env
    cl.reject = "弹性预算 5000MB < 6144MB"
    body = {"name": "a", "image_id": img["python"]}
    r = api.client.post("/v1/workspaces", headers=admin, json=body)
    assert r.status_code == 503 and "弹性预算" in r.json()["details"]["reason"]
    cl.reject = None
    assert api.client.get("/v1/workspaces", headers=admin).json()["items"] == []
    assert cl.svcs == {}


def test_gpu_memory_is_selectable_and_shortage_is_an_error_not_a_queue(env):
    api, cl, admin, img = env
    body = {"name": "a", "image_id": img["python"]}

    def create(mb):
        return api.client.post("/v1/workspaces", headers=admin, json={**body, "gpumem_mb": mb})

    assert [create(mb).status_code for mb in (512, 6145)] == [422, 422]
    wid = create(2560).json()["workspace_id"]
    assert cl.leases[-1]["gpumem_mb"] == 2560
    cl.blocked = "17: 缺 2048MB；不可回收: lease:ws-1234(优先级≥请求)"
    r = create(6144)
    assert r.status_code == 409
    assert r.json()["details"]["reason"] == "显存不足：申请 6.0 GB，目前最多还能申请 4.0 GB，占用者：其他开发环境"
    assert cl.leases[-1]["state"] == "ENDED" and list(cl.svcs) == [wid]           # 撤回申请，不留入口
    assert len(api.client.get("/v1/workspaces", headers=admin).json()["items"]) == 1

    alice = api.token(sub="alice", roles=["ml-engineer"])
    start = f"/v1/workspaces/{wid}/start"
    assert api.client.post(start, headers=alice, json={"gpumem_mb": 1024}).status_code == 409    # 还没停止
    api.client.post(f"/v1/workspaces/{wid}/stop", headers=alice)
    r = api.client.post(start, headers=alice, json={"gpumem_mb": 4096})
    assert r.status_code == 409 and "申请 4.0 GB" in r.json()["details"]["reason"]
    cl.blocked = "回收 model:tts"
    assert api.client.post(start, headers=alice, json={"gpumem_mb": 1536}).status_code == 202    # 改小后成功，环境还在
    assert cl.leases[-1]["gpumem_mb"] == 1536


@pytest.mark.parametrize(("blocked", "short"), [
    ("17: 缺 5612MB；不可回收: notebook(优先级更高且空闲<120s)", True),
    ("17: 缺 100MB；不可回收: qwen3-tts(inflight=1)", True),
    ("17: 缺 100MB；不可回收: qwen3-tts(驻留<20s)", False),
    ("17: 缺 100MB；不可回收: 无", False),
    ("17: 等待正在释放的显存", False), ("", False)])
def test_gpu_shortage_ignores_transient_states(blocked, short):
    assert bool(gpu_shortage(blocked, 6144)) is short


def test_cpu_and_memory_shortage_is_an_error(env):
    api, cl, admin, img = env
    cl.used = {"limits.cpu": "9500m", "limits.memory": "30Gi"}

    def create(cpu, mem):
        return api.client.post("/v1/workspaces", headers=admin, json={
            "name": "a", "image_id": img["java"], "cpu": cpu, "memory_gb": mem, "gpumem_mb": 0})

    assert create(4, 4).json()["details"]["reason"] == "CPU 不足：申请 4 核，目前最多还能申请 2 核"
    assert create(2, 16).json()["details"]["reason"] == "内存不足：申请 16 GB，目前最多还能申请 10 GB"
    assert not cl.jobs and not cl.svcs and create(2, 8).status_code == 201

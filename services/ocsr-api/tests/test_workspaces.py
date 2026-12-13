"""开发环境（C-32）：权限、镜像白名单、Pod 安全约束、仲裁器 / K8s 交互。"""
from __future__ import annotations

import json

import httpx
import pytest
from ocsr_api.workspace_runtime import LABEL, WorkspaceRuntime

REG = "reg.local/notebook/"


class Cluster:
    """最小的 K8s + 仲裁器替身"""

    def __init__(self):
        self.jobs, self.svcs, self.leases, self.pods, self.reject = {}, {}, [], [], None

    def k8s(self, req):
        kind, _, name = req.url.path.partition("/bp-dev/")[2].partition("/")
        store = {"jobs": self.jobs, "services": self.svcs}.get(kind)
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
                                "created_at": len(self.leases), "blocked": "缺 100MB"})
            return httpx.Response(200, json=self.leases[-1])
        if req.method == "DELETE":
            lease = next(x for x in self.leases if req.url.path.endswith(x["lease_id"]))
            lease.update(state="ENDED", end_reason="released")
            return httpx.Response(200, json=lease)
        return httpx.Response(200, json={"items": self.leases})


@pytest.fixture
def env(api, monkeypatch):
    monkeypatch.setenv("WORKSPACE_IMAGE_PREFIXES", REG)
    cl = Cluster()
    api.state.workspace_runtime = WorkspaceRuntime(
        "bp-dev", "http://arb", "node-b", "10.0.0.9",
        k8s=httpx.Client(base_url="http://k8s", transport=httpx.MockTransport(cl.k8s)),
        arbiter=httpx.Client(base_url="http://arb", transport=httpx.MockTransport(cl.arb)))
    admin = api.token(roles=["admin"], sub="boss")
    img = {k: api.client.post("/v1/workspace-images", headers=admin,
                              json={"name": k, "kind": k, "image": f"{REG}{k}:1.0"}).json()["image_id"]
           for k in ("python", "java")}
    return api, cl, admin, img


def test_gpu_workspace_goes_through_arbiter_with_locked_down_pod(env):
    api, cl, admin, img = env
    r = api.client.post("/v1/workspaces", headers=admin,
                        json={"name": "bart", "owner": "alice", "image_id": img["python"]})
    assert r.status_code == 201, r.text
    wid, pw = r.json()["workspace_id"], r.json()["password"]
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
        "/home/dev": False, "/data/models": True, "/opt/notebook": True}
    assert next(m for m in ct["volumeMounts"] if m["name"] == "homes")["subPath"] == wid     # 各用各的目录

    row = api.client.get("/v1/workspaces?all=true", headers=admin).json()["items"][0]
    assert row["state"] == "queued" and "100MB" in row["detail"] and row["url"] == "http://10.0.0.9:31000/lab"
    assert pw not in json.dumps(row) and "password_hash" not in row and pw not in json.dumps(lease)


def test_cpu_workspace_creates_job_and_can_restart_after_idle_exit(env):
    api, cl, admin, img = env
    wid = api.client.post("/v1/workspaces", headers=admin, json={
        "name": "j", "owner": "bob", "image_id": img["java"], "cpu": 2, "memory_gb": 4,
        "gpumem_mb": 0}).json()["workspace_id"]
    assert not cl.leases and list(cl.jobs) == [wid]
    first = cl.jobs[wid]
    bob = api.token(sub="bob", roles=["ml-engineer"])
    assert api.client.post(f"/v1/workspaces/{wid}/start", headers=bob).status_code == 202
    assert cl.jobs[wid] is first                                        # 运行中：幂等
    first["status"] = {"succeeded": 1}                                  # 空闲自动退出
    assert api.client.get("/v1/workspaces", headers=bob).json()["items"][0]["state"] == "stopped"
    assert api.client.post(f"/v1/workspaces/{wid}/start", headers=bob).status_code == 202
    assert cl.jobs[wid] is not first
    cl.pods = [{"metadata": {"labels": {LABEL: wid}, "creationTimestamp": "1"},
                "status": {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}]}}]
    assert api.client.get("/v1/workspaces", headers=bob).json()["items"][0]["state"] == "running"


def test_owner_can_only_use_own_workspace_and_not_manage(env):
    api, cl, admin, img = env
    wid = api.client.post("/v1/workspaces", headers=admin,
                          json={"name": "a", "owner": "alice", "image_id": img["python"]}).json()["workspace_id"]
    alice, bob = (api.token(sub=s, roles=["ml-engineer"]) for s in ("alice", "bob"))
    assert len(api.client.get("/v1/workspaces", headers=alice).json()["items"]) == 1
    assert api.client.get("/v1/workspaces", headers=bob).json()["items"] == []
    assert api.client.get("/v1/workspaces?all=true", headers=alice).status_code == 403
    assert api.client.post(f"/v1/workspaces/{wid}/stop", headers=bob).status_code == 404
    other_tenant = api.token(sub="alice", tenant="globex", roles=["ml-engineer"])
    assert api.client.post(f"/v1/workspaces/{wid}/stop", headers=other_tenant).status_code == 404
    assert api.client.post(f"/v1/workspaces/{wid}/stop", headers=alice).status_code == 202
    assert cl.leases[0]["state"] == "ENDED"
    for method, path in (("POST", f"/v1/workspaces/{wid}/reset-password"), ("DELETE", f"/v1/workspaces/{wid}")):
        assert api.client.request(method, path, headers=alice).status_code == 403
    body = {"name": "x", "owner": "alice", "image_id": img["python"]}
    assert api.client.post("/v1/workspaces", headers=alice, json=body).status_code == 403
    assert api.client.post("/v1/workspace-images", headers=alice,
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
    r = api.client.post("/v1/workspaces", headers=admin, json={"name": "j", "owner": "bob", "image_id": img["java"]})
    assert r.status_code == 422


def test_cluster_rejection_is_reported_and_leaves_no_record(env):
    api, cl, admin, img = env
    cl.reject = "弹性预算 5000MB < 6144MB"
    body = {"name": "a", "owner": "alice", "image_id": img["python"]}
    assert api.client.post("/v1/workspaces", headers=admin, json={**body, "tenant": "nope"}).status_code == 422
    r = api.client.post("/v1/workspaces", headers=admin, json=body)
    assert r.status_code == 503 and "弹性预算" in r.json()["details"]["reason"]
    cl.reject = None
    assert api.client.get("/v1/workspaces?all=true", headers=admin).json()["items"] == []

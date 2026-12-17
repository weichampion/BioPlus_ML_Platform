"""排队 / 加急审批 / 资源视图 API（C-20 / C-21 / C-22）。"""

from __future__ import annotations

from api_testkit import png
from biopulse_core.resources import StaticGpuSource
from biopulse_core.schema import quotas, tenants


class FakeClusterSource:
    name = "fake"

    def collect(self):
        return {"sources": ["fake"], "errors": [], "nodes": [{"name": "node-a", "ready": True}],
                "namespaces": [], "quotas": [],
                "pods": {"total": 1, "running": 1, "pending": 0, "failed": 0, "succeeded": 0,
                         "restarts": 0, "problems": []},
                "totals": {"nodes": 1, "ready": 1, "cpu_cores": 8, "cpu_requested": 1, "cpu_used": 1,
                           "memory_mb": 8192, "memory_requested": 1024, "memory_used": 2048,
                           "pods": 1, "pods_running": 1, "pods_pending": 0, "pods_failed": 0,
                           "pods_problem": 0, "restarts": 0, "gpu_physical": 0, "gpu_slots": 0,
                           "gpu_requested": 0}}

    def pod_usage(self, label):
        assert label == "biopulse.ai/code-run"
        return {"arb-run-live-1-abc": {"value": "run-live", "cpu": 1.1, "memory_mb": 1600.0}}


def submit(api, headers, priority="normal", seed=1):
    return api.client.post("/v1/jobs", files={"file": (f"p{seed}.png", png(seed), "image/png")},
                           data={"task": "ocsr", "priority": priority}, headers=headers)


def test_priority_rules_and_backpressure(api):
    with api.state.engine.begin() as conn:
        conn.execute(tenants.insert().values(tenant_id="small", name="Small"))
        conn.execute(quotas.insert().values(tenant_id="small", max_concurrent_jobs=1, max_queued_jobs=2))
    h = api.token(tenant="small", roles=["viewer"])
    r = submit(api, h, "urgent")
    assert r.status_code == 403 and "preemptions" in r.json()["message"]
    assert submit(api, h, "vip").status_code == 400
    first = submit(api, h, "high", 1).json()
    assert first["priority"] == "high" and first["queue"]["position"] == 1
    assert submit(api, h, "low", 2).status_code == 202
    full = submit(api, h, "normal", 3)
    assert full.status_code == 429 and full.json()["details"]["reason"] == "queue_full"
    assert int(full.headers["Retry-After"]) == 30
    view = api.client.get(f"/v1/jobs/{first['job_id']}", headers=h).json()
    assert view["queue"]["tenant_limit"] == 1 and view["priority"] == "high"
    q = api.client.get("/v1/queue", headers=h).json()
    assert q["limits"] == {"max_concurrent_jobs": 1, "max_queued_jobs": 2}
    assert [j["queue"]["position"] for j in q["jobs"]] == [1, 2]                 # high 排在 low 前


def test_preemption_api_visibility_and_roles(api):
    user_a = api.token(sub="ua", tenant="acme", roles=["viewer"])
    user_b = api.token(sub="ub", tenant="other", roles=["viewer"])
    sre = api.token(sub="sre", tenant="platform", roles=["sre"])
    jid = submit(api, user_a).json()["job_id"]
    assert api.client.post("/v1/preemptions", json={"target_kind": "job", "target_id": jid, "reason": "urgent!!"},
                           headers=user_b).status_code == 404                     # 别的租户的任务
    assert api.client.post("/v1/preemptions", json={"target_kind": "training_job", "target_id": "tj-x",
                                                    "reason": "need gpu"}, headers=user_a).status_code == 403
    req = api.client.post("/v1/preemptions", json={"target_kind": "job", "target_id": jid, "reason": "客户在等"},
                          headers=user_a).json()
    assert req["status"] == "pending"
    assert api.client.get("/v1/preemptions", headers=user_b).json()["items"] == []
    assert len(api.client.get("/v1/preemptions", headers=sre).json()["items"]) == 1
    assert api.client.get(f"/v1/preemptions/{req['request_id']}/assessment", headers=user_a).status_code == 403
    a = api.client.get(f"/v1/preemptions/{req['request_id']}/assessment", headers=sre).json()
    assert a["assessment"]["resource_shortage"] is False and "资源充足" in a["assessment"]["effect"]
    rej = api.client.post(f"/v1/preemptions/{req['request_id']}/reject", json={"note": "不紧急"}, headers=sre).json()
    assert rej["status"] == "rejected" and rej["decided_by"] == "sre"
    assert api.client.post(f"/v1/preemptions/{req['request_id']}/approve", json={},
                           headers=sre).status_code == 409


def test_admin_resources(api):
    api.state.gpu_sources = [StaticGpuSource([{"node": "gpu-a", "index": "0", "model": "RTX 2080 Ti",
                                               "util_pct": 63.0, "mem_used_mb": 9000, "mem_total_mb": 22528}])]
    api.state.cluster_sources = [FakeClusterSource()]
    api.state.leases.acquire("3090", tenant="team-ocsr", job_id="tj-1", priority=5000)
    api.state.leases.acquire("3090", tenant="team-path", job_id="tj-2", priority=4000)
    submit(api, api.token())
    assert api.client.get("/v1/admin/resources", headers=api.token(roles=["viewer"])).status_code == 403
    r = api.client.get("/v1/admin/resources", headers=api.token(roles=["admin"])).json()
    assert r["gpu"]["devices"][0]["util_pct"] == 63.0 and r["gpu"]["errors"] == []
    assert r["leases"][0]["job_id"] == "tj-1" and r["leases"][0]["waiters"][0]["job_id"] == "tj-2"
    assert r["scheduler"]["queued"] == 1 and r["scheduler"]["capacity"] >= 1
    assert set(r["inference"]["limits"]) == {"interactive", "batch"} and r["preemptions"]["pending"] == 0
    assert r["cluster"]["nodes"][0]["name"] == "node-a" and r["cluster"]["pods"]["running"] == 1


def test_admin_resources_lists_running_code_runs(api):
    """管理员资源页能看到正在跑的代码运行：申请了多少、实际用了多少（存储服务不通时只是没有指标）"""
    from biopulse_core.schema import code_runs

    api.state.cluster_sources = [FakeClusterSource()]
    with api.state.engine.begin() as conn:
        for rid, status in (("run-live", "running"), ("run-done", "succeeded")):
            conn.execute(code_runs.insert().values(
                run_id=rid, name=f"训练 {rid}", tenant="acme", source_dir="/x", image="img", command="python t.py",
                cpu=4, memory_gb=16, gpumem_mb=12288, max_hours=16, code={}, status=status, created_by="u1"))
    r = api.client.get("/v1/admin/resources", headers=api.token(roles=["admin"])).json()
    [w] = r["workloads"]
    assert (w["kind"], w["id"], w["name"], w["created_by"]) == ("run", "run-live", "训练 run-live", "u1")
    assert (w["gpumem_mb"], w["cpu"], w["memory_gb"]) == (12288, 4, 16)
    assert (w["cpu_used"], w["memory_used_mb"]) == (1.1, 1600) and w["pods"][0]["pod"] == "arb-run-live-1-abc"

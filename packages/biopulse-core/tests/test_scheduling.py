"""调度（C-20）、加急审批（C-21）、资源数据源（C-22）。"""

from __future__ import annotations

import datetime as dt
import types

import httpx
import pytest
from biopulse_core.db import make_engine, utcnow
from biopulse_core.lease import GpuLeaseManager
from biopulse_core.preemption import PreemptionError, PreemptionService
from biopulse_core.resources import (
    KubernetesGpuSource,
    PrometheusGpuSource,
    StaticGpuSource,
    collect,
    parse_hami_devices,
)
from biopulse_core.scheduling import JobScheduler, SchedulerConfig
from biopulse_core.schema import jobs, quotas, tenants, training_jobs
from sqlalchemy import insert, select, update


@pytest.fixture()
def db(tmp_path):
    return make_engine(f"sqlite:///{tmp_path}/s.db", create_schema=True)


def add_job(db, jid, tenant="a", priority="normal", status="queued", minutes_ago=0, locked=False):
    now = utcnow()
    with db.begin() as conn:
        conn.execute(insert(jobs).values(
            job_id=jid, tenant=tenant, task_type="ocsr", task_name="ocsr", status=status, priority=priority,
            input_uri="local://bronze/x", input_sha256="s", input_kind="pdf", options={},
            created_at=now - dt.timedelta(minutes=minutes_ago),
            locked_by="w" if locked else None, locked_until=now + dt.timedelta(minutes=5) if locked else None,
            started_at=now - dt.timedelta(minutes=minutes_ago) if status == "running" else None))


def test_priority_fairness_and_tenant_limit(db):
    s = JobScheduler(db, SchedulerConfig(capacity=10, default_tenant_limit=2))
    add_job(db, "a-old", "a", "normal", minutes_ago=30)
    add_job(db, "a-high", "a", "high", minutes_ago=1)
    add_job(db, "b-old", "b", "normal", minutes_ago=20)
    add_job(db, "a-low", "a", "low", minutes_ago=60)
    order = [s.claim("w1")["job_id"] for _ in range(3)]
    # 高优先；同优先级里，没有运行任务的租户 b 先于已有运行的 a（公平）
    assert order[0] == "a-high" and order[1] == "b-old"
    # a 已有 1 个运行，限额 2 → 还能再领 1 个（a-old，normal 先于 low）
    assert order[2] == "a-old"
    assert s.claim("w1") is None                                    # a-low 被租户并发上限挡住
    pos = s.queue_position("a-low")
    assert pos["blocked_by"] == "tenant_limit" and pos["tenant_running"] == 2


def test_capacity_urgent_and_stale_reclaim(db):
    s = JobScheduler(db, SchedulerConfig(capacity=1))
    add_job(db, "run", "a", "normal", status="running", locked=True)
    add_job(db, "urg", "a", "urgent")
    assert s.claim("w") is None                                    # 全局容量已满
    assert s.queue_position("urg")["blocked_by"] == "capacity"
    with db.begin() as conn:                                        # 运行中的 worker 崩溃：租约过期
        conn.execute(update(jobs).where(jobs.c.job_id == "run").values(locked_until=utcnow() - dt.timedelta(1)))
    assert s.claim("w2")["job_id"] == "run"                         # 先回收崩溃任务


def test_tenant_limit_from_quota_and_urgent_bypass(db):
    with db.begin() as conn:
        conn.execute(insert(tenants).values(tenant_id="a", name="A"))
        conn.execute(insert(quotas).values(tenant_id="a", max_concurrent_jobs=1))
    s = JobScheduler(db, SchedulerConfig(capacity=5))
    add_job(db, "r", "a", status="running", locked=True)
    add_job(db, "n", "a", "high")
    add_job(db, "u", "a", "urgent")
    assert s.claim("w")["job_id"] == "u"                             # urgent 不受租户并发上限
    assert s.claim("w") is None                                      # high 仍被租户上限挡住


def test_snapshot_and_victims(db):
    s = JobScheduler(db, SchedulerConfig(capacity=3))
    add_job(db, "low-old", "a", "low", status="running", locked=True, minutes_ago=30)
    add_job(db, "low-new", "b", "low", status="running", locked=True, minutes_ago=1)
    add_job(db, "high", "c", "high", status="running", locked=True)
    add_job(db, "q1", "a", "normal", minutes_ago=5)
    snap = s.snapshot()
    assert snap["running"] == 3 and snap["queued"] == 1 and snap["utilization"] == 1.0
    assert {t["tenant"] for t in snap["tenants"]} == {"a", "b", "c"}
    victims = s.select_victims("urgent", 2)
    assert [v["job_id"] for v in victims] == ["low-new", "low-old"]   # 最低优先级、最近启动的先让
    assert [v["job_id"] for v in s.select_victims("low")] == []       # 不会为同级 / 低级任务暂停别人
    assert s.request_pause(["low-new"], "test") == 1
    assert s.select_victims("urgent", 5)[0]["job_id"] == "low-old"    # 已在暂停中的不再重复选


# ----------------------------------------------------------------------------- 审批
@pytest.fixture()
def svc(db):
    s = JobScheduler(db, SchedulerConfig(capacity=1))
    events = []
    return PreemptionService(db, s, GpuLeaseManager(db), publish=lambda k, p: events.append(p)), s, events


def test_job_expedite_with_shortage_pauses_lower_priority(db, svc):
    service, sched, events = svc
    add_job(db, "running-low", "b", "low", status="running", locked=True)
    add_job(db, "mine", "a", "normal")
    with pytest.raises(PreemptionError):
        service.request(tenant="a", requester="u1", target_kind="job", target_id="mine", reason="x")
    req = service.request(tenant="a", requester="u1", target_kind="job", target_id="mine", reason="客户明早交付")
    with pytest.raises(PreemptionError, match="open request"):
        service.request(tenant="a", requester="u1", target_kind="job", target_id="mine", reason="again please")
    with pytest.raises(PreemptionError):                              # 不能对别的租户的任务申请
        service.request(tenant="b", requester="u2", target_kind="job", target_id="mine", reason="steal slot")
    a = service.assess(req["request_id"])
    assert a["resource_shortage"] and a["would_pause"][0]["job_id"] == "running-low"
    out = service.approve(req["request_id"], "admin1", "ok")
    assert out["status"] == "executed" and out["victims"][0]["id"] == "running-low"
    with db.connect() as conn:
        rows = {r.job_id: r for r in conn.execute(select(jobs))}
    assert rows["mine"].priority == "urgent" and rows["running-low"].preempt_requested
    assert service.is_approved("job", "mine") and events[-1]["event"] == "preemption.approved"
    with pytest.raises(PreemptionError):
        service.approve(req["request_id"], "admin1")                  # 只能审批一次


def test_job_expedite_without_shortage_does_not_pause_anyone(db, svc):
    service, _, _ = svc
    add_job(db, "mine", "a", "normal")
    req = service.request(tenant="a", requester="u1", target_kind="job", target_id="mine", reason="urgent case")
    out = service.approve(req["request_id"], "admin1")
    assert out["status"] == "executed" and out["victims"] == [] and not out["assessment"]["resource_shortage"]


def test_reject_and_cancel(db, svc):
    service, _, _ = svc
    add_job(db, "j1", "a")
    add_job(db, "j2", "a")
    r1 = service.request(tenant="a", requester="u", target_kind="job", target_id="j1", reason="please hurry")
    assert service.reject(r1["request_id"], "admin", "not urgent")["status"] == "rejected"
    r2 = service.request(tenant="a", requester="u", target_kind="job", target_id="j2", reason="please hurry")
    assert service.cancel(r2["request_id"], "a", "u")["status"] == "cancelled"
    with db.connect() as conn:
        assert conn.execute(select(jobs.c.priority).where(jobs.c.job_id == "j1")).scalar() == "normal"


def test_training_expedite_preempts_lease_holder(db, svc):
    service, _, _ = svc
    leases = service.leases
    with db.begin() as conn:
        for tj in ("tj-urgent", "tj-idle"):
            conn.execute(insert(training_jobs).values(
                training_job_id=tj, tenant="a", task_type="ocsr", task_name="ocsr", dataset_version="v",
                config_uri="c", priority="training-full", status="running", requested_by="u"))
    leases.acquire("3090", tenant="b", job_id="tj-holder", priority=4000)
    assert leases.acquire("3090", tenant="a", job_id="tj-urgent", priority=5000).state == "busy"   # 未审批只排队
    req = service.request(tenant="a", requester="u", target_kind="training_job", target_id="tj-urgent",
                          reason="deadline for release")
    assert service.assess(req["request_id"])["holder"]["job_id"] == "tj-holder"
    out = service.approve(req["request_id"], "sre1")
    assert out["status"] == "executed" and out["victims"][0]["id"] == "tj-holder"
    assert leases.heartbeat("3090", "tj-holder") == "preempting"
    # 尚未等卡的训练：批准后由训练进程带 allow_preempt 申请
    req2 = service.request(tenant="a", requester="u", target_kind="training_job", target_id="tj-idle",
                           reason="next in line")
    assert service.approve(req2["request_id"], "sre1")["status"] == "approved"
    assert service.is_approved("training_job", "tj-idle")


# ----------------------------------------------------------------------------- 资源数据源
def test_prometheus_dcgm_source():
    def handler(req: httpx.Request):
        q = req.url.params["query"]
        val = {"DCGM_FI_DEV_GPU_UTIL": "87", "DCGM_FI_DEV_FB_USED": "20000", "DCGM_FI_DEV_FB_FREE": "2528",
               "DCGM_FI_DEV_GPU_TEMP": "71", "DCGM_FI_DEV_POWER_USAGE": "240.5"}[q]
        return httpx.Response(200, json={"data": {"result": [{"metric": {
            "Hostname": "gpu-a", "gpu": "0", "modelName": "NVIDIA GeForce RTX 2080 Ti", "UUID": "GPU-1"},
            "value": [0, val]}]}})
    src = PrometheusGpuSource("http://prom", client=httpx.Client(transport=httpx.MockTransport(handler)))
    dev = src.collect()["devices"][0]
    assert dev["util_pct"] == 87 and dev["mem_total_mb"] == 22528 and dev["power_w"] == 240.5


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def test_kubernetes_hami_source_and_collect_errors():
    node = _ns(metadata=_ns(name="gpu-a", labels={"gpu-model": "rtx-2080ti"}),
               spec=_ns(taints=[_ns(key="dedicated", value="inference")]),
               status=_ns(capacity={"nvidia.com/gpu": "1"}, allocatable={"nvidia.com/gpu": "10"}))
    cpu_node = _ns(metadata=_ns(name="cpu", labels={}), spec=_ns(taints=None),
                   status=_ns(capacity={}, allocatable={}))

    def pod(name, ns, limits, ann=None, labels=None):
        return _ns(metadata=_ns(name=name, namespace=ns, labels=labels or {}, annotations=ann or {}),
                   spec=_ns(node_name="gpu-a", priority_class_name="online-critical",
                            containers=[_ns(resources=_ns(limits=limits, requests=None))]),
                   status=_ns(phase="Running"))
    pods = [pod("triton-0", "bp-online", {"nvidia.com/gpu": "1", "nvidia.com/gpucores": "100",
                                          "nvidia.com/gpumem-percentage": "100"},
                ann={"hami.io/vgpu-devices-allocated": "GPU-1,NVIDIA,22528,100:;"},
                labels={"biopulse.ai/tenant": "platform", "biopulse.ai/workload": "triton"}),
            pod("api-0", "bp-online", {"cpu": "1"}),
            pod("nb-0", "bp-dev", {"nvidia.com/gpu": "1", "nvidia.com/gpumem": "6144", "nvidia.com/gpucores": "30"})]
    api = _ns(list_node=lambda: _ns(items=[node, cpu_node]),
              list_pod_for_all_namespaces=lambda field_selector: _ns(items=pods))
    out = KubernetesGpuSource(api).collect()
    assert [n["node"] for n in out["nodes"]] == ["gpu-a"] and out["nodes"][0]["role"] == "inference"
    alloc = {a["pod"]: a for a in out["allocations"]}
    assert set(alloc) == {"triton-0", "nb-0"}
    assert alloc["triton-0"]["exclusive"] and alloc["triton-0"]["devices"] == ["GPU-1"]
    assert alloc["nb-0"]["gpumem_mb"] == 6144 and not alloc["nb-0"]["exclusive"]
    assert out["nodes"][0]["allocated"]["nvidia.com/gpucores"] == 130

    class Broken:
        name = "broken"

        def collect(self):
            raise RuntimeError("prometheus down")
    merged = collect([Broken(), StaticGpuSource([{"node": "n1", "index": "0", "model": "3090"}])])
    assert merged["errors"][0]["source"] == "broken" and merged["devices"][0]["node"] == "n1"
    assert parse_hami_devices("GPU-a,NVIDIA,100,10:;GPU-b,NVIDIA,100,10:;") == ["GPU-a", "GPU-b"]

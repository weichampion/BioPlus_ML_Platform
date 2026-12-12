"""Airflow GPU 阶段 → gpu-arbiter managed 作业：抢占后自动续跑、XCom 取回、失败交给 Airflow 重试。"""
from __future__ import annotations

import json

import pytest
from biopulse_pipelines import gpu_arbiter as GA
from fake_arbiter import FakeArbiter


@pytest.fixture()
def arb():
    a = FakeArbiter()
    yield a
    a.close()


def _tpl():
    return GA.pod_template(image="trainer:1", command=["python", "-m", "biopulse_ml.cli"], args=["train"],
                           labels={"biopulse.ai/tenant": "team-ocsr"}, env={"A": "1"})


def test_pod_template_leaves_gpu_fields_to_arbiter():
    t = _tpl()
    c = t["spec"]["containers"][0]
    assert "nvidia.com/gpu" not in c["resources"]["limits"] and "nodeSelector" not in t["spec"]
    assert {"name": "A", "value": "1"} in c["env"]
    assert any(e["name"] == "POD_NAMESPACE" for e in c["env"])
    assert c["resources"]["limits"]["cpu"]                     # bp-training-* ResourceQuota 要求 limits.cpu
    # PodSecurity restricted（bp-training-* 命名空间强制）
    assert t["spec"]["securityContext"]["runAsNonRoot"] is True
    assert t["spec"]["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert c["securityContext"] == {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}


def test_holder_id_is_stable_and_label_safe():
    h = GA.holder_id("train", "manual__2026-12-08T17:00:00+00:00")
    assert h == GA.holder_id("train", "manual__2026-12-08T17:00:00+00:00")
    assert len(h) <= 50 and all(ch.isalnum() or ch == "-" for ch in h)


def test_preempted_then_resubmitted_then_completed(arb):
    """仲裁器侧：HELD → 被在线模型抢占（PREEMPTED）→ 自动重排（新 lease，attempt=2）→ completed"""
    script = iter(["held", "preempt", "held2", "done"])

    def on_list():
        step = next(script, None)
        ls = sorted(arb.leases.values(), key=lambda x: x["created_at"])
        if step == "held":
            ls[-1]["state"] = "HELD"
        elif step == "preempt":
            ls[-1].update(state="PREEMPTED", end_reason="preempted")
            n = arb.create({"holder": ls[-1]["holder"]})
            n["attempt"] = 2
        elif step == "held2":
            ls[-1]["state"] = "HELD"
        elif step == "done":
            ls[-1].update(state="ENDED", end_reason="completed")
            arb.logs[ls[-1]["lease_id"]] = "step 10\n" + json.dumps({"training_run_id": "r1", "metrics": {"f1": 0.9}})

    arb.on_list = on_list
    out = GA.run_stage(stage="train", run_id="r1", template=_tpl(), gpumem_mb=6000, url=arb.url, poll_s=0.01,
                       log=lambda *_: None)
    assert out == {"training_run_id": "r1", "metrics": {"f1": 0.9}}
    first = sorted(arb.leases.values(), key=lambda x: x["created_at"])[0]["body"]
    assert first["resubmit_on_preempt"] is True and first["namespace"] == "bp-training-ocsr"
    assert first["gpumem_mb"] == 6000 and first["priority"] == "training-full"


def test_failed_job_raises_for_airflow_retry(arb):
    def on_list():
        for x in arb.leases.values():
            x.update(state="ENDED", end_reason="failed")
            arb.logs[x["lease_id"]] = "Traceback: boom"

    arb.on_list = on_list
    with pytest.raises(GA.ArbiterStageError, match="failed"):
        GA.run_stage(stage="train", run_id="r2", template=_tpl(), gpumem_mb=1000, url=arb.url, poll_s=0.01,
                     log=lambda *_: None)


def test_last_json_line():
    assert GA.last_json_line('x\n{"a": 1}\nfoo {bad}\n') == {"a": 1}
    assert GA.last_json_line("") == {}


@pytest.mark.parametrize("node", [None, "17"])
def test_node_is_forwarded_only_when_pinned(arb, node):
    def on_list():
        for x in arb.leases.values():
            x.update(state="ENDED", end_reason="completed")
            arb.logs[x["lease_id"]] = "{\"ok\": 1}"

    arb.on_list = on_list
    GA.run_stage(stage="train", run_id="r3", template=_tpl(), gpumem_mb=1000, url=arb.url, poll_s=0.01,
                 node=node, log=lambda *_: None)
    body = next(iter(arb.leases.values()))["body"]
    assert body.get("node") == node                       # None：不带 node，由仲裁器挑（会遵守 PVC 所在节点）


def test_pod_template_exposes_node_name():
    env = {e["name"]: e for e in _tpl()["spec"]["containers"][0]["env"]}
    assert env["NODE_NAME"]["valueFrom"]["fieldRef"]["fieldPath"] == "spec.nodeName"


def test_task_type_is_forwarded(arb):
    def on_list():
        for x in arb.leases.values():
            x.update(state="ENDED", end_reason="completed")
            arb.logs[x["lease_id"]] = "{}"

    arb.on_list = on_list
    GA.run_stage(stage="train", run_id="r4", template=_tpl(), gpumem_mb=1000, url=arb.url, poll_s=0.01,
                 task_type="training-bf16", log=lambda *_: None)
    assert next(iter(arb.leases.values()))["body"]["task_type"] == "training-bf16"

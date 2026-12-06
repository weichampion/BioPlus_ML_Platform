"""门禁执行器（FR-REL-13 / FR-REL-14）：模式选择、K8s Job 规格与失败收敛。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from kubernetes import client as k8s
from release_controller import gates as gates_mod
from release_controller.gates import K8sJobGateRunner, SubprocessGateRunner, judge

REL = {"release_id": "rel-0123456789abcdef", "task_name": "ocsr", "task_type": "ocsr", "model": "ocsr",
       "semantic_version": "1.0.0", "manifest_sha256": "abc"}


def _write_report(root: Path, layer: str, manifest: str = "abc", passed: bool = True) -> None:
    p = root / "gates" / f"{layer}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"layer": layer, "artifact_manifest_sha256": manifest, "passed": passed}),
                 encoding="utf-8")


class FakeBatch:
    def __init__(self) -> None:
        self.jobs = {}
        self.status = SimpleNamespace(succeeded=0, failed=0, active=1)

    def create_namespaced_job(self, namespace, job):
        if job.metadata.name in self.jobs:
            raise k8s.exceptions.ApiException(status=409)
        self.jobs[job.metadata.name] = job

    def read_namespaced_job_status(self, name, namespace):
        if name not in self.jobs:
            raise k8s.exceptions.ApiException(status=404)
        return SimpleNamespace(status=self.status)


def test_judge_requires_bound_manifest():
    reports = {"G1_export": {"artifact_manifest_sha256": "other", "passed": True}}
    ok, failures = judge(reports, ["G1_export"], "abc")
    assert not ok and failures[0]["reason"] == "manifest_mismatch"


def test_make_gate_runner_rejects_unknown(monkeypatch):
    monkeypatch.setenv("GATE_RUNNER", "typo")
    with pytest.raises(ValueError, match="GATE_RUNNER"):
        gates_mod.make_gate_runner()


def test_make_gate_runner_selects_subprocess_and_k8s(monkeypatch):
    monkeypatch.setenv("GATE_RUNNER", "subprocess")
    assert isinstance(gates_mod.make_gate_runner(), SubprocessGateRunner)
    monkeypatch.setenv("GATE_RUNNER", "k8s")
    monkeypatch.setenv("GATE_NODE_SELECTOR", '{"gpu-model": "rtx-2080ti"}')
    monkeypatch.setattr(gates_mod, "K8sJobGateRunner", lambda **kw: kw)
    cfg = gates_mod.make_gate_runner()
    assert cfg["namespace"] == "bp-online" and cfg["node_selector"] == {"gpu-model": "rtx-2080ti"}


def test_k8s_job_uses_shared_pvc_and_reports(tmp_path):
    batch = FakeBatch()
    runner = K8sJobGateRunner(batch=batch, core=SimpleNamespace(), client=k8s)
    art = tmp_path / "ocsr" / "ocsr" / "1.0.0"
    info = runner.submit(REL, art, ["G1_export", "G2_runtime"])
    assert info["job"] == "gate-456789abcdef"
    job = batch.jobs[info["job"]]
    pod = job.spec.template.spec
    volume = pod.volumes[0]
    assert volume.persistent_volume_claim.claim_name == "release-artifacts"
    assert pod.containers[0].args[-1] == "G1_export,G2_runtime"
    assert str(art) in pod.containers[0].args
    assert job.metadata.labels["biopulse.ai/tenant"] == "platform"

    # Job 还在跑：不收集
    assert runner.collect(REL, art, ["G1_export", "G2_runtime"]) is None

    _write_report(art, "G1_export")
    _write_report(art, "G2_runtime")
    batch.status = SimpleNamespace(succeeded=1, failed=0, active=0)
    reports = runner.collect(REL, art, ["G1_export", "G2_runtime"])
    assert reports and judge(reports, ["G1_export", "G2_runtime"], "abc")[0]


def test_k8s_job_completed_without_report_fails_fast(tmp_path):
    batch = FakeBatch()
    runner = K8sJobGateRunner(batch=batch, core=SimpleNamespace(), client=k8s)
    art = tmp_path / "ocsr" / "ocsr" / "1.0.0"
    runner.submit(REL, art, ["G1_export"])
    batch.status = SimpleNamespace(succeeded=1, failed=0, active=0)
    reports = runner.collect(REL, art, ["G1_export"])
    assert reports is not None
    ok, failures = judge(reports, ["G1_export"], "abc")
    assert not ok and failures[0]["reason"] == "failed"


def test_k8s_job_failure_produces_gate_failure(tmp_path):
    batch = FakeBatch()
    runner = K8sJobGateRunner(batch=batch, core=SimpleNamespace(), client=k8s)
    art = tmp_path / "ocsr" / "ocsr" / "1.0.0"
    runner.submit(REL, art, ["G1_export"])
    batch.status = SimpleNamespace(succeeded=0, failed=1, active=0)
    reports = runner.collect(REL, art, ["G1_export"])
    assert reports is not None
    ok, failures = judge(reports, ["G1_export"], "abc")
    assert not ok and failures[0]["reason"] == "failed"

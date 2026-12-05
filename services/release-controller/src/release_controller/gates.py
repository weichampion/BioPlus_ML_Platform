"""门禁 Job 提交与报告收集（SPEC §9.4）。

- FR-REL-14：门禁在独立 Job 中执行，不占用线上 Triton Pod；控制器只提交与收集。
- FR-REL-13：GateReport 必须绑定 manifest hash，不匹配即失败（防止复用旧报告）。

报告格式（ml/src/biopulse_ml/gates 产出）：
    {"layer": "G1_export", "artifact_manifest_sha256": "...", "passed": true, "metrics": {...}, ...}
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Protocol


class GateRunner(Protocol):
    def submit(self, rel: dict, art_root: Path, required: list[str]) -> dict: ...
    def collect(self, rel: dict, art_root: Path, required: list[str]) -> dict[str, dict] | None: ...


def read_reports(art_root: Path) -> dict[str, dict]:
    out = {}
    gdir = art_root / "gates"
    if gdir.exists():
        for p in sorted(gdir.glob("G*.json")):
            rep = json.loads(p.read_text(encoding="utf-8"))
            out[rep.get("layer", p.stem)] = rep
    return out


def judge(reports: dict[str, dict], required: list[str], manifest_sha256: str) -> tuple[bool, list[dict]]:
    failures = []
    for layer in required:
        rep = reports.get(layer)
        if rep is None:
            failures.append({"layer": layer, "reason": "missing"})
        elif rep.get("artifact_manifest_sha256") != manifest_sha256:
            failures.append({"layer": layer, "reason": "manifest_mismatch",
                             "bound": rep.get("artifact_manifest_sha256")})
        elif not rep.get("passed"):
            failures.append({"layer": layer, "reason": "failed", "detail": rep.get("failures") or rep.get("gates")})
    return not failures, failures


class FileGateRunner:
    """Gate Job 由外部（Airflow / K8s Job）写报告到制品目录；控制器只轮询收集。"""

    def submit(self, rel, art_root, required):
        return {"mode": "external", "expect": required}

    def collect(self, rel, art_root, required):
        reports = read_reports(art_root)
        if not all(layer in reports for layer in required):
            return None
        return reports


class SubprocessGateRunner(FileGateRunner):
    """本地开发用：以子进程模拟独立 Gate Job（`python -m biopulse_ml.gates`）。"""

    def __init__(self, golden: str | None = None, taskspec_dir: str = "./tasks") -> None:
        self.golden = golden
        self.taskspec_dir = taskspec_dir
        self._procs: dict[str, subprocess.Popen] = {}

    def submit(self, rel, art_root, required):
        cmd = [sys.executable, "-m", "biopulse_ml.gates", "run", "--artifact", str(art_root),
               "--task", rel["task_name"], "--taskspec-dir", self.taskspec_dir, "--layers", ",".join(required)]
        if self.golden:
            cmd += ["--golden", self.golden]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=os.environ.copy())
        self._procs[rel["release_id"]] = proc
        return {"mode": "subprocess", "pid": proc.pid, "cmd": cmd}

    def collect(self, rel, art_root, required):
        proc = self._procs.get(rel["release_id"])
        if proc is not None and proc.poll() is None:
            return None
        reports = read_reports(art_root)
        if proc is not None:
            self._procs.pop(rel["release_id"], None)
            for layer in required:   # Job 结束但没写报告 → 视为失败，避免永远 GATING
                reports.setdefault(layer, {"layer": layer, "passed": False, "failures": ["gate job produced no report"],
                                           "artifact_manifest_sha256": rel.get("manifest_sha256")})
            return reports
        return reports if all(layer in reports for layer in required) else None


class K8sJobGateRunner(FileGateRunner):  # pragma: no cover - 需要集群
    """生产：每层门禁一个 K8s Job（GPU 门禁调度到训练卡或维护窗口），报告写回制品目录/MinIO。"""

    def __init__(self, namespace: str = "bp-orchestration", image: str = "harbor.local/biopulse/gates:latest") -> None:
        from kubernetes import client, config  # noqa: PLC0415

        config.load_incluster_config()
        self.batch = client.BatchV1Api()
        self.client = client
        self.namespace = namespace
        self.image = image

    def submit(self, rel, art_root, required):
        c = self.client
        name = f"gate-{rel['release_id'][-12:].lower()}"
        job = c.V1Job(
            metadata=c.V1ObjectMeta(name=name, labels={"biopulse.ai/release": rel["release_id"],
                                                        "biopulse.ai/workload": "gate"}),
            spec=c.V1JobSpec(backoff_limit=1, active_deadline_seconds=1800, ttl_seconds_after_finished=86400,
                             template=c.V1PodTemplateSpec(spec=c.V1PodSpec(
                                 restart_policy="Never", priority_class_name="batch",
                                 containers=[c.V1Container(
                                     name="gate", image=self.image,
                                     args=["run", "--artifact", str(art_root), "--task", rel["task_name"],
                                           "--layers", ",".join(required)])]))))
        try:
            self.batch.create_namespaced_job(self.namespace, job)
        except c.exceptions.ApiException as exc:
            if exc.status != 409:   # 已存在 = 幂等
                raise
        return {"mode": "k8s", "job": name}

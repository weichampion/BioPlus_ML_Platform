"""门禁 Job 提交与报告收集（SPEC §9.4）。

- FR-REL-14：门禁在独立 Job 中执行，不占用线上 Triton Pod；控制器只提交与收集。
- FR-REL-13：GateReport 必须绑定 manifest hash，不匹配即失败（防止复用旧报告）。

报告格式（ml/src/biopulse_ml/gates 产出）：
    {"layer": "G1_export", "artifact_manifest_sha256": "...", "passed": true, "metrics": {...}, ...}

运行模式由 `GATE_RUNNER` 选择：
- `file`：报告由外部写入制品目录（Airflow / 手工）；
- `subprocess`：控制器内子进程执行 `python -m biopulse_ml.gates`（单机 / 过渡期）；
- `k8s`：每层门禁一个 K8s Job，制品目录由共享 PVC 挂载（生产推荐）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Protocol

GATE_LAYERS_ENV = "GATE_LAYERS"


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


def _failure_reports(required: list[str], manifest_sha256: str, detail: str) -> dict[str, dict]:
    return {layer: {"layer": layer, "passed": False, "failures": [detail],
                    "artifact_manifest_sha256": manifest_sha256} for layer in required}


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


class K8sJobGateRunner(FileGateRunner):
    """生产：每层门禁一个 K8s Job，报告写回共享制品 PVC（FR-REL-14）。

    - 制品 PVC MUST 与控制器挂载同一个卷（默认 `release-artifacts` → `/artifacts`）；
    - `local-path` 是 RWO 且节点绑定，因此 Job 默认跟随控制器所在推理节点；
    - Job 名为 `gate-<release_id 后 12 位>`，控制器重启后仍可按名字重新收集。
    """

    def __init__(self, namespace: str = "bp-online", image: str = "harbor.local/biopulse/platform:0.1.0",
                 artifacts_pvc: str = "release-artifacts", artifact_mount: str = "/artifacts",
                 service_account: str = "release-controller", taskspec_mount: str = "/etc/biopulse/tasks",
                 node_selector: dict | None = None, tolerations: list[dict] | None = None,
                 scheduler_name: str | None = None, volcano_queue: str | None = None,
                 batch=None, core=None, client=None) -> None:
        self.namespace = namespace
        self.image = image
        self.artifacts_pvc = artifacts_pvc
        self.artifact_mount = artifact_mount.rstrip("/") or "/artifacts"
        self.service_account = service_account
        self.taskspec_mount = taskspec_mount
        self.node_selector = node_selector or {}
        self.tolerations = tolerations or []
        self.scheduler_name = scheduler_name or None
        self.volcano_queue = volcano_queue or None
        self._submitted: dict[str, str] = {}
        if batch is None:
            from kubernetes import client as k8s_client  # noqa: PLC0415
            from kubernetes import config  # noqa: PLC0415

            try:
                config.load_incluster_config()
            except Exception:  # noqa: BLE001 - L1 宿主机控制器回退 kubeconfig
                config.load_kube_config()
            batch = k8s_client.BatchV1Api()
            core = core or k8s_client.CoreV1Api()
            client = client or k8s_client
        self.batch = batch
        self.core = core
        self.client = client

    def _job_name(self, rel: dict) -> str:
        # DNS-1123，<= 63 字符；release_id 本身是 `rel-<hex>`。
        return f"gate-{rel['release_id'][-12:].lower()}"

    def _job_manifest(self, rel: dict, needed: list[str], art_root: Path) -> object:  # pragma: no cover
        c = self.client
        # 控制器与 Job 挂载同一个 PVC 的同一个路径，因此 art_root 可以直接复用。
        artifact_path = str(art_root)
        args = ["-m", "biopulse_ml.gates", "run", "--artifact", artifact_path,
                "--task", rel["task_name"], "--taskspec-dir", self.taskspec_mount,
                "--layers", ",".join(needed)]
        env = [c.V1EnvVar(name="TASKSPEC_DIR", value=self.taskspec_mount),
               c.V1EnvVar(name="PYTHONUNBUFFERED", value="1"),
               c.V1EnvVar(name="NVIDIA_VISIBLE_DEVICES", value="void")]  # 门禁不用 GPU，不让它绕过 HAMi 看到整卡
        env_from = [c.V1EnvFromSource(config_map_ref=c.V1ConfigMapEnvSource(name="biopulse-config")),
                    c.V1EnvFromSource(secret_ref=c.V1SecretEnvSource(name="biopulse-secrets"))]
        container = c.V1Container(
            name="gate", image=self.image, command=["python"], args=args,
            env=env, env_from=env_from,
            resources=c.V1ResourceRequirements(
                requests={"cpu": "500m", "memory": "1Gi"},
                limits={"cpu": "2", "memory": "4Gi"}),
            volume_mounts=[c.V1VolumeMount(name="artifacts", mount_path=self.artifact_mount),
                           c.V1VolumeMount(name="tmp", mount_path="/tmp")],  # noqa: S108 - 容器内固定路径
        )
        pod_annotations = ({"scheduling.volcano.sh/queue-name": self.volcano_queue}
                           if self.volcano_queue else None)
        pod_spec = c.V1PodSpec(
            restart_policy="Never", priority_class_name="batch",
            scheduler_name=self.scheduler_name,
            service_account_name=self.service_account,
            security_context=c.V1PodSecurityContext(run_as_non_root=True, run_as_user=1000, fs_group=1000),
            node_selector=self.node_selector or None,
            tolerations=[c.V1Toleration(**t) for t in self.tolerations] or None,
            containers=[container],
            volumes=[c.V1Volume(name="artifacts",
                                persistent_volume_claim=c.V1PersistentVolumeClaimVolumeSource(
                                    claim_name=self.artifacts_pvc)),
                     c.V1Volume(name="tmp", empty_dir=c.V1EmptyDirVolumeSource(size_limit="1Gi"))],
        )
        return c.V1Job(
            metadata=c.V1ObjectMeta(
                name=self._job_name(rel),
                annotations=pod_annotations,
                labels={"app": "gate", "biopulse.ai/tenant": "platform", "biopulse.ai/project": rel["task_name"],
                        "biopulse.ai/run-id": rel["release_id"], "biopulse.ai/workload": "gate",
                        "biopulse.ai/release": rel["release_id"]}),
            spec=c.V1JobSpec(backoff_limit=1, active_deadline_seconds=1800, ttl_seconds_after_finished=86400,
                             template=c.V1PodTemplateSpec(
                                 metadata=c.V1ObjectMeta(
                                     annotations=pod_annotations,
                                     labels={
                                         "app": "gate", "biopulse.ai/tenant": "platform",
                                         "biopulse.ai/project": rel["task_name"],
                                         "biopulse.ai/run-id": rel["release_id"],
                                         "biopulse.ai/workload": "gate"}),
                                 spec=pod_spec)),
        )

    def submit(self, rel, art_root, required):
        job = self._job_manifest(rel, required, art_root)
        name = job.metadata.name
        try:
            self.batch.create_namespaced_job(self.namespace, job)
        except Exception as exc:  # noqa: BLE001 - 409 = 幂等；其它错误交给控制器重试
            status = getattr(exc, "status", None)
            if status != 409:
                raise
        self._submitted[rel["release_id"]] = name
        return {"mode": "k8s", "job": name, "namespace": self.namespace}

    def _job_status(self, name: str):
        try:
            return self.batch.read_namespaced_job_status(name, self.namespace)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status", None) == 404:
                return None
            raise

    def collect(self, rel, art_root, required):
        name = self._submitted.get(rel["release_id"]) or self._job_name(rel)
        status = self._job_status(name)
        if status is not None:
            st = getattr(status, "status", None)
            completions = getattr(st, "succeeded", None) or 0
            failed = getattr(st, "failed", None) or 0
            active = getattr(st, "active", None) or 0
            if completions < 1:
                if failed > 0 and active == 0:
                    reports = read_reports(art_root)
                    failures = _failure_reports(required, rel.get("manifest_sha256"),
                                                f"gate job {name} failed")
                    for layer, report in failures.items():
                        reports.setdefault(layer, report)
                    self._submitted.pop(rel["release_id"], None)
                    return reports
                return None

        reports = read_reports(art_root)
        missing = [layer for layer in required if layer not in reports]
        if missing:
            if status is not None and completions >= 1:
                # Job 已成功退出但仍缺报告：立即失败，避免卡到 GATING 超时。
                failures = _failure_reports(missing, rel.get("manifest_sha256"),
                                            f"gate job {name} completed without report")
                reports.update(failures)
                self._submitted.pop(rel["release_id"], None)
                return reports
            return None
        self._submitted.pop(rel["release_id"], None)
        return reports


def make_gate_runner(settings=None) -> GateRunner:
    """按 `GATE_RUNNER` 构造门禁执行器；未知值直接报错，避免静默卡在 GATING。"""
    kind = (os.environ.get("GATE_RUNNER") or "file").strip().lower()
    taskspec_dir = getattr(settings, "taskspec_dir", os.environ.get("TASKSPEC_DIR", "./tasks"))
    if kind in ("file", "external"):
        return FileGateRunner()
    if kind in ("subprocess", "local"):
        return SubprocessGateRunner(os.environ.get("GATE_GOLDEN"), taskspec_dir)
    if kind in ("k8s", "kubernetes"):
        node_selector = {}
        raw_selector = os.environ.get("GATE_NODE_SELECTOR", "")
        if raw_selector:
            node_selector = json.loads(raw_selector)
        tolerations = []
        raw_tolerations = os.environ.get("GATE_TOLERATIONS", "")
        if raw_tolerations:
            tolerations = json.loads(raw_tolerations)
        kwargs: dict = dict(
            namespace=os.environ.get("GATE_NAMESPACE", "bp-online"),
            image=os.environ.get("GATE_IMAGE", "harbor.local/biopulse/platform:0.1.0"),
            artifacts_pvc=os.environ.get("GATE_ARTIFACTS_PVC", "release-artifacts"),
            artifact_mount=os.environ.get("GATE_ARTIFACT_MOUNT", "/artifacts"),
            service_account=os.environ.get("GATE_SERVICE_ACCOUNT", "release-controller"),
            taskspec_mount=os.environ.get("GATE_TASKSPEC_MOUNT", taskspec_dir),
            node_selector=node_selector, tolerations=tolerations,
        )
        if os.environ.get("GATE_SCHEDULER_NAME"):
            kwargs["scheduler_name"] = os.environ["GATE_SCHEDULER_NAME"]
        if os.environ.get("GATE_VOLCANO_QUEUE"):
            kwargs["volcano_queue"] = os.environ["GATE_VOLCANO_QUEUE"]
        return K8sJobGateRunner(**kwargs)
    raise ValueError(f"unknown GATE_RUNNER={kind!r} (expected file|subprocess|k8s)")

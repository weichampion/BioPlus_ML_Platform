"""部署清单的静态约束（FR-TEN-01/02、SPEC §9.5 / §10.2 / §11.3、FR-WEB-07 契约同步）。"""

from __future__ import annotations

import glob
import importlib.util
import re
from pathlib import Path

import yaml
from biopulse_tasks import load_taskspec_dir

ROOT = Path(__file__).resolve().parents[1]


def docs(pattern: str):
    for f in sorted(glob.glob(str(ROOT / pattern), recursive=True)):
        for d in yaml.safe_load_all(Path(f).read_text(encoding="utf-8")):
            if d:
                yield f, d


def test_workloads_have_labels_limits_priority():
    for f, d in docs("deploy/k8s/**/*.yaml"):
        if d.get("kind") != "Deployment":
            continue
        tpl = d["spec"]["template"]
        for k in ("biopulse.ai/tenant", "biopulse.ai/project", "biopulse.ai/run-id", "biopulse.ai/workload"):
            assert k in tpl["metadata"]["labels"], (f, k)
        assert tpl["spec"].get("priorityClassName"), f
        for c in tpl["spec"]["containers"]:
            assert "limits" in c["resources"], (f, c["name"])


def test_every_namespace_has_quota_and_limitrange():
    all_docs = [d for _, d in docs("deploy/k8s/**/*.yaml")]
    ns = {d["metadata"]["name"] for d in all_docs if d.get("kind") == "Namespace"}
    quota = {d["metadata"]["namespace"] for d in all_docs if d.get("kind") == "ResourceQuota"}
    lr = {d["metadata"]["namespace"] for d in all_docs if d.get("kind") == "LimitRange"}
    assert ns and ns <= quota and ns <= lr


def test_priority_classes_match_spec():
    spec = {"system-critical": (1_000_000, True), "online-critical": (900_000, True), "platform": (100_000, True),
            "training-full": (5000, True), "training-hpo": (4000, True), "batch": (2000, False),
            "dev": (1000, False), "backfill": (0, False)}
    got = {d["metadata"]["name"]: (d["value"], d["preemptionPolicy"] != "Never")
           for _, d in docs("deploy/k8s/**/*.yaml") if d.get("kind") == "PriorityClass"}
    assert got == spec


def test_triton_configs():
    for p in (ROOT / "deploy/triton/model_repository").glob("*/config.pbtxt"):
        text = p.read_text(encoding="utf-8")
        assert "version_policy: { latest { num_versions: 3 } }" in text, p
        assert re.search(r"priority_levels: 2", text) and "timeout_action: REJECT" in text, p
        assert f'name: "{p.parent.name}"' in text


def test_taskspec_models_exist_in_triton_repo():
    repo = {p.name for p in (ROOT / "deploy/triton/model_repository").iterdir()}
    for spec in load_taskspec_dir(ROOT / "tasks").values():
        assert set(spec.runtime.triton_models) <= repo, spec.name


def test_openapi_in_sync():
    spec = importlib.util.spec_from_file_location("export_openapi", ROOT / "scripts" / "export_openapi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (ROOT / "services/ocsr-api/openapi.yaml").read_text(encoding="utf-8") == mod.render(), \
        "run: python scripts/export_openapi.py"


# ---------------------------------------------------------------------------
# P0 真机落地约束（docs/DEVELOPMENT.md §1.3）
# ---------------------------------------------------------------------------
def _deployments() -> dict[str, dict]:
    return {d["metadata"]["name"]: d for _, d in docs("deploy/k8s/base/*.yaml")
            if d.get("kind") == "Deployment"}


def test_release_controller_shares_triton_model_repository():
    """P0-1/P0-2：控制器必须与 Triton 同命名空间、共享模型仓库 PVC，并默认能跑门禁。"""
    dep = _deployments()["release-controller"]
    assert dep["metadata"]["namespace"] == "bp-online"
    spec = dep["spec"]["template"]["spec"]
    env = {e["name"]: e.get("value") for e in spec["containers"][0]["env"]}
    assert env["MODEL_REPOSITORY"] == "/models"
    assert env["GATE_RUNNER"] == "subprocess"          # 不再是无人写报告的 file
    mounts = {m["name"]: m["mountPath"] for m in spec["containers"][0].get("volumeMounts", [])}
    assert mounts.get("model-registry") == "/models"
    volumes = {v["name"]: v for v in spec["volumes"]}
    assert volumes["model-registry"]["persistentVolumeClaim"]["claimName"] == "model-registry"
    # PVC 必须在同一命名空间（local-path RWO 才能同时挂载）
    pvcs = {d["metadata"]["name"]: d["metadata"]["namespace"] for _, d in docs("deploy/k8s/**/*.yaml")
            if d.get("kind") == "PersistentVolumeClaim"}
    assert pvcs["model-registry"] == pvcs["release-artifacts"] == "bp-online"


def test_triton_is_hami_exclusive_and_has_torch_image():
    """P0-3/P0-4：整卡独占声明 + 含 PyTorch 的自定义镜像。"""
    dep = _deployments()["triton-ocsr"]
    container = next(c for c in dep["spec"]["template"]["spec"]["containers"] if c["name"] == "triton")
    assert "biopulse/triton" in container["image"]
    for section in ("requests", "limits"):
        limits = container["resources"][section]
        assert limits["nvidia.com/gpucores"] == "100"
        assert limits["nvidia.com/gpumem-percentage"] == "100"
    dag = (ROOT / "pipelines/airflow/dags/train_to_serve.py").read_text(encoding="utf-8")
    assert "nvidia.com/gpucores" in dag and "nvidia.com/gpumem-percentage" in dag


def test_web_workload_and_ingress_exist():
    """P0-6：Web 有 Deployment / Service / Ingress，且 nginx 以非 root 运行。"""
    dep = _deployments()["web"]
    assert dep["metadata"]["namespace"] == "bp-online"
    container = dep["spec"]["template"]["spec"]["containers"][0]
    assert container["ports"][0]["containerPort"] == 8080
    assert dep["spec"]["template"]["spec"]["securityContext"]["runAsNonRoot"] is True
    kinds = {(d.get("kind"), d["metadata"]["name"]) for _, d in docs("deploy/k8s/base/16-web.yaml")}
    assert ("Service", "web") in kinds and ("Ingress", "web") in kinds
    dockerfile = (ROOT / "deploy/docker/Dockerfile.web").read_text(encoding="utf-8")
    assert "nginx-unprivileged" in dockerfile


def test_airflow_identity_is_overlay_configurable():
    """P0-7：base 给默认值，overlay 用 patches 改 RoleBinding，不要求改 base。"""
    overlay = (ROOT / "deploy/k8s/overlays/example/kustomization.yaml").read_text(encoding="utf-8")
    assert "airflow-pod-launcher" in overlay and "spark-driver" in overlay
    assert "namespace: airflow" in overlay

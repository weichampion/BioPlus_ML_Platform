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

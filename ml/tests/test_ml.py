from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import yaml
from biopulse_core.db import make_engine
from biopulse_core.lease import GpuLeaseManager
from biopulse_ml.demo import make_artifact
from biopulse_ml.eval.bootstrap import paired_bootstrap, release_decision
from biopulse_ml.gates import parse_perf_csv, run_layers, tensor_parity
from biopulse_ml.gates.__main__ import main as gates_main
from biopulse_ml.train.repro import build_manifest, mlflow_run_name
from biopulse_ml.train.runner import EXIT_PREEMPTED, TrainingRunner
from biopulse_tasks import load_taskspec_dir

ROOT = Path(__file__).resolve().parents[2]
SPECS = load_taskspec_dir(ROOT / "tasks")
ALL = ["G1_export", "G2_runtime", "G3_perf", "G4_quality"]


def packaged(tmp: Path, task: str, quality: str) -> Path:
    src = make_artifact(SPECS[task], tmp / f"src-{quality}", quality, n=120)
    art = tmp / f"art-{quality}"
    shutil.copytree(src, art)
    (art / "manifest.yaml").write_text(yaml.safe_dump({"runtime": "onnx", "release_id": "r"}), encoding="utf-8")
    return art


@pytest.mark.parametrize("task,layers", [("ocsr", ALL), ("pathology-classification", [*ALL, "G5_classification"])])
def test_good_model_passes_all_layers(tmp_path, task, layers):
    art = packaged(tmp_path, task, "good")
    reports = run_layers(art, SPECS[task], layers, None)
    assert all(r["passed"] for r in reports.values()), {k: r["failures"] for k, r in reports.items()}
    sha = hashlib.sha256((art / "manifest.yaml").read_bytes()).hexdigest()
    assert all(r["artifact_manifest_sha256"] == sha for r in reports.values())        # FR-REL-13
    assert (art / "gates" / "G4_quality.json").exists()


def test_bad_model_is_blocked(tmp_path):
    art = packaged(tmp_path, "ocsr", "bad")
    reports = run_layers(art, SPECS["ocsr"], ALL, None)
    failed = {k for k, r in reports.items() if not r["passed"]}
    assert {"G1_export", "G2_runtime", "G3_perf", "G4_quality"} <= failed
    assert gates_main(["run", "--artifact", str(art), "--task", "ocsr", "--taskspec-dir", str(ROOT / "tasks"),
                       "--layers", "G1_export"]) == 1


def test_champion_comparison_fr_train_08(tmp_path):
    art = packaged(tmp_path, "ocsr", "good")
    # champion 与新模型完全一致 → 无提升 → 不满足 "点估计 > +0.3pp"
    shutil.copy(art / "eval" / "predictions.jsonl", art / "eval" / "champion_predictions.jsonl")
    rep = run_layers(art, SPECS["ocsr"], ["G3_perf", "G4_quality"], None)["G4_quality"]
    assert not rep["passed"] and rep["champion_comparison"]["improved"] is False


def test_bootstrap_decision():
    rng = np.random.default_rng(0)
    old = (rng.random(4000) < 0.95).astype(float)
    new = np.where(rng.random(4000) < 0.4, 1.0, old)
    d = release_decision(paired_bootstrap(new, old))
    assert d["passed"] and d["ci_low"] > 0
    assert not release_decision(paired_bootstrap(old, new))["passed"]


def test_parity_and_perf_parsing(tmp_path):
    a = {"x": np.ones((2, 3))}
    assert tensor_parity(a, a)["cosine_min"] == pytest.approx(1.0)
    assert tensor_parity(a, {"x": np.ones((3, 2))})["max_abs"] == float("inf")
    p = tmp_path / "p.csv"
    p.write_text("Concurrency,Inferences/Second,p99 latency\n1,100,20000\n", encoding="utf-8")
    assert parse_perf_csv(p) == [{"concurrency": 1, "throughput": 100.0, "p99_ms": 20.0}]


def test_repro_manifest():
    m = build_manifest(run_id="r1", dataset={"dataset_version": "ocsr-v1.3"}, hyperparams={"lr": 1e-4}, seed=42)
    assert m["seed"] == 42 and len(m["config_hash"]) == 64 and "-" in mlflow_run_name(m)


@pytest.fixture()
def leases(tmp_path):
    return GpuLeaseManager(make_engine(f"sqlite:///{tmp_path}/{uuid.uuid4().hex}.db", create_schema=True))


def _runner(tmp_path, leases, job="tr-1", **kw):
    saved = {}

    def save(path, step):
        path.write_text(str(step), encoding="utf-8")
        saved["last"] = step

    def load(path):
        return int(path.read_text(encoding="utf-8"))

    r = TrainingRunner(job_id=job, tenant="team-ocsr", leases=leases, ckpt_dir=tmp_path / "ckpt", save_fn=save,
                       load_fn=load, checkpoint_every=10, install_signal_handlers=False, poll_s=0.01, wait_s=0.1, **kw)
    return r, saved


def test_runner_sigterm_checkpoint_and_resume(tmp_path, leases):
    """FR-TRAIN-01：SIGTERM 后保存 checkpoint；重启后从最新 checkpoint 续训。"""
    r, saved = _runner(tmp_path, leases)
    done = []
    with pytest.raises(SystemExit) as e:
        for step in r.steps(100):
            done.append(step)
            if step == 24:
                r.request_stop()
    assert e.value.code == EXIT_PREEMPTED and saved["last"] == 24
    assert leases.status() == []                                         # Lease 已释放
    r2, _ = _runner(tmp_path, leases)
    resumed = list(r2.steps(30))
    assert resumed == list(range(25, 30))


def test_runner_waits_for_lease(tmp_path, leases):
    """FR-TEN-09：拿不到 Lease 不得开始训练。"""
    leases.acquire("3090", tenant="other", job_id="busy", priority=9000, preemptible=False)
    r, _ = _runner(tmp_path, leases, job="tr-2")
    with pytest.raises(SystemExit) as e:
        next(iter(r.steps(10)))
    assert e.value.code == 2

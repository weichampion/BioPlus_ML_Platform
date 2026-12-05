"""训练流水线（SPEC §8.2）：已发布数据集 → data-gate → train → evaluate → export → G1–G5。
用 CPU recipe（linear_softmax）真实训练，导出 ONNX 并用 onnxruntime 做 parity。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from biopulse_core.config import Settings
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.db import make_engine
from biopulse_core.schema import datasets, training_runs
from biopulse_ml import cli
from biopulse_ml.gates import run_layers
from biopulse_pipelines.dataset.build import BuildRequest, build_dataset
from biopulse_pipelines.dataset.engine import LocalEngine
from biopulse_pipelines.dataset.stages import settings_dict
from biopulse_pipelines.dataset.synthetic import classification_sources
from biopulse_tasks import load_taskspec_dir
from biopulse_tasks.repo import TaskSpecRepository
from sqlalchemy import select, update

pytest.importorskip("onnxruntime")
ROOT = Path(__file__).resolve().parents[2]
TASK = "pathology-classification"
CLASSES = ["tumor", "normal", "stroma", "necrosis"]


@pytest.fixture(scope="module")
def published(tmp_path_factory, monkeypatch_module=None):
    tmp = tmp_path_factory.mktemp("train")
    settings = Settings(pg_dsn=f"sqlite:///{tmp}/t.db", object_store="local", object_store_root=str(tmp / "obj"),
                        taskspec_dir=str(ROOT / "tasks"))
    db = make_engine(settings.pg_dsn, create_schema=True)
    src = classification_sources(tmp / "src", CLASSES, per_class=60, seed=1)
    res = build_dataset(BuildRequest(task=TASK, version="path-v1", source_manifest=str(src), dpi=72,
                                     thresholds={"min_per_split": 10, "min_per_class": 10}, shard_size=64),
                        engine=LocalEngine(), settings=settings_dict(settings), catalog=DatasetCatalog(db),
                        specs=TaskSpecRepository(db, ROOT / "tasks"))
    assert res.passed, res.gate_report["hard_failures"]
    cfg = tmp / "train.yaml"
    cfg.write_text(yaml.safe_dump({"recipe": "linear_softmax", "seed": 7, "hyperparams": {"epochs": 40}}),
        encoding="utf-8")
    return tmp, settings, db, cfg


def run(args, settings, monkeypatch, tmp):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp / "runs"))
    return cli.main(args, settings)


def test_data_gate(published, monkeypatch, capsys):
    tmp, settings, db, _ = published
    assert run(["data-gate", "--task", TASK, "--dataset-version", "path-v1"], settings, monkeypatch, tmp) == 0
    assert run(["data-gate", "--task", TASK, "--dataset-version", "nope"], settings, monkeypatch, tmp) == 1
    # 报告与 manifest 不绑定 → 拒绝训练（FR-DATA-14）
    with db.begin() as conn:
        row = conn.execute(select(datasets.c.gate_report).where(datasets.c.version == "path-v1")).scalar()
        conn.execute(update(datasets).where(datasets.c.version == "path-v1")
                     .values(gate_report={**row, "manifest_sha256": "stale"}))
    try:
        assert run(["data-gate", "--task", TASK, "--dataset-version", "path-v1"], settings, monkeypatch, tmp) == 1
    finally:
        with db.begin() as conn:
            conn.execute(update(datasets).where(datasets.c.version == "path-v1").values(gate_report=row))


def test_train_evaluate_export_and_gates(published, monkeypatch, capsys):
    tmp, settings, db, cfg = published
    base = ["--task", TASK, "--dataset-version", "path-v1", "--run-id", "run-1"]
    assert run(["train", *base, "--config", str(cfg), "--gpu", "none", "--no-signals"], settings, monkeypatch, tmp) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["mlflow_run_id"] == "local-run-1" and out["metrics"]["val_top1"] >= 0.9
    run_dir = Path(out["run_dir"])
    assert (run_dir / "repro_manifest.yaml").exists() and list((run_dir / "checkpoints").glob("step-*.ckpt"))

    assert run(["evaluate", *base], settings, monkeypatch, tmp) == 0
    report = json.loads((run_dir / "eval" / "eval_report.json").read_text(encoding="utf-8"))
    assert report["macro_f1"] >= 0.9 and "scanner" in report["slices"] and "macro_f1_ci95" in report

    assert run(["export", *base], settings, monkeypatch, tmp) == 0
    src = Path(json.loads(capsys.readouterr().out.strip().splitlines()[-1])["source_uri"])
    for f in ("classifier/model.onnx", "classifier/warmup.json", "parity/e2e.jsonl", "perf/perf_analyzer.csv",
              "eval/predictions.jsonl", "eval/golden.jsonl", "preprocess.yaml", "repro_manifest.yaml"):
        assert (src / f).exists(), f
    with db.connect() as conn:
        tr = conn.execute(select(training_runs).where(training_runs.c.training_run_id == "run-1")).mappings().first()
    assert tr["status"] == "exported" and tr["repro_manifest"]["data"]["dataset_version"] == "path-v1"

    # 门禁：真实 numpy ↔ ONNX Runtime 一致性 + 质量 + 校准
    art = tmp / "art"
    shutil.copytree(src, art)
    (art / "manifest.yaml").write_text(yaml.safe_dump({"runtime": "onnx"}), encoding="utf-8")
    spec = load_taskspec_dir(ROOT / "tasks")[TASK]
    reps = run_layers(art, spec, ["G1_export", "G2_runtime", "G3_perf", "G4_quality", "G5_classification"], None)
    failed = {k: r["failures"] for k, r in reps.items() if not r["passed"]}
    assert not failed, failed
    assert reps["G1_export"]["metrics"]["max_abs"] < 1e-4


def test_resume_from_checkpoint(published, monkeypatch, capsys):
    """FR-TRAIN-01：中断后重跑同一 run-id 从最新 checkpoint 续训。"""
    tmp, settings, _, cfg = published
    base = ["--task", TASK, "--dataset-version", "path-v1", "--run-id", "run-resume", "--config", str(cfg),
            "--gpu", "none", "--no-signals"]
    from biopulse_ml.train import runner as runner_mod

    calls = {"n": 0}
    real_steps = runner_mod.TrainingRunner.steps

    def interrupted(self, total):
        for s in real_steps(self, total):
            calls["n"] += 1
            if calls["n"] == 25:
                self.request_stop()
            yield s
    monkeypatch.setattr(runner_mod.TrainingRunner, "steps", interrupted)
    with pytest.raises(SystemExit):
        run(["train", *base], settings, monkeypatch, tmp)
    monkeypatch.setattr(runner_mod.TrainingRunner, "steps", real_steps)
    seen = []
    orig = real_steps

    def spy(self, total):
        for s in orig(self, total):
            seen.append(s)
            yield s
    monkeypatch.setattr(runner_mod.TrainingRunner, "steps", spy)
    assert run(["train", *base], settings, monkeypatch, tmp) == 0
    assert seen and seen[0] == 25

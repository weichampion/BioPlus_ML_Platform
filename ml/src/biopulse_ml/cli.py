"""训练流水线入口（Airflow train_to_serve DAG 的每个阶段调用一个子命令，SPEC §8.2）。

    python -m biopulse_ml.cli data-gate --task ocsr --dataset-version ocsr-v1.3
    python -m biopulse_ml.cli train     --task ocsr --dataset-version ocsr-v1.3 --config s3://.../cfg.yaml --run-id R
    python -m biopulse_ml.cli evaluate  --task ocsr --dataset-version ocsr-v1.3 --run-id R [--champion-dir D]
    python -m biopulse_ml.cli export    --task ocsr --dataset-version ocsr-v1.3 --run-id R

运行目录：{ARTIFACT_ROOT}/{task}/{run_id}/（checkpoint、模型、eval、export/）。
`export/` 就是 release-controller 的 `source_uri`（SPEC §9.1 制品输入）。
退出码：0 成功；1 门禁/校验失败；3 被抢占（已 checkpoint，重试即续训）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from biopulse_core.config import Settings
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.db import make_engine, utcnow
from biopulse_core.lease import GpuLeaseManager
from biopulse_core.preemption import PreemptionService
from biopulse_core.scheduling import JobScheduler
from biopulse_core.schema import training_jobs, training_runs
from biopulse_core.storage import make_object_store, parse_uri, upload_dir
from biopulse_tasks import get_plugin
from biopulse_tasks.metrics import bootstrap_ci
from biopulse_tasks.repo import TaskSpecRepository
from sqlalchemy import insert, select, update

from .data import DatasetIntegrityError, open_dataset
from .eval.bootstrap import paired_bootstrap, release_decision
from .progress import ProgressReporter
from .recipes import RunContext, get_recipe
from .tracking import make_tracker
from .train.arbiter_lease import ArbiterLeases
from .train.repro import build_manifest, mlflow_run_name, write_manifest
from .train.runner import EXIT_PREEMPTED, NoLease, TrainingRunner

PRIORITY = {"training-full": 5000, "training-hpo": 4000, "batch": 2000}


class Env:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env("trainer")
        self.db = make_engine(self.settings.pg_dsn, create_schema=True)
        self.store = make_object_store(self.settings)
        self.catalog = DatasetCatalog(self.db)
        self.specs = TaskSpecRepository(self.db, self.settings.taskspec_dir)
        self.artifact_root = Path(os.environ.get("ARTIFACT_ROOT", "./.data/runs"))


def _read_text(uri: str, store) -> str:
    if uri.startswith(("s3://", "local://")):
        b, k = parse_uri(uri)
        return store.get_bytes(b, k).decode()
    return Path(uri).read_text(encoding="utf-8")


def _emit(out: dict) -> None:
    print(json.dumps(out, ensure_ascii=False, default=str))
    xcom = Path("/airflow/xcom")
    if xcom.is_dir():  # pragma: no cover - KubernetesPodOperator
        (xcom / "return.json").write_text(json.dumps(out, default=str), encoding="utf-8")


def _run_dir(env: Env, task: str, run_id: str) -> Path:
    d = env.artifact_root / task / run_id.replace(":", "_").replace("+", "_")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _job_status(env: Env, training_job_id: str | None, status: str, **extra) -> None:
    if not training_job_id:
        return
    with env.db.begin() as conn:
        conn.execute(update(training_jobs).where(training_jobs.c.training_job_id == training_job_id)
                     .values(status=status, **extra))


# ---------------------------------------------------------------------------- 子命令
def cmd_data_gate(args, env: Env) -> int:
    spec = env.specs.get(args.task)
    try:
        ds = open_dataset(env.catalog, env.store, spec.task_type.value, args.dataset_version)
    except (KeyError, DatasetIntegrityError) as exc:
        _emit({"passed": False, "error": str(exc)})
        return 1
    _emit({"passed": True, "dataset_version": ds.version, "counts": ds.manifest["counts"],
           "manifest_sha256": ds.row["manifest_sha256"], "iceberg_snapshot": ds.row["iceberg_snapshot"]})
    return 0


def cmd_train(args, env: Env) -> int:
    spec, spec_version = env.specs.get_versioned(args.task)
    ds = open_dataset(env.catalog, env.store, spec.task_type.value, args.dataset_version)
    cfg = yaml.safe_load(_read_text(args.config, env.store)) or {}
    recipe = get_recipe(cfg.get("recipe", "linear_softmax"))
    run_dir = _run_dir(env, spec.name, args.run_id)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    repro = build_manifest(
        run_id=args.run_id, seed=seed, hyperparams={"recipe": recipe.name, **cfg.get("hyperparams", {})},
        dataset={"dataset_version": ds.version, "iceberg_snapshot": ds.row["iceberg_snapshot"],
                 "split_version": ds.row["split_version"], "manifest_sha256": ds.row["manifest_sha256"],
                 "task_spec": f"{spec.name}@{spec_version}"},
        image_digest=os.environ.get("IMAGE_DIGEST", ""))
    write_manifest(repro, run_dir)                                         # FR-TRAIN-02
    tracker = make_tracker(run_dir, args.run_id, f"{spec.task_type.value}/{recipe.name}", mlflow_run_name(repro))
    tracker.log_params({"recipe": recipe.name, "dataset_version": ds.version, "seed": seed,
                        **cfg.get("hyperparams", {})})
    tracker.set_tags({"training_run_id": args.run_id, "task": spec.name})
    lease_db = GpuLeaseManager(env.db)
    # --gpu none：CPU；--gpu arbiter[:<node>]：向 gpu-arbiter 申请显存（13 号机按 MB 租约）；其它：PG 整卡 Lease
    leases = (NoLease() if args.gpu == "none" else ArbiterLeases() if args.gpu.startswith("arbiter")
              else lease_db)
    approvals = PreemptionService(env.db, JobScheduler(env.db), lease_db)   # 审批状态查询（C-21）
    target = args.training_job_id or args.run_id
    runner = TrainingRunner(job_id=args.run_id, tenant=args.tenant, leases=leases, ckpt_dir=run_dir / "checkpoints",
                            save_fn=lambda p, s: None, load_fn=lambda p: 0, gpu_id=args.gpu,
                            priority=PRIORITY.get(args.priority, 5000), preemptible=args.priority != "batch",
                            wait_s=args.lease_wait_s, install_signal_handlers=args.signals,
                            allow_preempt=lambda: approvals.is_approved("training_job", target))
    _job_status(env, args.training_job_id, "running")
    with env.db.begin() as conn:                                           # 续训：把 preempted 改回 running
        conn.execute(update(training_runs).where(training_runs.c.training_run_id == args.run_id)
                     .values(status="running"))
    with env.db.begin() as conn:
        if conn.execute(select(training_runs.c.training_run_id).where(
                training_runs.c.training_run_id == args.run_id)).first() is None:
            conn.execute(insert(training_runs).values(
                training_run_id=args.run_id, training_job_id=args.training_job_id, task_type=spec.task_type.value,
                mlflow_run_id=tracker.run_id, status="running", repro_manifest=repro, artifact_uri=str(run_dir)))
    progress = ProgressReporter(env.db, args.run_id, tracker, model=getattr(recipe, "title", recipe.name),
                                epochs=cfg.get("hyperparams", {}).get("epochs"))
    runner.on_step = progress.on_step
    ctx = RunContext(run_id=args.run_id, run_dir=run_dir, spec=spec, hyperparams=cfg.get("hyperparams", {}),
                     seed=seed, runner=runner, tracker=progress)
    try:
        metrics = recipe.fit(ds, ctx)
    except SystemExit as exc:                                              # 抢占 / Lease 超时
        status = "preempted" if exc.code == EXIT_PREEMPTED else "waiting_gpu"
        with env.db.begin() as conn:
            conn.execute(update(training_runs).where(training_runs.c.training_run_id == args.run_id)
                         .values(status=status))
        progress.flush()
        tracker.end("KILLED")
        raise
    with env.db.begin() as conn:
        conn.execute(update(training_runs).where(training_runs.c.training_run_id == args.run_id).values(
            status="trained", metrics=metrics, mlflow_run_id=tracker.run_id))
    tracker.end()
    _emit({"training_run_id": args.run_id, "mlflow_run_id": tracker.run_id, "run_dir": str(run_dir),
           "metrics": metrics})
    return 0


def cmd_evaluate(args, env: Env) -> int:
    spec = env.specs.get(args.task)
    ds = open_dataset(env.catalog, env.store, spec.task_type.value, args.dataset_version)
    run_dir = _run_dir(env, spec.name, args.run_id)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    recipe = get_recipe(cfg.get("recipe", "linear_softmax"))
    samples = list(ds.samples(args.split))
    preds = recipe.predict(run_dir, spec, samples)
    golden = ds.golden(args.split)
    ev = get_plugin(spec.task_type).evaluator(spec)
    report = ev.evaluate(preds, golden)                                    # 含切片（FR-TRAIN-06）
    primary = spec.metrics.primary
    lab = {g["item_id"]: g for g in golden}
    per_item = np.array([ev.evaluate([p], [lab[p["item_id"]]])[primary] for p in preds if p["item_id"] in lab])
    report["primary"] = primary
    if len(per_item):
        report[f"{primary}_ci95"] = list(bootstrap_ci(per_item))
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(exist_ok=True)
    (eval_dir / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8")
    (eval_dir / "golden.jsonl").write_text("".join(json.dumps(g, default=str) + "\n" for g in golden), encoding="utf-8")
    if args.champion_dir:                                                  # FR-TRAIN-07/08 配对对比
        champ_file = Path(args.champion_dir) / "eval" / "predictions.jsonl"
        champ = [json.loads(x) for x in champ_file.read_text(encoding="utf-8").splitlines() if x.strip()]
        (eval_dir / "champion_predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in champ),
            encoding="utf-8")
        cmap = {p["item_id"]: p for p in champ}
        ids = [p["item_id"] for p in preds if p["item_id"] in cmap and p["item_id"] in lab]
        new = np.array([ev.evaluate([p], [lab[p["item_id"]]])[primary] for p in preds if p["item_id"] in ids])
        old = np.array([ev.evaluate([cmap[i]], [lab[i]])[primary] for i in ids])
        report["champion_comparison"] = release_decision(paired_bootstrap(new, old))
    (eval_dir / "eval_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    with env.db.begin() as conn:
        row = conn.execute(select(training_runs.c.metrics)
                           .where(training_runs.c.training_run_id == args.run_id)).first()
        merged = {**((row[0] if row else None) or {}),
                  **{f"test_{k}": v for k, v in report.items() if isinstance(v, (int, float))}}
        conn.execute(update(training_runs).where(training_runs.c.training_run_id == args.run_id)
                     .values(status="evaluated", metrics=merged))
    _emit({"run_id": args.run_id, "primary": primary, "value": report.get(primary), "n": report.get("n")})
    return 0


def cmd_export(args, env: Env) -> int:
    spec = env.specs.get(args.task)
    ds = open_dataset(env.catalog, env.store, spec.task_type.value, args.dataset_version)
    run_dir = _run_dir(env, spec.name, args.run_id)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    recipe = get_recipe(cfg.get("recipe", "linear_softmax"))
    out = Path(args.out) if args.out else run_dir / "export"
    if out.exists():
        shutil.rmtree(out)                                                  # 确定性重建（幂等）
    out.mkdir(parents=True)
    recipe.export(run_dir, spec, out, list(ds.samples(args.split)))
    shutil.copytree(run_dir / "eval", out / "eval")                        # G4 质量门禁输入
    shutil.copy2(run_dir / "repro_manifest.yaml", out / "repro_manifest.yaml")
    source_uri = str(out.resolve())
    if args.upload:   # 跨命名空间交付：训练只写 mlflow 桶（FR-TRAIN-03），控制器按前缀下载打包
        digest = hashlib.sha256()
        for p in sorted(out.rglob("*")):
            if p.is_file():
                digest.update(str(p.relative_to(out)).encode())
                digest.update(p.read_bytes())
        source_uri = upload_dir(env.store, "mlflow", f"runs/{spec.name}/{args.run_id}/export-{digest.hexdigest()[:16]}",
                                out)
    with env.db.begin() as conn:
        conn.execute(update(training_runs).where(training_runs.c.training_run_id == args.run_id)
                     .values(status="exported", artifact_uri=source_uri, finished_at=utcnow()))
    _emit({"run_id": args.run_id, "source_uri": source_uri})
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="biopulse_ml.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("data-gate", "train", "evaluate", "export"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True)
        p.add_argument("--dataset-version", required=True)
        if name != "data-gate":
            p.add_argument("--run-id", required=True)
        if name == "train":
            p.add_argument("--config", required=True)
            p.add_argument("--training-job-id", default=None)
            p.add_argument("--tenant", default=os.environ.get("BIOPULSE_TENANT", "default"))
            p.add_argument("--gpu", default=os.environ.get("TRAIN_GPU", "3090"),
                           help="GPU Lease 的卡 ID；none = CPU；arbiter = gpu-arbiter（13 号机显存租约）")
            p.add_argument("--priority", default="training-full")
            p.add_argument("--lease-wait-s", type=float, default=3600)
            p.add_argument("--no-signals", dest="signals", action="store_false")
        if name in ("evaluate", "export"):
            p.add_argument("--split", default="test")
        if name == "evaluate":
            p.add_argument("--champion-dir", default=None)
        if name == "export":
            p.add_argument("--out", default=None)
            p.add_argument("--upload", action="store_true", default=os.environ.get("EXPORT_UPLOAD") == "1",
                           help="上传到对象存储 mlflow 桶，输出 s3:// 前缀作为 release source_uri")
    return ap


def main(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    args = build_parser().parse_args(argv)
    env = Env(settings)
    fn = {"data-gate": cmd_data_gate, "train": cmd_train, "evaluate": cmd_evaluate, "export": cmd_export}[args.cmd]
    return fn(args, env)


if __name__ == "__main__":
    sys.exit(main())

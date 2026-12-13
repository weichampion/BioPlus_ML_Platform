"""训练进度上报（C-26）：续训接上原曲线；写库失败不影响训练。"""

from __future__ import annotations

from types import SimpleNamespace

from biopulse_core.db import make_engine
from biopulse_core.schema import training_runs
from biopulse_ml.progress import MAX_POINTS, ProgressReporter
from biopulse_ml.train.runner import NoLease, TrainingRunner
from sqlalchemy import insert, select


def _reporter(db, clock=lambda: 0.0, **kw):
    tracker = SimpleNamespace(log_metrics=lambda *a, **k: None, run_id="local-x")
    return ProgressReporter(db, "r1", tracker, model="M", epochs=2, interval_s=0, clock=clock, **kw)


def _db(tmp_path):
    db = make_engine(f"sqlite:///{tmp_path}/p.db", create_schema=True)
    with db.begin() as conn:
        conn.execute(insert(training_runs).values(training_run_id="r1", task_type="t", mlflow_run_id="m",
                                                  status="running"))
    return db


def _read(db):
    with db.connect() as conn:
        return conn.execute(select(training_runs.c.progress)).scalar()


def test_progress_survives_preemption(tmp_path):
    db, t = _db(tmp_path), [0.0]
    p = _reporter(db, clock=lambda: t[0])
    for done in range(5):
        t[0] = done * 2.0
        p.on_step(done, 10)
        p.log_metrics({"train_loss": 1.0 - done / 10}, step=done - 1) if done else None
    got = _read(db)
    assert got["step"] == 4 and got["total"] == 10 and got["eta_s"] == 12 and got["resumes"] == []
    q = _reporter(db)                                    # 新进程从第 3 步的 checkpoint 续训
    q.on_step(3, 10)
    got = _read(db)
    assert [r["step"] for r in got["resumes"]] == [3]
    assert [c["step"] for c in got["curve"]] == [1, 2, 3]        # checkpoint 之后的点会重新产生
    assert q.run_id == "local-x"


def test_progress_failure_never_breaks_training(tmp_path):
    broken = make_engine(f"sqlite:///{tmp_path}/none.db")        # 没有表
    p = _reporter(broken)
    runner = TrainingRunner(job_id="r", tenant="t", leases=NoLease(), ckpt_dir=tmp_path / "c",
                            save_fn=lambda f, s: f.write_text(str(s)), load_fn=lambda f: 0,
                            install_signal_handlers=False)
    runner.on_step = p.on_step
    assert list(runner.steps(3)) == [0, 1, 2] and p.state["step"] == 3


def test_curve_is_bounded_and_keeps_validation_points(tmp_path):
    p = _reporter(_db(tmp_path))
    for s in range(3000):
        p.log_metrics({"train_loss": 1.0, **({"val_top1": 0.5} if s % 500 == 0 else {})}, step=s)
    assert len(p.state["curve"]) <= MAX_POINTS + 1
    assert sum("val_top1" in c for c in p.state["curve"]) == 6


def test_training_metrics_and_model_info_are_stored(tmp_path):
    """C-29：学习率等过程指标进入曲线且不丢精度；模型信息续训后仍在。"""
    db = _db(tmp_path)
    p = _reporter(db)
    p.set_info(params=11181642, macs=37_000_000)
    p.log_metrics({"train_loss": 1.0, "lr": 1.23456e-6, "img_s": 900.5, "other": 1.0}, step=0)
    p.on_step(1, 10)
    got = _read(db)
    assert got["info"]["params"] == 11181642
    assert got["curve"] == [{"step": 1, "train_loss": 1.0, "lr": 1.23456e-6, "img_s": 900.5}]
    for s in range(1, 3000):
        p.log_metrics({"train_loss": 1.0, "lr": 1e-4}, step=s)
    assert len(p.state["curve"]) <= MAX_POINTS + 1
    assert _reporter(db).state["info"]["params"] == 11181642

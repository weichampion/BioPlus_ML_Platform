"""Airflow 集成：DAG 静态校验（不依赖 airflow 安装）+ 任务库单测 + 装了 airflow 时的 DagBag 校验。"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.db import make_engine
from biopulse_core.schema import training_jobs
from biopulse_pipelines import airflow_tasks as T
from sqlalchemy import insert, select

ROOT = Path(__file__).resolve().parents[2]
DAGS = sorted((ROOT / "pipelines/airflow/dags").glob("*.py"))


def _module_invocations(tree: ast.AST) -> set[str]:
    """收集 `["python", "-m", "<module>"]` 与 `CLI = [...]` 里的模块名。"""
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.List):
            vals = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            if "-m" in vals and vals.index("-m") + 1 < len(vals):
                mods.add(vals[vals.index("-m") + 1])
    return mods


def test_dag_files_reference_real_entrypoints():
    """防止 DAG 引用不存在的模块（v0.1 的 DAG 就有这个问题）。"""
    seen = set()
    for f in DAGS:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        compile(tree, str(f), "exec")
        for mod in _module_invocations(tree):
            seen.add(mod)
            assert importlib.util.find_spec(mod) is not None, f"{f.name}: module {mod} not found"
        for node in ast.walk(tree):              # SparkSubmit application 路径必须存在于仓库
            if isinstance(node, ast.JoinedStr) and any(
                    isinstance(v, ast.Constant) and "spark/jobs/" in v.value for v in node.values):
                tail = "".join(v.value for v in node.values if isinstance(v, ast.Constant)).lstrip("/")
                assert (ROOT / tail).exists(), tail
    assert "biopulse_ml.cli" in seen


def test_cli_subcommands_used_by_dag_exist():
    from biopulse_ml.cli import build_parser

    tree = ast.parse((ROOT / "pipelines/airflow/dags/train_to_serve.py").read_text(encoding="utf-8"))
    used = {n.elts[0].value for n in ast.walk(tree) if isinstance(n, ast.List) and n.elts
            and isinstance(n.elts[0], ast.Constant) and n.elts[0].value in ("data-gate", "train", "evaluate",
                                                                             "export")}
    sub = next(a for a in build_parser()._actions if a.dest == "cmd")
    assert used == {"data-gate", "train", "evaluate", "export"} and used <= set(sub.choices)


@pytest.mark.skipif(importlib.util.find_spec("airflow") is None, reason="airflow 未安装（真机验证）")
def test_dagbag_imports():  # pragma: no cover
    from airflow.models import DagBag

    bag = DagBag(dag_folder=str(ROOT / "pipelines/airflow/dags"), include_examples=False)
    assert not bag.import_errors, bag.import_errors
    assert {"build_dataset", "train_to_serve"} <= set(bag.dag_ids)
    assert list(bag.get_dag("train_to_serve").topological_sort())[0].task_id == "validate_conf"


def test_training_conf_and_run_id():
    conf = T.training_conf({"task": "ocsr", "dataset_version": "v1", "config_uri": "s3://c.yaml", "tenant": None})
    assert conf["tenant"] == "team-ocsr" and conf["auto_release"] is True
    with pytest.raises(T.TaskFailed):
        T.training_conf({"task": "ocsr"})
    assert T.k8s_run_id("manual__2026-12-05T08:00:00+00:00") == "manual__2026-12-05T08-00-00-00-00"


def test_update_training_job_and_verify_dataset(tmp_path):
    dsn = f"sqlite:///{tmp_path}/a.db"
    db = make_engine(dsn, create_schema=True)
    with db.begin() as conn:
        conn.execute(insert(training_jobs).values(
            training_job_id="tj-1", tenant="acme", task_type="ocsr", task_name="ocsr", dataset_version="v1",
            config_uri="c", priority="training-full", status="queued", requested_by="u"))
    assert T.update_training_job("tj-1", "succeeded", dsn)
    assert not T.update_training_job(None, "failed", dsn)
    with db.connect() as conn:
        row = conn.execute(select(training_jobs).where(training_jobs.c.training_job_id == "tj-1")).mappings().first()
    assert row["status"] == "succeeded" and row["finished_at"] is not None
    with pytest.raises(T.TaskFailed):
        T.verify_dataset("ocsr", "missing", dsn)
    DatasetCatalog(db).register(task_type="ocsr", task_spec="ocsr@0", version="v1", snapshot=1, split_version="v1",
                                manifest_uri="local://gold-datasets/x", manifest_sha256="m", stats={},
                                gate_report={"passed": True, "manifest_sha256": "m"}, item_rows=[])
    assert T.verify_dataset("ocsr", "v1", dsn)["manifest_sha256"] == "m"


def test_request_release_payload():
    sent = []

    def handler(req: httpx.Request):
        sent.append(req)
        return httpx.Response(201, json={"release_id": "rel-1", "state": "REQUESTED"})

    conf = T.training_conf({"task": "ocsr", "dataset_version": "v1", "config_uri": "c", "semantic_version": "1.2.3"})
    out = T.request_release(conf, "tj-1", {"mlflow_run_id": "mlf"}, {"source_uri": "s3://mlflow/runs/x"},
                            controller_url="http://rc", token="tok", client=httpx.Client(
                                transport=httpx.MockTransport(handler)))
    body = json.loads(sent[0].content)
    assert out["release_id"] == "rel-1" and body["training_run_id"] == "tj-1"
    assert body["source_uri"] == "s3://mlflow/runs/x" and sent[0].headers["X-Actor"] == "airflow:tj-1"
    with pytest.raises(T.TaskFailed):
        T.request_release(conf, "tj-1", {}, {"source_uri": "x"}, controller_url="http://rc", token="t",
                          client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(422))))


def test_register_training_is_idempotent_and_versions_from_releases(tmp_path, monkeypatch):
    """数据集 → 训练：任务命名空间 / 默认模板 / 版本号都由平台推导，重试不产生第二个任务。"""
    from biopulse_core.schema import releases

    monkeypatch.setenv("TASKSPEC_DIR", str(ROOT / "tasks"))
    dsn = f"sqlite:///{tmp_path}/a.db"
    db = make_engine(dsn, create_schema=True)
    kw = dict(task="cifar10-classification", tenant="acme", dataset_version="c10-v1", pg_dsn=dsn)
    first = T.register_training(**kw)
    assert first["namespace"] == "bp-training-path" and first["config_uri"] == "configs/cifar10-resnet18.yaml"
    assert first["semantic_version"] == "0.1.0" and (ROOT / first["config_uri"]).exists()
    with db.begin() as conn:
        for i, v in enumerate(("0.1.9", "0.1.10")):      # 按数值比较，不是字符串
            conn.execute(insert(releases).values(
                release_id=f"r{i}", task_name=kw["task"], task_type="image_classification", model=kw["task"],
                semantic_version=v, training_run_id=f"t{i}", mlflow_run_id="m", dataset_version="d", git_sha="g",
                source_uri="s", models=[], state="SUCCEEDED"))
    again = T.register_training(**kw)
    assert again["training_job_id"] == first["training_job_id"] and again["semantic_version"] == "0.1.11"
    with db.connect() as conn:
        assert len(conn.execute(select(training_jobs)).all()) == 1


def test_call_runs_platform_code_in_separate_interpreter(tmp_path, monkeypatch):
    """Airflow 环境不含 SQLAlchemy 2.x：DAG 必须能经子进程执行平台代码，且失败原因要带回来。"""
    dsn = f"sqlite:///{tmp_path}/a.db"
    make_engine(dsn, create_schema=True)
    launcher = tmp_path / "py"                           # call() 会清掉 PYTHONPATH，测试环境由包装脚本补回
    launcher.write_text(f"#!/bin/sh\nPYTHONPATH='{os.pathsep.join(sys.path)}' exec {sys.executable} \"$@\"\n")
    launcher.chmod(0o755)
    monkeypatch.setenv("BIOPULSE_PYTHON", str(launcher))
    monkeypatch.setenv("TASKSPEC_DIR", str(ROOT / "tasks"))
    out = T.call("register_training", task="cifar10-classification", tenant="acme", dataset_version="v1", pg_dsn=dsn)
    assert out["training_job_id"].startswith("tj-")
    with pytest.raises(T.TaskFailed, match="was not published"):
        T.call("verify_task_dataset", task="cifar10-classification", version="nope", pg_dsn=dsn)


def test_airflow_tasks_top_level_has_no_platform_imports():
    tree = ast.parse((ROOT / "pipelines/src/biopulse_pipelines/airflow_tasks.py").read_text(encoding="utf-8"))
    mods = {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert not {m for m in mods if m.split(".")[0] in ("sqlalchemy", "biopulse_core", "biopulse_tasks")}

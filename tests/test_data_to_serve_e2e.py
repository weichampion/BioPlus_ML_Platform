"""一条龙：源数据 →（Spark 同款阶段代码）数据集 → 训练 → 评估 → 导出 → 发布 → 真实模型推理 → 血缘。

与生产的差异只在适配器：LocalEngine 代替 Spark、子进程代替 Gate Job、onnxruntime 代替 Triton、
直接调用 DAG 任务库函数代替 Airflow 调度。阶段代码、CLI、状态机、门禁、路由全部是生产代码。
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest
import yaml
from api_testkit import Api
from biopulse_core.routing import RouteWriter
from biopulse_ml import cli as ml_cli
from biopulse_pipelines import airflow_tasks as T
from biopulse_pipelines.dataset import cli as ds_cli
from biopulse_pipelines.dataset.synthetic import classification_sources
from biopulse_tasks.repo import TaskSpecRepository
from fastapi.testclient import TestClient
from ocsr_api.backend import OnnxLocalBackend
from PIL import Image
from release_controller.app import create_app as create_controller
from release_controller.artifact import ArtifactBuilder, HmacSigner
from release_controller.gates import SubprocessGateRunner
from release_controller.guardrail import StaticSli
from release_controller.machine import ControllerConfig, Deps, Reconciler
from release_controller.model_server import LocalOnnxModelServer
from release_controller.store import ReleaseStore
from release_controller.sync import LocalRepoSync

pytest.importorskip("onnxruntime")
ROOT = Path(__file__).resolve().parents[1]
TASK = "pathology-classification"
CLASSES = ["tumor", "normal", "stroma", "necrosis"]


def last_json(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_dataset_to_training_to_serving(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))   # 门禁子进程
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path / "runs"))
    repo = tmp_path / "model_repository"
    shutil.copytree(ROOT / "deploy/triton/model_repository", repo)              # 种子：只有 config.pbtxt
    api = Api(tmp_path, backend=OnnxLocalBackend(str(repo)))
    s = api.settings
    try:
        # 1) 数据集（build_dataset DAG 的 spark_build 用的就是这个入口，引擎换成 local）
        src = classification_sources(tmp_path / "raw", CLASSES, per_class=50, seed=4)
        code, built = ds_cli.run(ds_cli.parse(["--task", TASK, "--version", "path-v1", "--sources", str(src),
                                               "--engine", "local", "--min-per-split", "10",
                                               "--min-per-class", "10"]), s)
        assert code == 0, built
        assert T.verify_dataset("image_classification", "path-v1", s.pg_dsn)["manifest_sha256"]   # verify_dataset 任务

        # 2) 训练任务（API 记录）→ train_to_serve 各阶段（DAG 里的 KubernetesPodOperator 执行同样的 CLI）
        tj = api.client.post("/v1/training-jobs", json={"task": TASK, "dataset_version": "path-v1",
                                                        "config_uri": str(tmp_path / "cfg.yaml"),
                                                        "semantic_version": "1.0.0"}, headers=api.token()).json()
        (tmp_path / "cfg.yaml").write_text(yaml.safe_dump({"recipe": "linear_softmax", "seed": 3}), encoding="utf-8")
        conf = T.training_conf({**tj["conf"]})
        run_id = tj["training_job_id"]
        base = ["--task", TASK, "--dataset-version", "path-v1"]
        assert ml_cli.main(["data-gate", *base], s) == 0
        assert ml_cli.main(["train", *base, "--run-id", run_id, "--config", conf["config_uri"], "--gpu", "none",
                            "--no-signals", "--training-job-id", run_id], s) == 0
        train_out = last_json(capsys)
        assert ml_cli.main(["evaluate", *base, "--run-id", run_id], s) == 0
        assert ml_cli.main(["export", *base, "--run-id", run_id, "--upload"], s) == 0
        export_out = last_json(capsys)
        assert export_out["source_uri"].startswith("local://mlflow/runs/")        # 训练只写 mlflow 桶

        # 3) request_release 任务 → release-controller（真实打包/签名/门禁子进程/同步仓库/加载 ONNX/warmup）
        rec = Reconciler(Deps(
            store=ReleaseStore(api.state.engine), specs=TaskSpecRepository(api.state.engine, ROOT / "tasks").get,
            builder=ArtifactBuilder(tmp_path / "artifacts", HmacSigner("k"), store=api.state.store),
            gates=SubprocessGateRunner(taskspec_dir=str(ROOT / "tasks")), server=LocalOnnxModelServer(str(repo)),
            sync=LocalRepoSync(repo), routes=RouteWriter(api.state.redis), sli=StaticSli(),
            config=ControllerConfig(owner="e2e", warmup_n=20, guardrail_interval_s=0)))
        ctrl = TestClient(create_controller(s, reconciler=rec, run_loop=False))
        rel = T.request_release(conf, run_id, train_out, export_out, controller_url="http://testserver",
                                token=s.internal_token, client=ctrl)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            rec.run_until_idle()
            state = rec.d.store.get(rel["release_id"])["state"]
            if state not in ("REQUESTED", "PACKAGING", "PACKAGED", "GATING", "GATED", "LOADING", "LOADED", "WARMING"):
                break
            time.sleep(0.2)
        row = rec.d.store.get(rel["release_id"])
        assert row["state"] == "SUCCEEDED", (row["error_code"], row["error_detail"])
        version = row["models"][0]["triton_version"]
        assert (repo / "pathology_vit" / str(version) / "model.onnx").exists()   # 版本目录同步进仓库
        T.update_training_job(run_id, "succeeded", s.pg_dsn)                      # DAG on_success_callback

        # 4) 线上推理使用刚训练出的模型
        api.state.routes.refresh("pathology-classification")
        correct = 0
        for i, cls in enumerate(CLASSES):
            img = Image.open(tmp_path / "raw" / f"{cls}-{40 + i:03d}.png")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            r = api.infer(buf.getvalue(), task=TASK, headers={"X-No-Cache": "true"})
            assert r.status_code == 200, r.text
            assert r.headers["X-Model-Version"] == "1.0.0"
            correct += r.json()["results"][0]["label"] == cls
        assert correct >= 3

        # 5) 血缘与状态（FR-DATA-11/12）
        lineage = api.client.get("/v1/datasets/path-v1/lineage", headers=api.token()).json()
        assert [x["release_id"] for x in lineage["releases"]] == [rel["release_id"]]
        assert api.client.get(f"/v1/training-jobs/{run_id}", headers=api.token()).json()["status"] == "succeeded"
        gates = next(st for st in rec.d.store.steps(rel["release_id"]) if st["step"] == "GATE_REPORT")
        assert set(gates["output"]["reports"]) == {"G1_export", "G2_runtime", "G3_perf", "G4_quality",
                                                   "G5_classification"}
    finally:
        api.close()

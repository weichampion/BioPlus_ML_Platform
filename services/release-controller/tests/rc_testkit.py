from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from biopulse_core.config import Settings
from biopulse_core.db import make_engine
from biopulse_core.redisx import make_redis
from biopulse_core.routing import RouteWriter
from biopulse_tasks.repo import TaskSpecRepository
from release_controller.artifact import ArtifactBuilder, HmacSigner
from release_controller.gates import FileGateRunner, read_reports
from release_controller.guardrail import StaticSli
from release_controller.machine import ControllerConfig, Deps, Reconciler
from release_controller.model_server import FakeModelServer
from release_controller.store import ReleaseStore
from release_controller.sync import NoopSync

ROOT = Path(__file__).resolve().parents[3]


class AutoGateRunner(FileGateRunner):
    """测试替身：submit 时按预设结果写出绑定 manifest 的报告。"""

    def __init__(self) -> None:
        self.fail_layers: set[str] = set()
        self.bind_override: str | None = None

    def submit(self, rel, art_root, required):
        gdir = art_root / "gates"
        gdir.mkdir(parents=True, exist_ok=True)
        for layer in required:
            (gdir / f"{layer}.json").write_text(json.dumps({
                "layer": layer, "passed": layer not in self.fail_layers,
                "artifact_manifest_sha256": self.bind_override or rel["manifest_sha256"]}), encoding="utf-8")
        return {"mode": "test"}


def make_source(tmp: Path, stages: list[str], trt_arches: tuple[str, ...] = ()) -> Path:
    src = tmp / f"src-{uuid.uuid4().hex[:6]}"
    for st in stages:
        d = src / st
        d.mkdir(parents=True)
        (d / "model.onnx").write_bytes(f"onnx-{st}-{uuid.uuid4()}".encode())
        for arch in trt_arches:
            (d / "arch" / arch).mkdir(parents=True)
            (d / "arch" / arch / "model_fp16.plan").write_bytes(b"plan")
    (src / "preprocess.yaml").write_text("size: [384, 384]\n", encoding="utf-8")
    (src / "resources.yaml").write_text("gpu_mem_mb: {detector: 1400, encoder: 2100, decoder: 3200}\n",
        encoding="utf-8")
    return src


@pytest.fixture()
def env(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/rc.db", create_schema=True)
    redis_client = make_redis(f"fakeredis://rc-{uuid.uuid4().hex}")
    specs = TaskSpecRepository(engine, ROOT / "tasks")
    server = FakeModelServer()
    gates = AutoGateRunner()
    sli = StaticSli()
    deps = Deps(store=ReleaseStore(engine), specs=specs.get,
                builder=ArtifactBuilder(tmp_path / "artifacts", HmacSigner("k")), gates=gates, server=server,
                sync=NoopSync(), routes=RouteWriter(redis_client), sli=sli,
                config=ControllerConfig(owner="test", warmup_n=5, require_warmup_samples=False,
                                        guardrail_interval_s=0))
    rec = Reconciler(deps)

    class Env:
        pass

    e = Env()
    e.engine, e.redis, e.specs, e.server, e.gates, e.sli, e.rec, e.tmp = (
        engine, redis_client, specs, server, gates, sli, rec, tmp_path)
    e.store = deps.store
    e.read_reports = read_reports
    e.settings = Settings(pg_dsn=f"sqlite:///{tmp_path}/rc.db", internal_token="tok")
    return e


def create(env, run_id: str, task: str = "ocsr", version: str = "1.0.0", **kw) -> dict:
    spec = env.specs.get(task)
    stages = [spec.runtime.stage_of(n) for n in spec.runtime.triton_models]
    src = kw.pop("source", None) or make_source(env.tmp, stages)
    values = dict(
        release_id=f"rel-{run_id}", task_name=spec.name, task_type=spec.task_type.value, model=spec.model_key,
        semantic_version=version, training_run_id=run_id, mlflow_run_id="mlf-1", dataset_version="ds-1",
        git_sha="abc1234", source_uri=str(src), runtime=kw.pop("runtime", "onnx"),
        models=[{"stage": spec.runtime.stage_of(n), "triton_name": n,
                 "triton_version": env.store.allocate_triton_version(n)} for n in spec.runtime.triton_models],
        canary_weight=0, dry_run=kw.pop("dry_run", False), auto_promote=kw.pop("auto_promote", False))
    values.update(kw)
    row, _ = env.store.create(values, "tester")
    return row

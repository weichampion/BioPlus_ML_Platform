#!/usr/bin/env python3
"""真实数据案例：CIFAR-10（60k）→ SparkEngine 数据集 → ResNet18 训练 → 门禁 → 发布 → 在线推理/压测。

与生产的差异只在适配器：SparkEngine 用 `local[8]`、发布控制器与 API 在同一进程/本机、
ONNX Runtime 代替 Triton。阶段代码、训练 CLI、门禁、状态机、路由、缓存、限流全部是生产代码。

前置：
    python scripts/import_cifar10.py --train ... --test ... --out /data/biopulse/raw/cifar10
环境（示例）：
    export PG_DSN=sqlite:////data/biopulse/real-case/cifar10/db.sqlite
    export OBJECT_STORE=local OBJECT_STORE_ROOT=/data/biopulse/real-case/cifar10/objects
    export TASKSPEC_DIR=./tasks ARTIFACT_ROOT=/data/biopulse/real-case/cifar10/runs
    export PYTHONPATH=packages/biopulse-core/src:...:pipelines/src

用法：
    python scripts/run_real_case.py --dataset-version cifar10-v1 --run-id cifar10-run-1 \
        --workdir /data/biopulse/real-case/cifar10 --build-sources /data/biopulse/raw/cifar10/sources.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from biopulse_core.config import Settings
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.db import make_engine
from biopulse_core.routing import RouteWriter
from biopulse_core.storage import make_object_store
from biopulse_ml import cli as ml_cli
from biopulse_ml.data import open_dataset
from biopulse_pipelines import airflow_tasks as T
from biopulse_pipelines.dataset import cli as ds_cli
from biopulse_tasks.repo import TaskSpecRepository
from ocsr_api.app import create_app as create_api
from ocsr_api.auth import issue_dev_token
from ocsr_api.backend import OnnxLocalBackend
from ocsr_api.state import build_state
from release_controller.app import create_app as create_controller
from release_controller.artifact import ArtifactBuilder, HmacSigner
from release_controller.gates import SubprocessGateRunner
from release_controller.guardrail import StaticSli
from release_controller.machine import ControllerConfig, Deps, Reconciler, to_ref
from release_controller.model_server import LocalOnnxModelServer
from release_controller.store import ReleaseStore
from release_controller.sync import LocalRepoSync

ROOT = Path(__file__).resolve().parents[1]
TASK = "cifar10-classification"
TASK_TYPE = "image_classification"


REPORT: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "phases": []}


def emit(obj: dict) -> None:
    REPORT["phases"].append(obj)
    print(json.dumps(obj, ensure_ascii=False, default=str), flush=True)


def run_cli(argv: list[str], settings: Settings) -> dict:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = ml_cli.main(argv, settings)
    lines = [x for x in buf.getvalue().strip().splitlines() if x.strip()]
    out = json.loads(lines[-1]) if lines else {}
    if code != 0:
        raise RuntimeError(f"CLI {argv[0]} failed ({code}): {out}")
    return out


def wait_release(rec: Reconciler, release_id: str, timeout_s: float = 900.0) -> dict:
    active = {"REQUESTED", "PACKAGING", "PACKAGED", "GATING", "GATED", "LOADING", "LOADED", "WARMING"}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rec.run_until_idle(max_ticks=500)
        row = rec.d.store.get(release_id)
        if row["state"] not in active:
            return row
        time.sleep(0.5)
    raise TimeoutError(f"release {release_id} did not finish; last={rec.d.store.get(release_id)['state']}")


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    s = sorted(values)
    def p(q: float) -> float:
        return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]
    return {"n": len(s), "p50_ms": round(p(0.50), 2), "p95_ms": round(p(0.95), 2),
            "p99_ms": round(p(0.99), 2), "max_ms": round(max(s), 2), "mean_ms": round(statistics.fmean(s), 2)}


def start_uvicorn(app, port: int):
    import uvicorn  # noqa: PLC0415

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, name="real-case-api", daemon=True)
    thread.start()
    return server, thread


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-version", default="cifar10-v1")
    ap.add_argument("--run-id", default=f"cifar10-run-{int(time.time())}")
    ap.add_argument("--config", default=str(ROOT / "configs/cifar10-resnet18.yaml"))
    ap.add_argument("--workdir", default="/data/biopulse/real-case/cifar10")
    ap.add_argument("--semantic-version", default="1.0.0")
    ap.add_argument("--release-run-id", default=None, help="发布幂等键；默认等于 --run-id")
    ap.add_argument("--build-sources", default="/data/biopulse/raw/cifar10/sources.jsonl")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--accuracy-samples", type=int, default=300)
    ap.add_argument("--load-requests", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--port", type=int, default=18092)
    args = ap.parse_args()

    work = Path(args.workdir)
    repo = work / "model_repository"
    work.mkdir(parents=True, exist_ok=True)
    if not (repo / "cifar10_resnet18/config.pbtxt").exists():
        shutil.copytree(ROOT / "deploy/triton/model_repository", repo, dirs_exist_ok=True)

    settings = Settings.from_env("real-case")
    settings.assert_safe()
    os.environ.setdefault("ARTIFACT_ROOT", str(work / "runs"))
    os.environ.setdefault("INFERENCE_BACKEND", "onnx-local")
    os.environ.setdefault("MODEL_REPOSITORY", str(repo))
    emit({"phase": "settings", "pg_dsn": settings.pg_dsn, "object_store": settings.object_store,
          "object_store_root": settings.object_store_root, "artifact_root": os.environ["ARTIFACT_ROOT"]})

    # 1) 数据集（Spark local[8]，与生产同一套阶段代码）
    if not args.skip_build:
        ds_args = ds_cli.parse(["--task", TASK, "--version", args.dataset_version, "--sources", args.build_sources,
                                "--engine", "spark", "--spark-master", "local[8]", "--partitions", "16",
                                "--min-side-px", "32", "--min-laplacian-var", "0",
                                "--min-per-split", "1000", "--min-per-class", "200", "--shard-size", "1000"])
        t0 = time.perf_counter()
        code, built = ds_cli.run(ds_args, settings)
        if code != 0:
            emit({"phase": "dataset", "passed": False, "detail": built})
            return 1
        emit({"phase": "dataset", "passed": True, "seconds": round(time.perf_counter() - t0, 2),
              "version": built["version"], "counts": built["counts"], "manifest_sha256": built["manifest_sha256"]})
    assert T.verify_dataset(TASK_TYPE, args.dataset_version, settings.pg_dsn)

    # 2) 训练 / 评估 / 导出（与 train_to_serve DAG 调用同一 CLI）
    base = ["--task", TASK, "--dataset-version", args.dataset_version]
    if not args.skip_train:
        emit({"phase": "train_start", "run_id": args.run_id})
        t0 = time.perf_counter()
        train_out = run_cli(["train", *base, "--run-id", args.run_id, "--config", args.config,
                             "--gpu", "none", "--no-signals"], settings)
        emit({"phase": "train", "seconds": round(time.perf_counter() - t0, 2), **train_out})
    else:
        train_out = {"training_run_id": args.run_id, "mlflow_run_id": f"local-{args.run_id}"}

    eval_out = run_cli(["evaluate", *base, "--run-id", args.run_id], settings)
    emit({"phase": "evaluate", **eval_out})
    export_out = run_cli(["export", *base, "--run-id", args.run_id, "--upload"], settings)
    emit({"phase": "export", **export_out})

    # 3) 发布（真实状态机 + 子进程门禁 + 本地仓库同步 + 模型加载/预热）
    engine = make_engine(settings.pg_dsn)
    redis_client = __import__("biopulse_core.redisx", fromlist=["make_redis"]).make_redis(settings.redis_url)
    rec = Reconciler(Deps(
        store=ReleaseStore(engine), specs=TaskSpecRepository(engine, settings.taskspec_dir).get,
        builder=ArtifactBuilder(work / "artifacts", HmacSigner("real-case-key"), store=make_object_store(settings)),
        gates=SubprocessGateRunner(taskspec_dir=settings.taskspec_dir),
        server=LocalOnnxModelServer(str(repo)), sync=LocalRepoSync(repo),
        routes=RouteWriter(redis_client), sli=StaticSli(),
        config=ControllerConfig(owner="real-case", warmup_n=30, guardrail_interval_s=0)))
    ctrl = create_controller(settings, reconciler=rec, run_loop=False)
    from fastapi.testclient import TestClient  # noqa: PLC0415
    ctrl_client = TestClient(ctrl)
    ctrl_client.__enter__()
    try:
        conf = T.training_conf({"task": TASK, "dataset_version": args.dataset_version, "config_uri": args.config,
                                "semantic_version": args.semantic_version, "git_sha": "real-case"})
        t0 = time.perf_counter()
        release_run_id = args.release_run_id or args.run_id
        rel = T.request_release(conf, release_run_id, train_out, export_out, controller_url="http://testserver",
                                token=settings.internal_token, client=ctrl_client)
        row = wait_release(rec, rel["release_id"])
        if row["state"] != "SUCCEEDED":
            emit({"phase": "release", "passed": False, "state": row["state"],
                  "error": [row.get("error_code"), row.get("error_detail")]})
            return 1
        # 幂等重放（同一 training_run_id）不会重新写路由；换了一个空 Redis 时在这里恢复 stable 路由。
        if rec.d.routes.get(row["model"]) is None:
            cfg = rec.d.routes.init_stable(row["model"], to_ref(row))
            rec.d.store.save_route_copy(row["model"], cfg.generation, cfg.to_dict())
            emit({"phase": "route_restored", "model": row["model"], "generation": cfg.generation})
        emit({"phase": "release", "passed": True, "seconds": round(time.perf_counter() - t0, 2),
              "release_id": row["release_id"], "version": row["models"][0]["triton_version"]})
    finally:
        ctrl_client.__exit__(None, None, None)

    # 4) 在线 API（真实 HTTP/uvicorn）+ 真实模型推理
    store = make_object_store(settings)
    # 真实压测需要高于默认的开发配额；写入租户配额（默认 20 rps 会按设计返回 429）。
    from biopulse_core.schema import quotas  # noqa: PLC0415
    from sqlalchemy import insert, select  # noqa: PLC0415
    with engine.begin() as conn:
        if conn.execute(select(quotas.c.tenant_id).where(quotas.c.tenant_id == "acme")).first() is None:
            conn.execute(insert(quotas).values(tenant_id="acme", interactive_rps=2000, interactive_burst=2000,
                                               batch_rps=2000, daily_pages=100000))
    api_state = build_state(settings, backend=OnnxLocalBackend(str(repo)), engine=engine,
                            redis_client=redis_client, start_background=True)
    app = create_api(settings, state=api_state)
    server, thread = start_uvicorn(app, args.port)
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if httpx.get(base_url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        token = issue_dev_token(settings.auth_dev_secret, "real-case-user", "acme",
                                ["viewer", "annotator", "ml-engineer", "admin", "sre"])
        headers = {"Authorization": f"Bearer {token}"}
        ds = open_dataset(DatasetCatalog(engine), store, TASK_TYPE, args.dataset_version)
        samples = list(ds.samples("test"))

        # 准确性：真实 test split 上抽样
        acc_samples = samples[: args.accuracy_samples]
        correct = errors = 0
        lat = []
        statuses: dict[int, int] = {}
        first_error = None
        with httpx.Client(base_url=base_url, timeout=30) as client:
            for _item_id, data, meta in acc_samples:
                t0 = time.perf_counter()
                r = client.post(f"/v1/tasks/{TASK}/infer", files={"image": ("x.png", data, "image/png")},
                                headers={**headers, "X-No-Cache": "true"})
                lat.append((time.perf_counter() - t0) * 1000)
                statuses[r.status_code] = statuses.get(r.status_code, 0) + 1
                if r.status_code != 200:
                    errors += 1
                    first_error = first_error or r.text[:300]
                    continue
                if r.json()["results"][0]["label"] == meta["label"]["label"]:
                    correct += 1
            acc = correct / max(len(acc_samples), 1)
            emit({"phase": "inference_accuracy", "n": len(acc_samples), "accuracy": round(acc, 4),
                  "errors": errors, "statuses": statuses, "first_error": first_error, "latency": percentiles(lat)})

            # 缓存：同一图第二次应命中
            _, first_bytes, _ = samples[0]
            r1 = client.post(f"/v1/tasks/{TASK}/infer", files={"image": ("x.png", first_bytes, "image/png")},
                             headers=headers)
            r2 = client.post(f"/v1/tasks/{TASK}/infer", files={"image": ("x.png", first_bytes, "image/png")},
                             headers=headers)
            emit({"phase": "cache", "first": r1.headers.get("X-Cache"), "second": r2.headers.get("X-Cache"),
                  "version": r2.headers.get("X-Model-Version")})

            # 压测：并发请求真实模型（no-cache），检查错误率/P99
            pool = [(samples[i % min(len(samples), 64)][1]) for i in range(max(args.load_requests, 1))]
            t0 = time.perf_counter()

            def one(data: bytes):
                s = time.perf_counter()
                rr = client.post(f"/v1/tasks/{TASK}/infer", files={"image": ("x.png", data, "image/png")},
                                 headers={**headers, "X-No-Cache": "true"})
                return rr.status_code, (time.perf_counter() - s) * 1000

            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                results = list(ex.map(one, pool))
            wall = time.perf_counter() - t0
            ok_lat = [ms for status, ms in results if status == 200]
            bad = [status for status, _ in results if status != 200]
            emit({"phase": "load_test", "requests": len(pool), "concurrency": args.concurrency,
                  "seconds": round(wall, 2), "rps": round(len(pool) / wall, 2),
                  "error_rate": round(len(bad) / len(pool), 4), "errors": sorted(set(bad))[:10],
                  "latency": percentiles(ok_lat)})
            emit({"phase": "done", "accuracy": round(acc, 4), "release": row["release_id"],
                  "model_version": row["models"][0]["triton_version"]})
            REPORT["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            (work / "real_case_report.json").write_text(json.dumps(REPORT, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
            emit({"phase": "report", "path": str(work / "real_case_report.json")})
            return 0
    finally:
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == "__main__":
    sys.exit(main())

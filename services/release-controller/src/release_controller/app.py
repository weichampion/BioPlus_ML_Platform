"""release-controller HTTP API + 对账循环（SPEC §6.3）。

部署：单副本 + DB 租约（FR-REL-02）；对外只暴露给 ocsr-api（代理 ML/SRE 请求）与 Airflow 回调，
以 `X-Internal-Token` 认证，`X-Actor` 记录操作人写审计（FR-WEB-06）。
"""

from __future__ import annotations

import logging
import os
import socket
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from biopulse_core.config import Settings
from biopulse_core.db import make_engine
from biopulse_core.events import TOPIC_RELEASE, make_event_bus
from biopulse_core.ids import new_id
from biopulse_core.logjson import setup_logging
from biopulse_core.redisx import make_redis
from biopulse_core.routing import RouteWriter
from biopulse_core.storage import make_object_store
from biopulse_tasks.repo import TaskSpecRepository
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from . import guardrail
from .artifact import ArtifactBuilder, make_signer
from .gates import FileGateRunner, SubprocessGateRunner
from .machine import ControllerConfig, Deps, Reconciler, ReleaseConflict
from .model_server import FakeModelServer, LocalOnnxModelServer, TritonHttpAdmin
from .store import ReleaseStore
from .sync import LocalRepoSync, NoopSync

log = logging.getLogger("release-controller")


class CreateRelease(BaseModel):
    training_run_id: str = Field(min_length=1, max_length=200)
    task: str = Field(description="TaskSpec 名称")
    semantic_version: str = Field(pattern=r"^\d+\.\d+\.\d+([-+][0-9A-Za-z.-]+)?$")
    mlflow_run_id: str
    dataset_version: str
    git_sha: str
    image_digest: str = ""
    source_uri: str = Field(description="导出产物目录（Builder 输入）")
    runtime: Literal["onnx", "trt"] | None = None
    canary_weight: int | None = Field(default=None, ge=1, le=100)
    dry_run: bool = False
    auto_promote: bool | None = None


class WeightBody(BaseModel):
    weight: int = Field(ge=0, le=100)


class RollbackBody(BaseModel):
    reason: str = ""


def build_reconciler(settings: Settings, *, server=None, sync=None, gates=None, sli=None, engine=None,
                     config: ControllerConfig | None = None) -> tuple[Reconciler, TaskSpecRepository]:
    engine = engine or make_engine(settings.pg_dsn, create_schema=True)
    redis_client = make_redis(settings.redis_url)
    specs = TaskSpecRepository(engine, settings.taskspec_dir)
    work = Path(os.environ.get("ARTIFACT_DIR", "./.data/artifacts"))
    store = make_object_store(settings) if os.environ.get("ARTIFACT_UPLOAD", "1") == "1" else None
    builder = ArtifactBuilder(work, make_signer(), store=store, bucket=settings.model_bucket_uri)
    if server is None:
        kind = os.environ.get("MODEL_SERVER", "fake" if settings.mock_inference else "triton")
        if kind == "onnx-local":
            server = LocalOnnxModelServer(os.environ.get("MODEL_REPOSITORY", "./.data/model_repository"))
        elif kind == "fake":
            server = FakeModelServer()
        else:
            server = TritonHttpAdmin(os.environ.get("TRITON_ADMIN_URL", "http://triton:8000"))
    if sync is None:
        repo = os.environ.get("MODEL_REPOSITORY")
        sync = LocalRepoSync(repo, os.environ.get("TRITON_TARGET_ARCH", "sm_75")) if repo else NoopSync()
    if gates is None:
        gates = SubprocessGateRunner(os.environ.get("GATE_GOLDEN"), settings.taskspec_dir) \
            if os.environ.get("GATE_RUNNER", "file") == "subprocess" else FileGateRunner()
    if sli is None:
        prom = os.environ.get("PROM_URL")
        sli = guardrail.PrometheusSli(prom) if prom else guardrail.StaticSli()
    bus = make_event_bus(settings.event_bus, redis_client=redis_client, kafka_bootstrap=settings.kafka_bootstrap)
    cfg = config or ControllerConfig(
        owner=os.environ.get("CONTROLLER_ID", socket.gethostname()),
        require_warmup_samples=not settings.mock_inference,
        warmup_n=int(os.environ.get("WARMUP_N", "200")),
        guardrail_interval_s=float(os.environ.get("GUARDRAIL_INTERVAL_S", "30")),
        global_dry_run=settings.release_dry_run,
    )
    deps = Deps(store=ReleaseStore(engine), specs=specs.get, builder=builder, gates=gates, server=server,
                sync=sync, routes=RouteWriter(redis_client), sli=sli,
                publish=lambda key, payload: bus.publish(TOPIC_RELEASE, key, payload), config=cfg)
    return Reconciler(deps), specs


def serialize(rel: dict, store: ReleaseStore | None = None, detail: bool = False) -> dict:
    out = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in rel.items()
           if k not in ("locked_by", "locked_until")}
    out["error"] = {"code": rel["error_code"], "detail": rel["error_detail"]} if rel.get("error_code") else None
    if detail and store is not None:
        def iso(d):
            return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in d.items()}
        out["steps"] = [iso(s) for s in store.steps(rel["release_id"])]
        out["events"] = [iso(e) for e in store.events(rel["release_id"])]
    return out


def create_app(settings: Settings | None = None, reconciler: Reconciler | None = None,
               specs: TaskSpecRepository | None = None, run_loop: bool = True) -> FastAPI:
    settings = settings or Settings.from_env("release-controller")
    settings.assert_safe()
    if reconciler is None:
        reconciler, specs = build_reconciler(settings)
    store = reconciler.d.store
    get_spec = specs.get if specs is not None else reconciler.d.specs
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            try:
                worked = reconciler.tick()
            except Exception:  # noqa: BLE001
                log.exception("reconcile tick failed")
                worked = False
            stop.wait(0.2 if worked else 1.0)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        t = None
        if run_loop:
            t = threading.Thread(target=loop, name="reconciler", daemon=True)
            t.start()
        yield
        stop.set()
        if t:
            t.join(timeout=5)

    app = FastAPI(title="BioPulse Release Controller", version="0.1.0", lifespan=lifespan)

    def auth(x_internal_token: str = Header(default=""), x_actor: str = Header(default="unknown")) -> str:
        if x_internal_token != settings.internal_token:
            raise HTTPException(401, "invalid internal token")
        return x_actor

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "owner": reconciler.cfg.owner}

    @app.get("/readyz")
    def readyz():
        try:
            store.list(limit=1)
            reconciler.d.routes.redis.ping()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"dependency not ready: {exc.__class__.__name__}") from exc
        return {"ok": True}

    @app.get("/metrics")
    def prom_metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/releases", status_code=201)
    def create_release(body: CreateRelease, response: Response, actor: str = Depends(auth)):
        existing = store.find_by_run(body.training_run_id)
        if existing:                                          # FR-REL-12 / AC-REL-06
            response.status_code = 200
            return serialize(existing)
        try:
            spec = get_spec(body.task)
        except KeyError as exc:
            raise HTTPException(422, f"unknown task {body.task}") from exc
        models = [{"stage": spec.runtime.stage_of(n), "triton_name": n,
                   "triton_version": store.allocate_triton_version(n)} for n in spec.runtime.triton_models]
        values = dict(
            release_id=new_id("rel"), task_name=spec.name, task_type=spec.task_type.value, model=spec.model_key,
            semantic_version=body.semantic_version, training_run_id=body.training_run_id,
            mlflow_run_id=body.mlflow_run_id, dataset_version=body.dataset_version, git_sha=body.git_sha,
            image_digest=body.image_digest, source_uri=body.source_uri,
            runtime=body.runtime or spec.runtime.runtime_kind(), models=models,
            canary_weight=body.canary_weight or 0, dry_run=body.dry_run,
            auto_promote=spec.release.auto_promote if body.auto_promote is None else body.auto_promote,
            requested_by=actor)
        row, created = store.create(values, actor)
        if not created:
            response.status_code = 200
        return serialize(row)

    @app.get("/v1/releases")
    def list_releases(model: str | None = None, state: str | None = None,
                      limit: int = Query(20, ge=1, le=100), cursor: str | None = None, _: str = Depends(auth)):
        rows = store.list(model=model, state=state, limit=limit, cursor=cursor)
        return {"items": [serialize(r) for r in rows],
                "next_cursor": rows[-1]["release_id"] if len(rows) == limit else None}

    @app.get("/v1/releases/{release_id}")
    def get_release(release_id: str, _: str = Depends(auth)):
        try:
            return serialize(store.get(release_id), store, detail=True)
        except KeyError as exc:
            raise HTTPException(404, "release not found") from exc

    def _manual(fn, release_id: str, *args):
        try:
            return serialize(fn(release_id, *args), store, detail=True)
        except KeyError as exc:
            raise HTTPException(404, "release not found") from exc
        except (ReleaseConflict, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/v1/releases/{release_id}/weight")
    def set_weight(release_id: str, body: WeightBody, actor: str = Depends(auth)):
        return _manual(reconciler.set_weight, release_id, body.weight, actor)

    @app.post("/v1/releases/{release_id}/promote")
    def promote(release_id: str, actor: str = Depends(auth)):
        return _manual(reconciler.promote, release_id, actor)

    @app.post("/v1/releases/{release_id}/rollback")
    def rollback(release_id: str, body: RollbackBody | None = None, actor: str = Depends(auth)):
        return _manual(reconciler.rollback, release_id, actor, (body.reason if body else ""))

    @app.get("/v1/routes/{model}")
    def get_route(model: str, _: str = Depends(auth)):
        cfg = reconciler.d.routes.get(model)
        if cfg is None:
            raise HTTPException(404, "no route")
        return cfg.to_dict()

    return app


def main() -> None:  # pragma: no cover
    import uvicorn

    setup_logging("release-controller")
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", "8090")))  # noqa: S104


if __name__ == "__main__":  # pragma: no cover
    main()

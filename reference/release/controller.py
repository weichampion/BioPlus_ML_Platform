"""
controller.py —— 训练完成 → 在线推理的发布控制器（骨架）

职责（docs/03 §9）：
  - 持久化 release 状态机；
  - 每个 step 幂等、可重入、可补偿；
  - 调 Builder / Gate / Triton / Route，失败时不动线上；
  - 崩溃后由租约过期触发另一个 worker 接管。

运行：
  export PG_DSN=postgresql://...
  export REDIS_URL=redis://redis.bp-online:6379/0
  export TRITON_URL=http://triton-ocsr.bp-online:8000
  uvicorn controller:app --host 0.0.0.0 --port 8080

说明：这是可运行的骨架，不是生产成品。标注 TODO 的地方需要接真实实现。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
import redis
from fastapi import FastAPI, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from artifact import ArtifactBuilder, BuildSpec, load_manifest, assert_report_binds_manifest
from route import ReleaseRef, RouteStore, StageRef
from triton_admin import ModelRef, TritonAdmin, TritonError, check_memory_budget

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("release-controller")

PG_DSN = os.environ["PG_DSN"]
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis.bp-online:6379/0")
TRITON_URL = os.environ.get("TRITON_URL", "http://triton-ocsr.bp-online:8000")
ARTIFACT_DIR = Path(os.environ.get("ARTIFACT_DIR", "/artifacts"))
BUCKET_URI = os.environ.get("MODEL_BUCKET_URI", "s3://biopulse/models/releases")
CONTROLLER_ID = os.environ.get("CONTROLLER_ID", os.uname().nodename)
DRY_RUN = os.environ.get("RELEASE_DRY_RUN", "0") == "1"
SKIP_GATES = os.environ.get("RELEASE_SKIP_GATES", "0") == "1"

TTL_SECONDS = 60
STEP_TIMEOUT = 300


# --------------------------------------------------------------------------
# DB
# --------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS releases (
  release_id          TEXT PRIMARY KEY,
  model               TEXT NOT NULL,
  semantic_version    TEXT NOT NULL,
  training_run_id     TEXT NOT NULL UNIQUE,
  mlflow_run_id       TEXT NOT NULL,
  dataset_version     TEXT NOT NULL,
  dataset_snapshot    BIGINT NOT NULL DEFAULT 0,
  git_sha             TEXT NOT NULL,
  image_digest        TEXT NOT NULL DEFAULT '',
  source_dir          TEXT NOT NULL,
  engine_dir          TEXT,
  triton_versions     JSONB NOT NULL,
  models              JSONB NOT NULL,
  artifact_uri        TEXT,
  manifest_sha256     TEXT,
  state               TEXT NOT NULL,
  canary_weight       INT NOT NULL DEFAULT 5,
  previous_release_id TEXT,
  error_code          TEXT,
  error_detail        TEXT,
  attempt             INT NOT NULL DEFAULT 0,
  locked_by           TEXT,
  locked_until        TIMESTAMPTZ,
  created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS release_steps (
  release_id  TEXT NOT NULL,
  step        TEXT NOT NULL,
  status      TEXT NOT NULL,
  attempt     INT NOT NULL DEFAULT 0,
  output      JSONB,
  error       TEXT,
  started_at  TIMESTAMPTZ,
  finished_at TIMESTAMPTZ,
  PRIMARY KEY (release_id, step)
);

CREATE TABLE IF NOT EXISTS release_events (
  id         BIGSERIAL PRIMARY KEY,
  release_id TEXT NOT NULL,
  event      TEXT NOT NULL,
  payload    JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def db():
    return psycopg.connect(PG_DSN, row_factory=dict_row, autocommit=False)


class Store:
    def init(self) -> None:
        with db() as conn, conn.transaction():
            conn.execute(SCHEMA)

    def create(self, req: "CreateRelease", previous_release_id: str | None) -> dict:
        models = {
            stage: {"name": f"ocsr_{stage}", "version": int(ver)}
            for stage, ver in req.triton_versions.items()
        }
        with db() as conn, conn.transaction():
            row = conn.execute(
                """INSERT INTO releases
                   (release_id, model, semantic_version, training_run_id, mlflow_run_id,
                    dataset_version, dataset_snapshot, git_sha, image_digest, source_dir,
                    engine_dir, triton_versions, models, state, canary_weight, previous_release_id)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'REQUESTED',%s,%s)
                   ON CONFLICT (training_run_id) DO NOTHING
                   RETURNING *""",
                (
                    f"rel-{req.training_run_id}", req.model, req.semantic_version,
                    req.training_run_id, req.mlflow_run_id, req.dataset_version,
                    req.dataset_snapshot, req.git_sha, req.image_digest, str(req.source_dir),
                    str(req.engine_dir) if req.engine_dir else None,
                    Jsonb(req.triton_versions), Jsonb(models), req.canary_weight,
                    previous_release_id,
                ),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM releases WHERE training_run_id=%s", (req.training_run_id,)
                ).fetchone()
            conn.execute(
                "INSERT INTO release_events (release_id, event, payload) VALUES (%s,'created',%s)",
                (row["release_id"], Jsonb({"state": row["state"]})),
            )
        return row

    def get(self, release_id: str) -> dict:
        with db() as conn:
            row = conn.execute("SELECT * FROM releases WHERE release_id=%s", (release_id,)).fetchone()
        if not row:
            raise KeyError(release_id)
        return row

    def claim(self) -> dict | None:
        with db() as conn, conn.transaction():
            return conn.execute(
                """UPDATE releases
                   SET locked_by=%s, locked_until=now() + (%s || ' seconds')::interval,
                       updated_at=now()
                   WHERE release_id = (
                     SELECT release_id FROM releases
                     WHERE state IN ('REQUESTED','PACKAGING','PACKAGED','GATING','GATED',
                                     'LOADING','LOADED','WARMING','PROMOTING','ROLLING_BACK')
                       AND (locked_until IS NULL OR locked_until < now())
                     ORDER BY created_at
                     FOR UPDATE SKIP LOCKED
                     LIMIT 1
                   )
                   RETURNING *""",
                (CONTROLLER_ID, TTL_SECONDS),
            ).fetchone()

    def unlock(self, release_id: str) -> None:
        with db() as conn, conn.transaction():
            conn.execute(
                "UPDATE releases SET locked_by=NULL, locked_until=NULL WHERE release_id=%s",
                (release_id,),
            )

    def transition(self, release_id: str, from_state: str, to_state: str, **fields) -> bool:
        sets = ", ".join(f"{k}=%s" for k in fields)
        sql = f"""UPDATE releases SET state=%s, updated_at=now(){',' + sets if sets else ''}
                  WHERE release_id=%s AND state=%s"""
        with db() as conn, conn.transaction():
            cur = conn.execute(sql, (to_state, *fields.values(), release_id, from_state))
            return cur.rowcount == 1

    def fail(self, release_id: str, code: str, detail: str) -> None:
        with db() as conn, conn.transaction():
            conn.execute(
                """UPDATE releases SET state='FAILED', error_code=%s, error_detail=%s,
                   updated_at=now(), locked_by=NULL, locked_until=NULL WHERE release_id=%s""",
                (code, detail[:2000], release_id),
            )

    def step_done(self, release_id: str, step: str) -> bool:
        with db() as conn:
            row = conn.execute(
                "SELECT status FROM release_steps WHERE release_id=%s AND step=%s",
                (release_id, step),
            ).fetchone()
        return bool(row and row["status"] == "SUCCEEDED")

    def mark_step(self, release_id: str, step: str, status: str, output: dict | None = None,
                  error: str | None = None) -> None:
        with db() as conn, conn.transaction():
            conn.execute(
                """INSERT INTO release_steps (release_id, step, status, output, error, started_at, finished_at)
                   VALUES (%s,%s,%s,%s,%s,now(),CASE WHEN %s='RUNNING' THEN NULL ELSE now() END)
                   ON CONFLICT (release_id, step) DO UPDATE
                   SET status=EXCLUDED.status, output=EXCLUDED.output, error=EXCLUDED.error,
                       attempt=release_steps.attempt+1,
                       finished_at=EXCLUDED.finished_at""",
                (release_id, step, status, Jsonb(output or {}), error, status),
            )

    def events(self, release_id: str) -> list[dict]:
        with db() as conn:
            return conn.execute(
                "SELECT event, payload, created_at FROM release_events WHERE release_id=%s ORDER BY id",
                (release_id,),
            ).fetchall()


# --------------------------------------------------------------------------
# 服务
# --------------------------------------------------------------------------
class CreateRelease(BaseModel):
    training_run_id: str
    model: str = "ocsr"
    semantic_version: str
    mlflow_run_id: str
    dataset_version: str
    dataset_snapshot: int = 0
    git_sha: str
    image_digest: str = ""
    triton_versions: dict[str, int] = Field(default_factory=dict)
    source_dir: Path
    engine_dir: Path | None = None
    canary_weight: int = 5


class ReleaseService:
    def __init__(self):
        self.store = Store()
        self.builder = ArtifactBuilder(ARTIFACT_DIR, BUCKET_URI)
        self.triton = TritonAdmin(TRITON_URL)
        self.routes = RouteStore(redis.Redis.from_url(REDIS_URL, decode_responses=True))

    # ---------- 路由 ----------
    def _previous(self, model: str) -> str | None:
        try:
            cfg = self.routes.get(model)
            return cfg.stable.release_id if cfg else None
        except Exception:
            return None

    # ---------- 状态机 ----------
    def advance(self, rel: dict) -> None:
        state = rel["state"]
        rid = rel["release_id"]
        log.info("release=%s state=%s attempt=%s", rid, state, rel["attempt"])

        if state == "REQUESTED":
            if not rel["mlflow_run_id"] or not rel["triton_versions"]:
                self.store.fail(rid, "INVALID_REQUEST", "missing mlflow_run_id or triton_versions")
                return
            self.store.transition(rid, state, "PACKAGING")
            return

        if state == "PACKAGING":
            spec = BuildSpec(
                release_id=rid, model=rel["model"], semantic_version=rel["semantic_version"],
                mlflow_run_id=rel["mlflow_run_id"], dataset_version=rel["dataset_version"],
                dataset_snapshot=rel["dataset_snapshot"], git_sha=rel["git_sha"],
                image_digest=rel["image_digest"], triton_versions=rel["triton_versions"],
                source_dir=Path(rel["source_dir"]),
                engine_dir=Path(rel["engine_dir"]) if rel["engine_dir"] else None,
            )
            art = self.builder.package(spec)
            ok, bad = self.builder.verify(art.root)
            if not ok:
                self.store.fail(rid, "ARTIFACT_VERIFY_FAILED", ",".join(bad))
                return
            uri = self.builder.upload(art)
            self.store.transition(rid, state, "PACKAGED",
                                  artifact_uri=uri, manifest_sha256=art.manifest_sha256)
            return

        if state == "PACKAGED":
            # 生产：提交 4 个 Gate Job；这里同步执行/读取报告
            self.store.transition(rid, state, "GATING")
            return

        if state == "GATING":
            root = ARTIFACT_DIR / rid
            gate_dir = root / "gates"
            reports = sorted(gate_dir.glob("*.json")) if gate_dir.exists() else []
            if not reports and not SKIP_GATES:
                # 报告还没出来：保持 GATING，等下一个 reconcile（有 deadline）
                return
            manifest = load_manifest(root)
            ok = True
            for p in reports:
                rep = json.loads(p.read_text())
                try:
                    assert_report_binds_manifest(rep, self.store.get(rid)["manifest_sha256"])
                except ValueError as exc:
                    self.store.fail(rid, "GATE_REPORT_MISMATCH", str(exc))
                    return
                ok = ok and bool(rep.get("passed"))
            if not ok:
                self.store.transition(rid, state, "GATE_FAILED")
                return
            self.store.transition(rid, state, "GATED")
            return

        if state == "GATED":
            if DRY_RUN:
                self.store.transition(rid, state, "LOADED")
                return
            refs = self._refs(rel)
            try:
                total = 22_000
                used = int(os.environ.get("GPU_USED_MB", "11000"))
                required = sum(rel["models"][s].get("mem_mb", 0) for s in rel["models"])
                ok, why = check_memory_budget(required or 6000, used, total)
                if not ok:
                    self.store.fail(rid, "INSUFFICIENT_GPU_MEMORY", why)
                    return
                self.triton.load_group(refs)
            except TritonError as exc:
                self.store.fail(rid, "LOAD_FAILED", str(exc))
                return
            self.store.transition(rid, state, "LOADED")
            return

        if state == "LOADED":
            if DRY_RUN:
                self.store.transition(rid, state, "WARMING")
                return
            refs = self._refs(rel)
            try:
                t0 = time.perf_counter()
                self.triton.infer(
                    next(r for r in refs if r.stage == "encoder"),
                    [{"name": "image", "shape": [1, 3, 384, 384], "datatype": "FP16",
                      "data": [0.0] * (1 * 3 * 384 * 384)}],
                    outputs=["features"],
                )
                elapsed = time.perf_counter() - t0
                if elapsed > 5.0:
                    raise TritonError(f"warmup too slow: {elapsed:.2f}s")
            except Exception as exc:
                self.triton.unload_group(refs)
                self.store.fail(rid, "WARMUP_FAILED", str(exc))
                return
            self.store.transition(rid, state, "WARMING")
            return

        if state == "WARMING":
            if not DRY_RUN:
                cfg = self.routes.get(rel["model"])
                if cfg is None:
                    self.store.fail(rid, "NO_ROUTE", "init stable route first")
                    return
                self.routes.set_canary(rel["model"], self._release_ref(rel), rel["canary_weight"])
            self.store.transition(rid, state, "CANARY")
            return

        if state == "PROMOTING":
            if not DRY_RUN:
                self.routes.promote(rel["model"])
            self.store.transition(rid, state, "SUCCEEDED")
            return

        if state == "ROLLING_BACK":
            if not DRY_RUN:
                prev = None
                if rel["previous_release_id"]:
                    prev_row = self.store.get(rel["previous_release_id"])
                    prev = self._release_ref(prev_row)
                self.routes.rollback(rel["model"], prev)
            self.store.transition(rid, state, "ROLLED_BACK")
            return

        log.warning("no action for state=%s release=%s", state, rid)

    # ---------- helpers ----------
    def _refs(self, rel: dict) -> list[ModelRef]:
        out = []
        for stage in ("detector", "encoder", "decoder"):
            m = rel["models"][stage]
            out.append(ModelRef(stage=stage, triton_name=m["name"], version=int(m["version"])))
        return out

    def _release_ref(self, rel: dict) -> ReleaseRef:
        return ReleaseRef(
            release_id=rel["release_id"],
            models={s: StageRef(name=m["name"], version=int(m["version"]))
                    for s, m in rel["models"].items()},
        )


service = ReleaseService()


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    service.store.init()
    task = asyncio.create_task(reconcile_loop())
    yield
    task.cancel()


app = FastAPI(title="BioPulse Release Controller", version="1.0", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"ok": True, "controller": CONTROLLER_ID}


@app.post("/v1/releases", status_code=201)
def create_release(req: CreateRelease):
    if not req.triton_versions:
        # 从 source_dir/manifest.yaml 读（Builder 已生成时）
        mf = Path(req.source_dir) / "manifest.yaml"
        if not mf.exists():
            raise HTTPException(422, "triton_versions required when manifest is absent")
        req.triton_versions = load_manifest(Path(req.source_dir))["triton_versions"]
    row = service.store.create(req, service._previous(req.model))
    return {"release_id": row["release_id"], "state": row["state"]}


@app.get("/v1/releases/{release_id}")
def get_release(release_id: str):
    try:
        rel = service.store.get(release_id)
    except KeyError:
        raise HTTPException(404, "not found")
    return {
        "release_id": rel["release_id"],
        "state": rel["state"],
        "semantic_version": rel["semantic_version"],
        "artifact_uri": rel["artifact_uri"],
        "manifest_sha256": rel["manifest_sha256"],
        "error": {"code": rel["error_code"], "detail": rel["error_detail"]} if rel["error_code"] else None,
        "events": service.store.events(release_id),
    }


@app.post("/v1/releases/{release_id}/promote")
def promote(release_id: str):
    rel = service.store.get(release_id)
    if rel["state"] != "CANARY":
        raise HTTPException(409, f"state={rel['state']} is not CANARY")
    service.store.transition(release_id, "CANARY", "PROMOTING")
    return {"ok": True}


@app.post("/v1/releases/{release_id}/rollback")
def rollback(release_id: str):
    rel = service.store.get(release_id)
    if rel["state"] not in ("CANARY", "SUCCEEDED", "PROMOTING"):
        raise HTTPException(409, f"state={rel['state']} cannot rollback")
    service.store.transition(release_id, rel["state"], "ROLLING_BACK")
    return {"ok": True}


@app.post("/v1/training-runs/{training_run_id}/complete", status_code=201)
def training_complete(training_run_id: str, req: CreateRelease):
    if req.training_run_id != training_run_id:
        raise HTTPException(422, "path/body training_run_id mismatch")
    return create_release(req)


# --------------------------------------------------------------------------
# 对账循环
# --------------------------------------------------------------------------
async def reconcile_loop():
    while True:
        try:
            rel = await asyncio.to_thread(service.store.claim)
            if rel:
                try:
                    await asyncio.to_thread(service.advance, rel)
                finally:
                    await asyncio.to_thread(service.store.unlock, rel["release_id"])
        except Exception:
            log.exception("reconcile failed")
        await asyncio.sleep(3)

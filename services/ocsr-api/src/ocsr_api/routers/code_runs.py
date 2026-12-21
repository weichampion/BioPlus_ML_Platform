"""正式运行（SPEC §17.7 C-35 / C-36）：把开发环境的代码目录或本地上传的代码包冻结成快照，在独立 Pod 里跑完。

代码包自带 Dockerfile 或构建配置时，先由存储服务构建成镜像；后台线程发现构建完就起 Pod，不需要有人开着页面。

状态以 Pod 入口 runjob.py 写下的 status.json 为准；集群里已经没有 Pod 而它又没写完，就是异常退出。
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import logging
import secrets
import shlex
import threading
import time
from datetime import UTC, datetime
from urllib.parse import quote, urlencode

import httpx
from biopulse_core.audit import write_audit
from biopulse_core.db import utcnow
from biopulse_core.errors import ApiError
from biopulse_core.schema import code_runs, model_services, trained_models, workspace_images, workspaces
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from ..auth import Principal, require
from ..deps import get_state, principal
from ..state import AppState
from ..workspace_runtime import StoreRejected, WorkspaceError
from .run_datasets import resolve as resolve_dataset
from .workspaces import GPU_MIN_MB, USERS, _audit, _call, _get, _image, _runtime

router = APIRouter(tags=["code-runs"])
log = logging.getLogger("ocsr-api")
ACTIVE = ("queued", "running")
RUN_GPU_MAX_MB = 12288                                   # 一次运行最多占半张卡，给在线模型留位置
MAX_PACKAGE = 2 * 2**30
MODEL_NAME = r"^\w[\w.-]{0,59}$"
PHASES = {"succeeded": "succeeded", "failed": "failed", "terminated": "canceled"}


class RunBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    workspace_id: str | None = Field(default=None, description="代码来自这个开发环境")
    package_id: str | None = Field(default=None, description="代码来自刚上传的代码包，见 POST /v1/code-packages")
    image_id: str | None = Field(default=None, description="代码包用哪个平台镜像运行；自带 Dockerfile 时忽略")
    dir: str = Field(default="", max_length=500, description="开发环境里的代码目录，相对家目录")
    from_run: str | None = Field(default=None, description="用这次运行的代码快照重新运行，忽略 dir")
    command: str = Field(default="", max_length=2000, description="自带 Dockerfile 的代码包可以留空 = 用镜像的启动命令")
    smoke_command: str | None = Field(default=None, max_length=2000, description="先跑它，失败就不再正式运行")
    cpu: int = Field(default=4, ge=1, le=8)
    memory_gb: int = Field(default=16, ge=2, le=16)
    gpumem_mb: int = Field(default=6144, ge=0, le=RUN_GPU_MAX_MB, description="0 = 不用 GPU")
    max_hours: int = Field(default=12, ge=1, le=72)
    model_name: str | None = Field(default=None, pattern=MODEL_NAME, description="成功后把模型存入模型库，版本号递增")
    model_path: str | None = Field(default=None, max_length=500, description="模型在结果里的文件或目录；不填则自动识别")
    model_id: str | None = Field(default=None, description="使用这个模型：代码从环境变量 MODEL_DIR / MODEL_FILE 读取")
    input_id: str | None = Field(default=None, description="/v1/run-inputs 上传的输入文件，代码从 INPUT_FILE 读取")
    dataset_id: str | None = Field(default=None, description="挂载这个数据集版本，代码从 DATASET_DIR 读取（C-39）")
    dataset: str | None = Field(default=None, max_length=80, description="或按名称：名称 / 名称:v3，取已处理好的版本")


class SaveModelBody(BaseModel):
    name: str = Field(pattern=MODEL_NAME)
    path: str | None = Field(default=None, max_length=500)


def _store_rt(st: AppState):
    rt = _runtime(st)
    if rt.runs is None:
        raise ApiError("dependency_unavailable", "code runs are not configured on this cluster")
    return rt


def _store(st: AppState, method: str, path: str, **kw) -> dict:
    try:
        return _store_rt(st).store(method, path, **kw)
    except StoreRejected as exc:
        raise ApiError("validation_failed", str(exc), details={"reason": str(exc)}) from exc
    except WorkspaceError as exc:
        raise ApiError("dependency_unavailable", str(exc), details={"reason": str(exc)}) from exc


def _run(st: AppState, rid: str) -> dict:
    with st.engine.connect() as conn:
        row = conn.execute(select(code_runs).where(code_runs.c.run_id == rid, code_runs.c.deleted_at.is_(None))
                           ).mappings().first()
    if row is None:
        raise ApiError("not_found", "run not found")
    return dict(row)


def _at(ts: float | None) -> datetime | None:
    return datetime.fromtimestamp(ts, UTC) if ts else None


def _last(points: list[dict]) -> dict:
    out: dict = {}
    for p in points:
        out.update({k: v for k, v in p.items() if k != "t"})
    return out


TOTAL_KEYS = ("total_steps", "max_steps", "num_steps", "total_step")
ETA_WINDOW = 1800                                       # 按最近半小时的速度外推剩余时间


def _frac(p: dict, total: float | None) -> float | None:
    if (f := p.get("progress")) is not None and f >= 0:
        return min(1.0, f / 100 if f > 1 else f)
    if total and p.get("step") is not None:
        return min(1.0, p["step"] / total)
    return None


def _progress(bar: dict | None, points: list[dict]) -> dict | None:
    """进度百分比和预计结束时间（C-35）。

    优先用指标：程序每行打印 step + total_steps（或直接打印 progress，0~1 或百分数）；
    没有就用 tqdm 进度条（runjob.py 解析，带剩余时间）。预计结束 = 最近一段的速度外推，按秒级时间戳返回。
    """
    total, track = None, []
    for p in points:
        total = next((p[k] for k in TOTAL_KEYS if p.get(k)), total)
        if (f := _frac(p, total)) is not None and p.get("t") is not None:
            track.append((p["t"], f))
    if track:
        t1, f1 = track[-1]
        out: dict = {"percent": round(f1 * 100, 1), "done": None, "total": None, "end_at": None}
        last = next(p for p in reversed(points) if _frac(p, total) is not None)
        if total and last.get("step") is not None and "progress" not in last:
            out.update(done=int(last["step"]), total=int(total))
        t0, f0 = next(((t, f) for t, f in track if t >= t1 - ETA_WINDOW), track[0])
        if f1 >= 1:
            out["end_at"] = t1
        elif t1 - t0 >= 30 and f1 > f0:
            out["end_at"] = round(t1 + (1 - f1) * (t1 - t0) / (f1 - f0))
        return out
    if bar and bar.get("total"):
        eta = bar.get("eta_s")
        end = round(bar["t"] + eta) if eta is not None and bar.get("t") else None
        return {"percent": round(min(1.0, bar["done"] / bar["total"]) * 100, 1), "done": bar["done"],
                "total": bar["total"], "end_at": end}
    return None


def _advance(st: AppState, run: dict) -> dict:
    """构建完就起 Pod。页面轮询和后台线程可能同时进来，靠行锁保证只提交一次；集群暂时拒绝就下次再试。"""
    rt, rid = _store_rt(st), run["run_id"]
    b = rt.store("GET", f"/runs/{rid}")["build"] or {"state": "failed", "reason": "构建记录已丢失，请重新提交"}
    if b["state"] == "building":
        return {**run, "phase": "building", "phase_detail": "正在构建镜像，第一次会久一些"}
    mine = (code_runs.c.run_id == rid, code_runs.c.status == "queued", code_runs.c.build == "building")
    command = run["command"] or shlex.join(b.get("cmd") or [])
    if b["state"] == "done" and not command:
        b = {"state": "failed", "reason": "镜像没有启动命令：请在 Dockerfile 里写 CMD，或提交时填写运行命令"}
    if b["state"] == "failed":
        with st.engine.begin() as conn:
            conn.execute(update(code_runs).where(*mine).values(status="failed", reason=b["reason"], build="failed",
                                                               finished_at=utcnow()))
        return _run(st, rid)
    with st.engine.begin() as conn:
        if conn.execute(select(code_runs.c.run_id).where(*mine).with_for_update(skip_locked=True)).first():
            new = {"command": command, "image": b["image"],
                   "code": {**run["code"], "workdir": b["workdir"], "ptp_workdir": b.get("ptp_workdir", False)}}
            try:
                if rt.run_state(run)[0] == "gone":       # 上次提交后还没来得及记下来的，不再提交第二次
                    rt.start_run({**run, **new})
            except WorkspaceError as exc:
                return {**run, "phase": "queued", "phase_detail": str(exc)}
            conn.execute(update(code_runs).where(code_runs.c.run_id == rid).values(build="done", **new))
    return {**_run(st, rid), "phase": "starting", "phase_detail": "镜像已构建，正在创建 Pod"}


def start_background(st: AppState, *also) -> threading.Event:
    """没有人看页面时也要推进：构建完的起 Pod，跑完的记下结果、存模型。"""
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(5):
            if getattr(st.workspace_runtime, "runs", None) is None:
                continue
            try:
                with st.engine.connect() as conn:
                    rows = conn.execute(select(code_runs).where(
                        code_runs.c.status.in_(ACTIVE), code_runs.c.deleted_at.is_(None))).mappings().all()
                for r in rows:
                    with contextlib.suppress(WorkspaceError, ApiError):
                        _sync(st, dict(r))
                for tick in also:
                    tick(st)
            except Exception:  # 线程不能退出，否则之后构建的都不会运行
                log.exception("advance code runs")
    threading.Thread(target=loop, name="code-runs", daemon=True).start()
    return stop


def _sync(st: AppState, run: dict) -> tuple[dict, dict | None]:
    """（最新的记录, 存储服务里的明细）；读不到明细时为 None，不改状态。"""
    rt = _store_rt(st)
    if run["status"] not in ACTIVE:
        with contextlib.suppress(WorkspaceError):
            return run, rt.store("GET", f"/runs/{run['run_id']}")
        return run, None
    if run["build"] == "building":
        try:
            run = _advance(st, run)
            return run, rt.store("GET", f"/runs/{run['run_id']}")
        except WorkspaceError as exc:
            return {**run, "phase": "unknown", "phase_detail": str(exc)}, None
    try:
        # 先看集群再看文件：反过来的话，Pod 恰好在两次读取之间跑完，会被误判成异常退出
        state, why = rt.run_state(run)
        d = rt.store("GET", f"/runs/{run['run_id']}")
    except WorkspaceError as exc:
        return {**run, "phase": "unknown", "phase_detail": str(exc)}, None
    s = d["status"]
    new: dict = {}
    if s.get("phase") in PHASES:
        new = {"status": PHASES[s["phase"]], "reason": s.get("reason") or None, "metrics": _last(d["metrics"]),
               "finished_at": _at(s.get("finished_at"))}
    elif state == "gone":
        new = {"status": "failed", "reason": why, "metrics": _last(d["metrics"]), "finished_at": utcnow()}
    elif s and run["status"] == "queued":
        new = {"status": "running"}
    if s.get("started_at") and not run["started_at"]:
        new["started_at"] = _at(s["started_at"])
    if new:
        with st.engine.begin() as conn:
            mine = conn.execute(update(code_runs).where(code_runs.c.run_id == run["run_id"],
                                                        code_runs.c.status.in_(ACTIVE)).values(**new)).rowcount
        if mine and new.get("status") == "succeeded" and run["model_name"]:      # 只有改成功状态的那一次负责存
            _auto_save(st, {**run, **new})
        run = {**_run(st, run["run_id"])}
    if run["status"] in ACTIVE:
        run.update(phase=s.get("phase") or state, phase_detail=why, progress=_progress(s.get("progress"), d["metrics"]))
    return run, d


def _save_model(st: AppState, run: dict, name: str, path: str | None, actor: str) -> dict:
    """先占版本号再存文件；同名的同时保存时，版本号冲突就往后顺延。
    同一次运行、同名、同一位置已经存过就直接返回那个版本：运行结束后结果文件不会再变，再存只是重复的一份。"""
    mid, ver = f"mdl-{secrets.token_hex(4)}", 0
    for _ in range(5):
        try:
            with st.engine.begin() as conn:
                for old in conn.execute(select(trained_models).where(
                        trained_models.c.run_id == run["run_id"], trained_models.c.name == name,
                        trained_models.c.deleted_at.is_(None))).mappings():
                    if not old["info"]:
                        raise ApiError("conflict", "model is being saved",
                                       details={"reason": "这个模型正在保存，请稍后刷新"})
                    if path is None or path == old["info"].get("source_path"):
                        return {"model_id": old["model_id"], "name": name, "version": old["version"],
                                "existing": True}
                ver = (conn.execute(select(func.max(trained_models.c.version)).where(
                    trained_models.c.name == name)).scalar() or 0) + 1
                conn.execute(insert(trained_models).values(
                    model_id=mid, name=name, version=ver, tenant=run["tenant"], run_id=run["run_id"], info={},
                    metrics=run["metrics"], created_by=actor))
            break
        except IntegrityError:
            continue
    else:
        raise ApiError("conflict", "could not allocate a version")
    try:
        info = _store(st, "POST", "/models", json={"run": run["run_id"], "name": name, "version": ver,
                                                     "path": path})
    except ApiError:
        with st.engine.begin() as conn:
            conn.execute(delete(trained_models).where(trained_models.c.model_id == mid))
        raise
    with st.engine.begin() as conn:
        conn.execute(update(trained_models).where(trained_models.c.model_id == mid).values(info=info))
        write_audit(conn, actor=actor, tenant=run["tenant"], action="trained_model.create", resource=mid,
                    detail={"name": name, "version": ver, "run": run["run_id"], "sha256": info["sha256"]})
    return {"model_id": mid, "name": name, "version": ver, "existing": False}


def _auto_save(st: AppState, run: dict) -> None:
    try:
        _save_model(st, run, run["model_name"], run["model_path"], run["created_by"])
    except Exception as exc:  # noqa: BLE001 - 训练本身是成功的，不能因此改成失败
        log.exception("save model of %s", run["run_id"])
        why = (getattr(exc, "details", None) or {}).get("reason") or "暂时存不了，请稍后手动保存"
        with st.engine.begin() as conn:
            conn.execute(update(code_runs).where(code_runs.c.run_id == run["run_id"])
                         .values(reason=f"没有自动存入模型库：{why}"))


def _model(st: AppState, mid: str) -> dict:
    with st.engine.connect() as conn:
        row = conn.execute(select(trained_models).where(
            trained_models.c.model_id == mid, trained_models.c.deleted_at.is_(None))).mappings().first()
    if row is None or not row["info"]:
        raise ApiError("not_found", "model not found", details={"reason": "模型不存在或已删除"})
    return dict(row)


def _submit(st: AppState, p: Principal, body: RunBody) -> str:
    rt = _store_rt(st)
    if 0 < body.gpumem_mb < GPU_MIN_MB:
        raise ApiError("validation_failed", f"gpumem_mb must be 0 or {GPU_MIN_MB}-{RUN_GPU_MAX_MB}")
    rid = f"run-{secrets.token_hex(4)}"
    run = {"run_id": rid, "tenant": p.tenant, "created_by": p.sub, "status": "queued", "name": body.name,
           "from_run": body.from_run, "command": body.command.strip(),
           "smoke_command": (body.smoke_command or "").strip() or None,
           **body.model_dump(include={"cpu", "memory_gb", "gpumem_mb", "max_hours", "model_id", "model_name"}),
           "model_path": (body.model_path or "").strip().strip("/") or None}
    model = _model(st, body.model_id) if body.model_id else None
    ds = resolve_dataset(st, p, body.dataset_id, body.dataset)       # 先校验，免得留下没用的快照
    with_input = {"input": body.input_id} if body.input_id else {}
    if not body.from_run and bool(body.package_id) == bool(body.workspace_id):
        raise ApiError("validation_failed", "exactly one of workspace_id, package_id, from_run is required")
    if body.from_run:
        old = _run(st, body.from_run)
        run.update({k: old[k] for k in ("workspace_id", "package_name", "source_dir", "image")})
        run["code"] = {**old["code"], **_store(st, "POST", "/runs",
                                              json={"run": rid, "from": body.from_run, **with_input})}
        for k in ("model_dir", "model_file"):
            run["code"].pop(k, None)
    elif body.package_id:
        image = _package_image(st, body.image_id)
        code = _store(st, "POST", "/runs", json={"run": rid, "package": body.package_id, "base": image,
                                                    **with_input})
        run.update(workspace_id=None, source_dir="", image=image,
                   package_name=code.get("package_name") or "代码包", code=code)
    else:
        ws = _get(st, body.workspace_id, p)
        run.update(workspace_id=ws["workspace_id"], source_dir=body.dir.strip("/"),
                   image=_image(st, ws["image_id"])["image"])
        run["code"] = _store(st, "POST", "/runs", json={"run": rid, "ws": ws["workspace_id"], "dir": body.dir,
                                                           **with_input})
    run["code"].pop("dataset", None)                     # 沿用快照时不继承：以这次选的为准
    if ds:
        run["code"]["dataset"], run["dataset_id"] = ds, ds["id"]
    if model:
        d = f"/data/trained/{model['name']}/v{model['version']}"
        run["code"].update(model_dir=d, model_file=f"{d}/{model['info']['main_file']}" if model["info"].get("main_file")
                           else None)
    built = bool(run["code"].get("build"))
    if built:
        # 沿用快照且镜像已经构建过：存储服务里直接就是“完成”，同样走 _advance
        run["build"] = "building"
    try:
        if not run["command"] and not built:
            raise ApiError("validation_failed", "command is empty", details={"reason": "请填写运行命令"})
        with st.engine.begin() as conn:
            conn.execute(insert(code_runs).values(**run))
            write_audit(conn, actor=p.sub, tenant=p.tenant, action="code_run.create", resource=rid,
                        detail={"command": run["command"], "code_sha256": run["code"].get("sha256")})
        if not built:
            _call(rt.start_run, run)
    except Exception:                                    # 没提交成功：不留下记录和快照
        with contextlib.suppress(WorkspaceError):
            rt.stop(rid)
        with contextlib.suppress(WorkspaceError):
            rt.store("DELETE", f"/runs/{rid}")
        with st.engine.begin() as conn:
            conn.execute(update(code_runs).where(code_runs.c.run_id == rid)
                         .values(deleted_at=utcnow(), status="failed"))
        raise
    return rid


@router.get("/v1/workspaces/{workspace_id}/run-preview")
def preview(workspace_id: str, dir: str = "", p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """提交前看一眼：会带上哪些文件、代码目录里 biopulse.yaml 的默认设置。"""
    _get(st, workspace_id, p)
    return _store(st, "GET", "/preview", params={"ws": workspace_id, "dir": dir})


def _package_image(st: AppState, image_id: str | None) -> str:
    if image_id:
        img = _image(st, image_id)
        if not img["enabled"]:
            raise ApiError("validation_failed", "image is disabled", details={"reason": "这个镜像已停用，请换一个"})
        return img["image"]
    with st.engine.connect() as conn:
        image = conn.execute(select(workspace_images.c.image).where(
            workspace_images.c.enabled, workspace_images.c.kind == "python").order_by(workspace_images.c.created_at)
        ).scalar()
    if not image:
        raise ApiError("validation_failed", "no image", details={"reason": "没有可用的平台镜像，请联系管理员"})
    return image


@router.post("/v1/code-packages", status_code=201, openapi_extra={"requestBody": {"required": True, "content": {
    "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}})
async def upload_package(request: Request, filename: str = Query(min_length=1, max_length=200),
                         p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """从本地上传代码包（请求体就是 .zip / .tar.gz 文件，≤ 2 GB），返回它能不能直接在 Pod 里运行、怎么运行。

    24 小时内用返回的 package_id 提交 POST /v1/code-runs，过期自动清理。
    """
    return await _upload(request, "/packages", filename, p, st)


@router.post("/v1/run-inputs", status_code=201, openapi_extra={"requestBody": {"required": True, "content": {
    "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}})
async def upload_input(request: Request, filename: str = Query(min_length=1, max_length=200),
                       p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """上传一个输入文件（例如要推理的数据，≤ 2 GB），提交运行时用 input_id 带上；24 小时内有效。"""
    return await _upload(request, "/inputs", filename, p, st)


async def _upload(request: Request, path: str, filename: str, p: Principal, st: AppState) -> dict:
    require(p, *USERS)
    rt = _store_rt(st)
    size = int(request.headers.get("content-length") or 0)
    if not 0 < size <= MAX_PACKAGE:
        raise ApiError("payload_too_large" if size else "validation_failed", "package must be 1 byte to 2 GB",
                       details={"reason": "文件超过 2 GB 上限" if size else "文件是空的"})
    try:
        return await rt.upload(path, filename, size, request.stream())
    except StoreRejected as exc:
        raise ApiError("validation_failed", str(exc), details={"reason": str(exc)}) from exc
    except WorkspaceError as exc:
        raise ApiError("dependency_unavailable", str(exc), details={"reason": str(exc)}) from exc


@router.post("/v1/code-runs", status_code=201)
def create_run(body: RunBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS)
    return {"run_id": _submit(st, p, body)}


@router.get("/v1/code-runs")
def list_runs(workspace_id: str | None = None, limit: int = Query(50, ge=1, le=200),
              p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS)
    _store_rt(st)
    q = select(code_runs, workspaces.c.name.label("workspace_name")).outerjoin(
        workspaces, workspaces.c.workspace_id == code_runs.c.workspace_id).where(code_runs.c.deleted_at.is_(None))
    if workspace_id:
        q = q.where(code_runs.c.workspace_id == workspace_id)
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(q.order_by(code_runs.c.created_at.desc()).limit(limit)).mappings()]
    return {"items": [{**r, **_sync(st, r)[0]} if r["status"] in ACTIVE else r for r in rows]}


@router.get("/v1/code-runs/{run_id}")
def get_run(run_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS)
    run, d = _sync(st, _run(st, run_id))
    with st.engine.connect() as conn:
        run["workspace_name"] = conn.execute(select(workspaces.c.name).where(
            workspaces.c.workspace_id == run["workspace_id"])).scalar()
        saved = conn.execute(select(trained_models.c.model_id, trained_models.c.name, trained_models.c.version).where(
            trained_models.c.run_id == run_id, trained_models.c.deleted_at.is_(None)).order_by(
            trained_models.c.created_at)).mappings().all()
        used = conn.execute(select(trained_models.c.name, trained_models.c.version).where(
            trained_models.c.model_id == run["model_id"])).mappings().first()
    d = d or {}
    return {**run, "points": d.get("metrics", []), "files": d.get("files", []), "files_total": d.get("files_total", 0),
            "failed_at": (d.get("status") or {}).get("failed_at"), "store_ok": bool(d),
            "found_model": d.get("model_path"),
            "saved_models": [dict(x) for x in saved], "used_model": dict(used) if used else None}


@router.get("/v1/code-runs/{run_id}/log")
def get_log(run_id: str, offset: int = -200_000, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """从 offset 起的一段日志；负数 = 最后这么多字节。用返回的 offset 继续读。"""
    require(p, *USERS)
    _run(st, run_id)
    return _store(st, "GET", f"/runs/{run_id}/log", params={"offset": offset})


@router.post("/v1/code-runs/{run_id}/cancel", status_code=202)
def cancel_run(run_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """停止运行；进程先收到 SIGTERM，有约 45 秒保存进度。已写出的日志和文件保留。"""
    require(p, *USERS)
    run, _ = _sync(st, _run(st, run_id))
    if run["status"] not in ACTIVE:
        raise ApiError("conflict", "run already finished", details={"reason": "这次运行已经结束"})
    if run["build"] == "building":
        with st.engine.begin() as conn:                  # 先改状态，后台线程就不会再起 Pod
            conn.execute(update(code_runs).where(code_runs.c.run_id == run_id, code_runs.c.status == "queued")
                         .values(status="canceled", reason=f"由 {p.sub} 停止", finished_at=utcnow()))
        _store(st, "POST", f"/runs/{run_id}/cancel-build")
    _call(_runtime(st).stop, run_id)
    with st.engine.begin() as conn:
        conn.execute(update(code_runs).where(code_runs.c.run_id == run_id, code_runs.c.status.in_(ACTIVE))
                     .values(status="canceled", reason=f"由 {p.sub} 停止", finished_at=utcnow()))
    _audit(st, p, "code_run.cancel", run_id)
    return {"run_id": run_id}


@router.delete("/v1/code-runs/{run_id}")
def delete_run(run_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """连同快照、日志、结果文件一起删除；只有提交人和管理员可以。"""
    require(p, *USERS)
    run, _ = _sync(st, _run(st, run_id))
    if run["created_by"] != p.sub and "admin" not in p.roles:
        raise ApiError("forbidden", "only the submitter or an admin can delete a run")
    if run["status"] in ACTIVE:
        raise ApiError("conflict", "run is still active", details={"reason": "请先停止，再删除"})
    with st.engine.connect() as conn:
        n = conn.execute(select(func.count()).where(trained_models.c.run_id == run_id,
                                                    trained_models.c.deleted_at.is_(None))).scalar()
    if n:
        raise ApiError("conflict", "models depend on this run",
                       details={"reason": "模型库里有这次运行产出的模型，推理要用到它的代码；请先删除模型"})
    with st.engine.connect() as conn:                    # 重新运行的会共用同一个镜像
        shared = conn.execute(select(func.count()).where(
            code_runs.c.image == run["image"], code_runs.c.run_id != run_id, code_runs.c.deleted_at.is_(None))).scalar()
    _store(st, "DELETE", f"/runs/{run_id}", params={"keep_image": "1"} if shared else {})
    with st.engine.begin() as conn:
        conn.execute(update(code_runs).where(code_runs.c.run_id == run_id).values(deleted_at=utcnow()))
    _audit(st, p, "code_run.delete", run_id)
    return {"run_id": run_id}


# ----------------------------------------------------------------------------- 下载
def _sign(st: AppState, run_id: str, path: str, exp: int) -> str:
    key = _store_rt(st).runs.headers["authorization"].encode()
    return hmac.new(key, f"{run_id}\n{path}\n{exp}".encode(), hashlib.sha256).hexdigest()


@router.post("/v1/code-runs/{run_id}/download")
def download_link(run_id: str, path: str = "", p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """模型文件可能有几 GB，由浏览器直接下载：返回 5 分钟内有效的地址。path 为空 = 代码快照。"""
    require(p, *USERS)
    _run(st, run_id)
    exp = int(time.time()) + 300
    _audit(st, p, "code_run.download", run_id)
    return {"url": f"/v1/code-runs/{run_id}/download?" + urlencode(
        {"path": path, "exp": exp, "sig": _sign(st, run_id, path, exp)})}


@router.get("/v1/code-runs/{run_id}/download", include_in_schema=False)
def download(run_id: str, path: str, exp: int, sig: str, st: AppState = Depends(get_state)):
    if exp < time.time() or not hmac.compare_digest(sig.encode(), _sign(st, run_id, path, exp).encode()):
        raise ApiError("forbidden", "download link expired")
    _run(st, run_id)
    name = path.rsplit("/", 1)[-1] or f"{run_id}-code.tar"
    return _stream(st, f"/runs/{run_id}/file", {"path": path} if path else {"code": "1"}, name)


def _stream(st: AppState, url: str, params: dict, name: str) -> StreamingResponse:
    client = _store_rt(st).runs
    try:
        r = client.send(client.build_request("GET", url, params=params), stream=True)
    except httpx.HTTPError as exc:
        raise ApiError("dependency_unavailable", "run store unreachable") from exc
    if r.status_code != 200:
        r.close()
        raise ApiError("not_found", "file not found")

    def body():
        try:
            yield from r.iter_bytes(2**20)
        finally:
            r.close()
    size = {"Content-Length": r.headers["content-length"]} if "content-length" in r.headers else {}
    return StreamingResponse(body(), media_type="application/octet-stream", headers={
        **size, "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


# ----------------------------------------------------------------------------- 训练产出的模型（C-37）
@router.post("/v1/code-runs/{run_id}/model", status_code=201)
def save_model(run_id: str, body: SaveModelBody, p: Principal = Depends(principal),
               st: AppState = Depends(get_state)):
    """把这次运行的模型存入模型库；path 不填则自动识别。同名的版本号递增；
    这次运行已经把同一位置存成过这个名字时不再新建版本，返回已有的（existing=true）。"""
    require(p, *USERS)
    run, _ = _sync(st, _run(st, run_id))
    if run["status"] in ACTIVE:
        raise ApiError("conflict", "run is still active", details={"reason": "运行结束后才能保存模型"})
    return _save_model(st, run, body.name, (body.path or "").strip().strip("/") or None, p.sub)


@router.get("/v1/trained-models")
def list_models(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """正式运行产出的模型，以及推理时默认用的命令和资源。"""
    require(p, *USERS)
    q = select(trained_models, code_runs.c.name.label("run_name"), code_runs.c.code, code_runs.c.cpu,
               code_runs.c.memory_gb, code_runs.c.gpumem_mb).join(
        code_runs, code_runs.c.run_id == trained_models.c.run_id).where(trained_models.c.deleted_at.is_(None))
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(
            q.order_by(trained_models.c.created_at.desc(), trained_models.c.version.desc()).limit(500)).mappings()]
    return {"items": [{**r, "path": f"/data/trained/{r['name']}/v{r['version']}",
                       "serve": r["code"].get("serve"), "infer_command": r.pop("code").get("infer")}
                      for r in rows if r["info"]]}


@router.delete("/v1/trained-models/{model_id}")
def delete_model(model_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """只有保存的人和管理员可以；训练那次运行的结果文件不受影响。"""
    require(p, *USERS)
    m = _model(st, model_id)
    if m["created_by"] != p.sub and "admin" not in p.roles:
        raise ApiError("forbidden", "only the creator or an admin can delete a model")
    with st.engine.connect() as conn:
        if conn.execute(select(func.count()).where(code_runs.c.model_id == model_id, code_runs.c.deleted_at.is_(None),
                                                   code_runs.c.status.in_(ACTIVE))).scalar():
            raise ApiError("conflict", "model is in use", details={"reason": "有运行正在使用这个模型"})
        name = conn.execute(select(model_services.c.name).where(
            model_services.c.model_id == model_id, model_services.c.deleted_at.is_(None))).scalar()
        if name:
            raise ApiError("conflict", "model is served",
                           details={"reason": f"在线接口 {name} 正在用这个模型，请先删除接口或换成别的版本"})
    _store(st, "DELETE", "/models", params={"name": m["name"], "version": m["version"]})
    with st.engine.begin() as conn:
        conn.execute(update(trained_models).where(trained_models.c.model_id == model_id).values(deleted_at=utcnow()))
    _audit(st, p, "trained_model.delete", model_id)
    return {"model_id": model_id}


@router.post("/v1/trained-models/{model_id}/download")
def model_link(model_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """5 分钟内有效的下载地址；只有一个文件时是文件本身，多个文件是 tar。"""
    require(p, *USERS)
    _model(st, model_id)
    exp = int(time.time()) + 300
    _audit(st, p, "trained_model.download", model_id)
    return {"url": f"/v1/trained-models/{model_id}/download?" + urlencode(
        {"exp": exp, "sig": _sign(st, model_id, "", exp)})}


@router.get("/v1/trained-models/{model_id}/download", include_in_schema=False)
def download_model(model_id: str, exp: int, sig: str, st: AppState = Depends(get_state)):
    if exp < time.time() or not hmac.compare_digest(sig.encode(), _sign(st, model_id, "", exp).encode()):
        raise ApiError("forbidden", "download link expired")
    m = _model(st, model_id)
    one = m["info"]["main_file"] if m["info"]["files"] == 1 else None
    ext = f"{m['name']}-v{m['version']}" + (("." + one.rsplit(".", 1)[-1]) if one else ".tar")
    return _stream(st, "/models", {"name": m["name"], "version": m["version"]}, ext)


def active_workloads(st: AppState) -> list[dict]:
    """管理员资源页：正在运行的代码运行和在线接口，带最新的训练指标（Pod 标签 biopulse.ai/code-run = 这里的 id）。"""
    with st.engine.connect() as conn:
        runs = [dict(r) for r in conn.execute(select(code_runs).where(
            code_runs.c.status.in_(ACTIVE), code_runs.c.deleted_at.is_(None))
            .order_by(code_runs.c.created_at)).mappings()]
        svcs = [dict(r) for r in conn.execute(select(model_services).where(
            model_services.c.deleted_at.is_(None), model_services.c.started_at.isnot(None))).mappings()]
    out = []
    for run in runs:
        detail = None
        with contextlib.suppress(Exception):          # 存储服务读不到时只少了指标
            run, detail = _sync(st, run)
        latest: dict = {}
        for pt in (detail or {}).get("metrics", [])[-50:]:   # 训练损失和验证损失常在不同行，合并最近的
            latest.update({k: v for k, v in pt.items() if k != "t"})
        out.append({"kind": "run", "id": run["run_id"], "name": run["name"], "created_by": run["created_by"],
                    "status": run["status"], "phase": run.get("phase"), "started_at": run["started_at"],
                    "cpu": run["cpu"], "memory_gb": run["memory_gb"], "gpumem_mb": run["gpumem_mb"],
                    "max_hours": run["max_hours"], "latest": latest, "progress": run.get("progress")})
    for s in svcs:
        out.append({"kind": "service", "id": s["service_id"], "name": s["name"], "created_by": s["created_by"],
                    "status": s["status"], "phase": "ready" if s["ready_at"] else "starting",
                    "started_at": s["started_at"],
                    "cpu": s["cpu"], "memory_gb": s["memory_gb"], "gpumem_mb": s["gpumem_mb"], "max_hours": None,
                    "latest": {}, "progress": None})
    return out

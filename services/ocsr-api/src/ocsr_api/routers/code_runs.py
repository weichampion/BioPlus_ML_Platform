"""正式运行（SPEC §17.7 C-35）：把开发环境里的代码目录冻结成快照，在独立 Pod 里跑完，结果留在平台。

状态以 Pod 入口 runjob.py 写下的 status.json 为准；集群里已经没有 Pod 而它又没写完，就是异常退出。
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import secrets
import time
from datetime import UTC, datetime
from urllib.parse import quote, urlencode

import httpx
from biopulse_core.audit import write_audit
from biopulse_core.db import utcnow
from biopulse_core.errors import ApiError
from biopulse_core.schema import code_runs, workspaces
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import insert, select, update

from ..auth import Principal, require
from ..deps import get_state, principal
from ..state import AppState
from ..workspace_runtime import StoreRejected, WorkspaceError
from .workspaces import GPU_MIN_MB, USERS, _audit, _call, _get, _image, _runtime

router = APIRouter(tags=["code-runs"])
ACTIVE = ("queued", "running")
RUN_GPU_MAX_MB = 12288                                   # 一次运行最多占半张卡，给在线模型留位置
PHASES = {"succeeded": "succeeded", "failed": "failed", "terminated": "canceled"}


class RunBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    workspace_id: str
    dir: str = Field(default="", max_length=500, description="开发环境里的代码目录，相对家目录")
    from_run: str | None = Field(default=None, description="用这次运行的代码快照重新运行，忽略 dir")
    command: str = Field(min_length=1, max_length=2000)
    smoke_command: str | None = Field(default=None, max_length=2000, description="先跑它，失败就不再正式运行")
    cpu: int = Field(default=4, ge=1, le=8)
    memory_gb: int = Field(default=16, ge=2, le=16)
    gpumem_mb: int = Field(default=6144, ge=0, le=RUN_GPU_MAX_MB, description="0 = 不用 GPU")
    max_hours: int = Field(default=12, ge=1, le=72)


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


def _sync(st: AppState, run: dict) -> tuple[dict, dict | None]:
    """（最新的记录, 存储服务里的明细）；读不到明细时为 None，不改状态。"""
    rt = _store_rt(st)
    if run["status"] not in ACTIVE:
        with contextlib.suppress(WorkspaceError):
            return run, rt.store("GET", f"/runs/{run['run_id']}")
        return run, None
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
            conn.execute(update(code_runs).where(code_runs.c.run_id == run["run_id"],
                                                 code_runs.c.status.in_(ACTIVE)).values(**new))
        run = {**_run(st, run["run_id"])}
    if run["status"] in ACTIVE:
        run.update(phase=s.get("phase") or state, phase_detail=why, progress=s.get("progress"))
    return run, d


def _submit(st: AppState, p: Principal, body: RunBody) -> str:
    rt = _store_rt(st)
    if 0 < body.gpumem_mb < GPU_MIN_MB:
        raise ApiError("validation_failed", f"gpumem_mb must be 0 or {GPU_MIN_MB}-{RUN_GPU_MAX_MB}")
    rid = f"run-{secrets.token_hex(4)}"
    run = {"run_id": rid, "tenant": p.tenant, "created_by": p.sub, "status": "queued", "name": body.name,
           "from_run": body.from_run, "command": body.command.strip(),
           "smoke_command": (body.smoke_command or "").strip() or None,
           **body.model_dump(include={"cpu", "memory_gb", "gpumem_mb", "max_hours"})}
    if not run["command"]:
        raise ApiError("validation_failed", "command is empty", details={"reason": "请填写运行命令"})
    if body.from_run:
        old = _run(st, body.from_run)
        run.update({k: old[k] for k in ("workspace_id", "source_dir", "image")})
        run["code"] = _store(st, "POST", "/runs", json={"run": rid, "from": body.from_run})
    else:
        ws = _get(st, body.workspace_id, p)
        run.update(workspace_id=ws["workspace_id"], source_dir=body.dir.strip("/"),
                   image=_image(st, ws["image_id"])["image"])
        run["code"] = _store(st, "POST", "/runs", json={"run": rid, "ws": ws["workspace_id"], "dir": body.dir})
    try:
        with st.engine.begin() as conn:
            conn.execute(insert(code_runs).values(**run))
            write_audit(conn, actor=p.sub, tenant=p.tenant, action="code_run.create", resource=rid,
                        detail={"command": run["command"], "code_sha256": run["code"].get("sha256")})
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


@router.post("/v1/code-runs", status_code=201)
def create_run(body: RunBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS)
    return {"run_id": _submit(st, p, body)}


@router.get("/v1/code-runs")
def list_runs(workspace_id: str | None = None, limit: int = Query(50, ge=1, le=200),
              p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS)
    _store_rt(st)
    q = select(code_runs, workspaces.c.name.label("workspace_name")).join(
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
    d = d or {}
    return {**run, "points": d.get("metrics", []), "files": d.get("files", []), "files_total": d.get("files_total", 0),
            "failed_at": (d.get("status") or {}).get("failed_at"), "store_ok": bool(d)}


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
    _store(st, "DELETE", f"/runs/{run_id}")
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
    client = _store_rt(st).runs
    try:
        r = client.send(client.build_request("GET", f"/runs/{run_id}/file",
                                             params={"path": path} if path else {"code": "1"}), stream=True)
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
    name = quote(path.rsplit("/", 1)[-1] or f"{run_id}-code.tar")
    return StreamingResponse(body(), media_type="application/octet-stream", headers={
        "Content-Length": r.headers["content-length"], "Content-Disposition": f"attachment; filename*=UTF-8''{name}"})

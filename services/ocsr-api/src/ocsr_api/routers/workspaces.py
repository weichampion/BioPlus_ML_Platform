"""开发环境（SPEC §17.7 C-32）：类似 Colab 的 JupyterLab，供高级开发者 / 模型训练者使用。

管理员：维护镜像（python / java），创建、删除工作区；
模型训练者：共用所有工作区，可以查看、启动、停止、打开。打开时由平台附上访问令牌，不需要另外输密码。
"""

from __future__ import annotations

import contextlib
import os
import secrets
from typing import Literal

from biopulse_core.audit import write_audit
from biopulse_core.db import utcnow
from biopulse_core.errors import ApiError
from biopulse_core.schema import workspace_images, workspaces
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError

from ..auth import Principal, require
from ..deps import get_state, principal
from ..state import AppState
from ..workspace_runtime import Shortage, WorkspaceError

router = APIRouter(tags=["workspaces"])
ADMIN, VIEW = ("admin",), ("admin", "sre")
USERS = ("ml-engineer", "admin")
GPU_MIN_MB, GPU_MAX_MB = 1024, 6144          # 低于 1 GB 连 CUDA 环境加一个小模型都放不下


def image_prefixes() -> tuple[str, ...]:
    """只允许从这些仓库取镜像，避免在集群里运行来源不明的镜像。"""
    return tuple(x.strip() for x in os.environ.get("WORKSPACE_IMAGE_PREFIXES", "").split(",") if x.strip())


class ImageBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    kind: Literal["python", "java"]
    image: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/@-]{2,250}$")
    description: str = Field(default="", max_length=300)
    components: list[str] = Field(default_factory=list, max_length=40)


class ImagePatch(BaseModel):
    enabled: bool


class WorkspaceBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    image_id: str
    cpu: int = Field(default=4, ge=1, le=8)
    memory_gb: int = Field(default=16, ge=2, le=16)
    gpumem_mb: int = Field(default=GPU_MAX_MB, ge=0, le=GPU_MAX_MB, description="0 = 不用 GPU，否则 1024–6144")


class StartBody(BaseModel):
    gpumem_mb: int | None = Field(default=None, ge=GPU_MIN_MB, le=GPU_MAX_MB,
                                  description="改用这么多显存启动；不传 = 不变")


def _runtime(st: AppState):
    if st.workspace_runtime is None:
        raise ApiError("dependency_unavailable", "workspaces are not configured on this cluster")
    return st.workspace_runtime


def _call(fn, *args):
    try:
        return fn(*args)
    except Shortage as exc:
        raise ApiError("conflict", str(exc), details={"reason": str(exc)}) from exc
    except WorkspaceError as exc:
        raise ApiError("dependency_unavailable", str(exc), details={"reason": str(exc)}) from exc


# ----------------------------------------------------------------------------- 镜像
@router.get("/v1/workspace-images")
def list_images(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS, "sre")
    with st.engine.connect() as conn:
        rows = conn.execute(select(workspace_images).order_by(workspace_images.c.created_at)).mappings().all()
    return {"items": [{**r, "components": r["components"] or []} for r in rows], "allowed_prefixes": image_prefixes()}


@router.post("/v1/workspace-images", status_code=201)
def create_image(body: ImageBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ADMIN)
    if not body.image.startswith(image_prefixes()):
        raise ApiError("validation_failed", "image registry is not allowed",
                       details={"allowed_prefixes": list(image_prefixes())})
    iid = f"img-{secrets.token_hex(4)}"
    try:
        with st.engine.begin() as conn:
            conn.execute(insert(workspace_images).values(image_id=iid, created_by=p.sub, **body.model_dump()))
            write_audit(conn, actor=p.sub, tenant=p.tenant, action="workspace_image.create", resource=iid,
                        detail={"image": body.image})
    except IntegrityError as exc:
        raise ApiError("conflict", "an image with this name already exists") from exc
    return {"image_id": iid}


@router.patch("/v1/workspace-images/{image_id}")
def patch_image(image_id: str, body: ImagePatch, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """停用后不能再用它创建工作区；已有的工作区不受影响。"""
    require(p, *ADMIN)
    with st.engine.begin() as conn:
        n = conn.execute(update(workspace_images).where(workspace_images.c.image_id == image_id)
                         .values(enabled=body.enabled)).rowcount
        if not n:
            raise ApiError("not_found", "image not found")
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="workspace_image.update", resource=image_id,
                    detail=body.model_dump())
    return {"image_id": image_id, "enabled": body.enabled}


# ----------------------------------------------------------------------------- 工作区
def _get(st: AppState, wid: str, p: Principal) -> dict:
    require(p, *USERS)
    with st.engine.connect() as conn:
        ws = conn.execute(select(workspaces).where(workspaces.c.workspace_id == wid,
                                                   workspaces.c.deleted_at.is_(None))).mappings().first()
    if ws is None:
        raise ApiError("not_found", "workspace not found")
    return dict(ws)


def _image(st: AppState, image_id: str) -> dict:
    with st.engine.connect() as conn:
        img = conn.execute(select(workspace_images).where(workspace_images.c.image_id == image_id)).mappings().first()
    if img is None:
        raise ApiError("validation_failed", "unknown image")
    return dict(img)


def _start(st: AppState, ws: dict, image: dict) -> None:
    rt = _runtime(st)
    port = _call(rt.ensure_service, ws["workspace_id"])
    ws = {**ws, "access_key": secrets.token_urlsafe(24)}
    if not _call(rt.start, ws, image):
        return                                           # 已在运行：令牌不能换，否则打不开
    with st.engine.begin() as conn:
        conn.execute(update(workspaces).where(workspaces.c.workspace_id == ws["workspace_id"])
                     .values(node_port=port, access_key=ws["access_key"], started_at=utcnow()))


@router.get("/v1/workspaces")
def list_workspaces(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS, *VIEW)
    q = select(workspaces, workspace_images.c.name.label("image_name"), workspace_images.c.kind).join(
        workspace_images, workspace_images.c.image_id == workspaces.c.image_id).where(workspaces.c.deleted_at.is_(None))
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(q.order_by(workspaces.c.created_at.desc())).mappings()]
    rt, error, live = st.workspace_runtime, None, {}
    if rt is None:
        error = "workspaces are not configured on this cluster"
    elif rows:
        try:
            live = rt.states()
        except WorkspaceError as exc:
            error = str(exc)
    for r in rows:
        for k in ("owner", "password_hash", "access_key", "node_port"):
            r.pop(k)
        s = live.get(r["workspace_id"], {"state": "unknown" if error else "stopped", "detail": ""})
        r.update(s)
    return {"items": rows, "error": error}


@router.post("/v1/workspaces", status_code=201)
def create_workspace(body: WorkspaceBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ADMIN)
    _runtime(st)
    if 0 < body.gpumem_mb < GPU_MIN_MB:
        raise ApiError("validation_failed", f"gpumem_mb must be 0 or {GPU_MIN_MB}-{GPU_MAX_MB}")
    image = _image(st, body.image_id)
    if not image["enabled"]:
        raise ApiError("validation_failed", "image is disabled")
    wid = f"ws-{secrets.token_hex(4)}"
    ws = {**body.model_dump(), "workspace_id": wid, "tenant": p.tenant, "created_by": p.sub}
    with st.engine.begin() as conn:
        conn.execute(insert(workspaces).values(**ws))
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="workspace.create", resource=wid,
                    detail=body.model_dump())
    try:
        _start(st, ws, image)
    except ApiError:                                     # 集群拒绝 / 显存不足：不留下起不来的记录和访问入口
        with contextlib.suppress(WorkspaceError):
            st.workspace_runtime.delete(wid)
        with st.engine.begin() as conn:
            conn.execute(update(workspaces).where(workspaces.c.workspace_id == wid).values(deleted_at=utcnow()))
        raise
    return {"workspace_id": wid}


@router.post("/v1/workspaces/{workspace_id}/start", status_code=202)
def start_workspace(workspace_id: str, body: StartBody | None = None, p: Principal = Depends(principal),
                    st: AppState = Depends(get_state)):
    """带 GPU 的工作区启动时可以改显存大小（已在运行的不受影响）；显存不足返回 409，不排队。"""
    ws = _get(st, workspace_id, p)
    if body and body.gpumem_mb and body.gpumem_mb != ws["gpumem_mb"]:
        if not ws["gpumem_mb"]:
            raise ApiError("validation_failed", "this workspace was created without a GPU")
        state = _call(_runtime(st).states).get(workspace_id, {}).get("state", "stopped")
        if state not in ("stopped", "failed"):
            raise ApiError("conflict", "stop the workspace first",
                           details={"reason": "请先停止开发环境，再改显存"})
        ws["gpumem_mb"] = body.gpumem_mb
        with st.engine.begin() as conn:
            conn.execute(update(workspaces).where(workspaces.c.workspace_id == workspace_id)
                         .values(gpumem_mb=body.gpumem_mb))
    _start(st, ws, _image(st, ws["image_id"]))
    _audit(st, p, "workspace.start", workspace_id)
    return {"workspace_id": workspace_id}


@router.post("/v1/workspaces/{workspace_id}/stop", status_code=202)
def stop_workspace(workspace_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    _get(st, workspace_id, p)
    _call(_runtime(st).stop, workspace_id)
    _audit(st, p, "workspace.stop", workspace_id)
    return {"workspace_id": workspace_id}


@router.post("/v1/workspaces/{workspace_id}/open")
def open_workspace(workspace_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """返回带访问令牌的地址。令牌每次启动都会换，只经这个接口交给有权限的人。"""
    ws = _get(st, workspace_id, p)
    if _call(_runtime(st).states).get(workspace_id, {}).get("state") != "running":
        raise ApiError("conflict", "workspace is not running", details={"reason": "开发环境还没有运行，请先启动"})
    _audit(st, p, "workspace.open", workspace_id)
    return {"url": f"http://{_runtime(st).public_host}:{ws['node_port']}/lab?token={ws['access_key']}"}


@router.delete("/v1/workspaces/{workspace_id}")
def delete_workspace(workspace_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """删除 Pod 和访问入口；文件保留在服务器磁盘上。"""
    require(p, *ADMIN)
    _get(st, workspace_id, p)
    _call(_runtime(st).delete, workspace_id)
    with st.engine.begin() as conn:
        conn.execute(update(workspaces).where(workspaces.c.workspace_id == workspace_id).values(deleted_at=utcnow()))
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="workspace.delete", resource=workspace_id)
    return {"workspace_id": workspace_id}


def _audit(st: AppState, p: Principal, action: str, wid: str) -> None:
    with st.engine.begin() as conn:
        write_audit(conn, actor=p.sub, tenant=p.tenant, action=action, resource=wid)

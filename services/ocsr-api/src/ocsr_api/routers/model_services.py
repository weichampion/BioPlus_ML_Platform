"""在线接口（SPEC §17.7 C-38）：把训练产出的模型部署成随时可调用的 HTTP 接口。

Pod 用训练那次的代码快照和镜像，运行代码包自己的服务脚本；外部只能经 /v1/serve/<name>/ 调用，由这里验密钥、转发。
有请求才启动，空闲一段时间就停掉、归还显存；后台线程负责停掉空闲的、记下启动失败的。
平台的登录令牌和接口密钥都不会转给用户代码。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import logging
import secrets
import threading
import time
from datetime import timedelta
from urllib.parse import quote

import anyio
import httpx
from biopulse_core.audit import write_audit
from biopulse_core.db import as_utc, utcnow
from biopulse_core.errors import ApiError
from biopulse_core.schema import model_services, trained_models
from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError

from ..auth import Principal, require
from ..deps import get_state, principal
from ..state import AppState
from ..workspace_runtime import WorkspaceError
from .code_runs import RUN_GPU_MAX_MB, _model, _run, _store, _store_rt
from .workspaces import GPU_MIN_MB, USERS, _audit, _call

router = APIRouter(tags=["model-services"])
log = logging.getLogger("ocsr-api")
T = model_services.c
NAME = r"^[a-z0-9][a-z0-9-]{0,39}$"
KEY_PREFIX = "bps_"
MAX_BODY = 20 * 2**20
MAX_INFLIGHT = 16                                        # 每个接口、每个平台副本同时转发的请求数
WAKE_WAIT_S, CALL_TIMEOUT_S = 60, 120                    # 加起来要小于 web-nginx 里 /v1/serve/ 的 proxy_read_timeout
POLL_S = 1.0
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding",
       "upgrade"}
NOT_FORWARDED = HOP | {"host", "content-length", "authorization", "x-api-key", "x-tenant", "cookie", "expect"}
NOT_RETURNED = HOP | {"set-cookie", "server", "date"}


class ServiceFields(BaseModel):
    command: str = Field(min_length=1, max_length=2000, description="启动命令，要监听环境变量 PORT 的端口")
    port: int = Field(default=8000, ge=1024, le=65535)
    health: str = Field(default="", max_length=200, pattern=r"^(/[\w./-]*)?$", description="就绪检查路径；空 = 只看端口")
    cpu: int = Field(default=2, ge=1, le=8)
    memory_gb: int = Field(default=4, ge=2, le=16)
    gpumem_mb: int = Field(default=2048, ge=0, le=RUN_GPU_MAX_MB, description="0 = 不用 GPU")
    idle_minutes: int = Field(default=10, ge=5, le=1440, description="这么久没有请求就停掉，下次请求自动启动")


class ServiceBody(ServiceFields):
    name: str = Field(pattern=NAME, description="调用地址的一部分：/v1/serve/<name>/")
    model_id: str


class ServicePatch(ServiceFields):
    model_id: str


def _row(st: AppState, sid: str, p: Principal | None = None) -> dict:
    with st.engine.connect() as conn:
        row = conn.execute(select(model_services).where(T.service_id == sid, T.deleted_at.is_(None))).mappings().first()
    if row is None:
        raise ApiError("not_found", "service not found", details={"reason": "接口不存在或已删除"})
    if p and row["created_by"] != p.sub and "admin" not in p.roles:
        raise ApiError("forbidden", "only the creator or an admin can change a service",
                       details={"reason": "只有创建人和管理员可以修改"})
    return dict(row)


def _start_id(row: dict) -> str:
    return str(int(as_utc(row["started_at"]).timestamp() * 1000))


def _spec(st: AppState, row: dict) -> dict:
    """给运行时用的完整描述：代码和镜像来自训练那次运行，模型来自模型库"""
    model = _model(st, row["model_id"])
    run = _run(st, model["run_id"])
    d, main = f"/data/trained/{model['name']}/v{model['version']}", model["info"].get("main_file")
    code = {k: v for k, v in run["code"].items() if k in ("workdir", "ptp_workdir")}
    return {**row, "run_id": row["service_id"], "workspace_id": run["workspace_id"], "image": run["image"],
            "code": {**code, "model_dir": d, "model_file": f"{d}/{main}" if main else None},
            "smoke_command": None, "max_hours": 24 * 365, "start": _start_id(row)}


def _check(body: ServiceFields) -> dict:
    if 0 < body.gpumem_mb < GPU_MIN_MB:
        raise ApiError("validation_failed", f"gpumem_mb must be 0 or {GPU_MIN_MB}-{RUN_GPU_MAX_MB}",
                       details={"reason": "显存填 0，或者至少 1 GB"})
    if not body.command.strip():
        raise ApiError("validation_failed", "command is empty", details={"reason": "请填写启动命令"})
    return {**body.model_dump(include=set(ServiceFields.model_fields)), "command": body.command.strip()}


def _snapshot(st: AppState, model_id: str) -> str:
    """复制一份训练时的代码和依赖，给这个接口反复启动用"""
    store_id = f"run-{secrets.token_hex(4)}"
    _store(st, "POST", "/runs", json={"run": store_id, "from": _model(st, model_id)["run_id"]})
    return store_id


def _drop_snapshot(st: AppState, store_id: str) -> None:
    with contextlib.suppress(WorkspaceError):            # 镜像属于训练那次运行，不能一起删
        _store_rt(st).store("DELETE", f"/runs/{store_id}", params={"keep_image": "1"})


# ----------------------------------------------------------------------------- 启动 / 停止
def _wake(st: AppState, sid: str) -> None:
    """启动一个没在运行的接口。多个请求、多个副本同时进来时，靠行锁保证只启动一次。"""
    with st.engine.begin() as conn:
        row = conn.execute(select(model_services).where(
            T.service_id == sid, T.deleted_at.is_(None), T.status == "on", T.started_at.is_(None)
        ).with_for_update(skip_locked=True)).mappings().first()
        if row is None:
            return
        now = utcnow()
        new = {"started_at": now, "ready_at": None, "last_used_at": now}
        _store_rt(st).start_service(_spec(st, {**row, **new}))
        conn.execute(update(model_services).where(T.service_id == sid).values(**new))


def _finish(st: AppState, row: dict, **values) -> bool:
    """结束这一次启动；期间已经被别人停掉或重新启动过的不动。停完才提交，新的请求不会抢在中间启动。"""
    with st.engine.begin() as conn:
        n = conn.execute(update(model_services).where(
            T.service_id == row["service_id"], T.started_at == row["started_at"]
        ).values(started_at=None, ready_at=None, **values)).rowcount
        if n:
            _store_rt(st).stop(row["service_id"])
    return bool(n)


def _why(st: AppState, row: dict, why: str) -> str:
    """优先用 Pod 入口记下的原因，它看得到用户程序的最后一行输出"""
    with contextlib.suppress(WorkspaceError):
        s = _store_rt(st).store("GET", f"/runs/{row['store_id']}")["status"]
        if s.get("phase") == "failed" and s.get("start") == _start_id(row):
            return s.get("reason") or why
    return why


def _sync(st: AppState, row: dict) -> dict:
    """核对集群里的实际状态，返回带 state / detail 的记录"""
    if row["started_at"] is None:
        return {**row, "state": {"on": "asleep"}.get(row["status"], row["status"]), "detail": row["reason"] or ""}
    sid, now = row["service_id"], utcnow()
    try:
        state, why = _store_rt(st).service_state(_spec(st, row))
    except (WorkspaceError, ApiError) as exc:
        return {**row, "state": "unknown", "detail": str(exc)}
    mine = (T.service_id == sid, T.started_at == row["started_at"])
    idle = now - as_utc(row["last_used_at"]) > timedelta(minutes=row["idle_minutes"])
    if state == "gone":
        why = _why(st, row, why)
        # 就绪过的算偶发退出，下次请求会重新启动；从没就绪过的不再自动重试，免得反复占显存
        values = {"reason": f"上次异常退出：{why}"} if row["ready_at"] else {"status": "failed", "reason": why}
        _finish(st, row, **values)
    elif state == "stuck":
        _finish(st, row, status="failed", reason=f"启动超过 15 分钟还没有就绪：{why}")
    elif idle and (state != "starting" or row["ready_at"]):
        _finish(st, row, reason=None)
    elif state == "ready" and not row["ready_at"]:
        with st.engine.begin() as conn:                  # 从就绪开始算空闲，启动慢的不会一就绪就被停
            conn.execute(update(model_services).where(*mine).values(ready_at=now, last_used_at=now, reason=None))
        return {**row, "ready_at": now, "state": "ready", "detail": ""}
    elif state == "queued":
        with st.engine.begin() as conn:
            conn.execute(update(model_services).where(*mine, T.reason.is_distinct_from(why)).values(reason=why))
        return {**row, "state": state, "detail": why}
    else:
        return {**row, "state": state, "detail": why}
    row = _row(st, sid)
    return _sync(st, row) if row["started_at"] is None else {**row, "state": "starting", "detail": ""}


def sync_all(st: AppState) -> None:
    with st.engine.connect() as conn:
        rows = conn.execute(select(model_services).where(T.started_at.is_not(None), T.deleted_at.is_(None))
                            ).mappings().all()
    for r in rows:
        with contextlib.suppress(WorkspaceError, ApiError):
            _sync(st, dict(r))


# ----------------------------------------------------------------------------- 管理
def _new_key() -> tuple[str, str]:
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    return key, hashlib.sha256(key.encode()).hexdigest()


@router.post("/v1/model-services", status_code=201)
def create_service(body: ServiceBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """部署为在线接口并立即启动一次。返回的 api_key 只显示这一次。"""
    require(p, *USERS)
    _store_rt(st)
    fields = _check(body)
    with st.engine.connect() as conn:
        if conn.execute(select(T.service_id).where(T.name == body.name)).scalar():
            raise ApiError("conflict", "name is taken", details={
                "reason": f"已经有叫 {body.name} 的接口，请换个名称，或修改原来的接口"})
    sid, (key, digest) = f"svc-{secrets.token_hex(4)}", _new_key()
    store_id = _snapshot(st, body.model_id)
    try:
        with st.engine.begin() as conn:
            conn.execute(insert(model_services).values(
                service_id=sid, name=body.name, tenant=p.tenant, model_id=body.model_id, store_id=store_id,
                key_sha256=digest, status="on", created_by=p.sub, **fields))
            write_audit(conn, actor=p.sub, tenant=p.tenant, action="model_service.create", resource=sid,
                        detail={"name": body.name, "model": body.model_id, "command": fields["command"]})
    except IntegrityError as exc:
        _drop_snapshot(st, store_id)
        raise ApiError("conflict", "name is taken", details={"reason": "名称已被占用"}) from exc
    return {"service_id": sid, "name": body.name, "api_key": key, "start_error": _try_wake(st, sid)}


def _try_wake(st: AppState, sid: str) -> str | None:
    """部署已经成功；这时资源不够只提示，之后有请求还会再启动"""
    try:
        _wake(st, sid)
    except WorkspaceError as exc:
        return str(exc)
    return None


@router.get("/v1/model-services")
def list_services(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """state：ready 可以立即响应 | starting | queued 等显存 | asleep 空闲已停，有请求会自动启动 | off 已停用 | failed"""
    require(p, *USERS)
    _store_rt(st)
    m = trained_models.c
    q = select(model_services, m.name.label("model_name"), m.version.label("model_version")).join(
        trained_models, m.model_id == T.model_id).where(T.deleted_at.is_(None))
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(q.order_by(T.created_at.desc())).mappings()]
    return {"items": [{k: v for k, v in {**r, **_sync(st, r)}.items() if k not in ("key_sha256", "store_id")}
                      for r in rows]}


@router.patch("/v1/model-services/{service_id}")
def change_service(service_id: str, body: ServicePatch, p: Principal = Depends(principal),
                   st: AppState = Depends(get_state)):
    """换模型版本或改设置，调用地址和密钥不变；正在运行的会重启，期间的请求会等待。"""
    require(p, *USERS)
    row, fields = _row(st, service_id, p), _check(body)
    old = None
    if body.model_id != row["model_id"]:
        old, fields["store_id"] = row["store_id"], _snapshot(st, body.model_id)
    with st.engine.begin() as conn:
        conn.execute(update(model_services).where(T.service_id == service_id).values(
            model_id=body.model_id, status="updating", reason=None, started_at=None, ready_at=None, **fields))
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="model_service.update", resource=service_id,
                    detail={"model": body.model_id, "command": fields["command"]})
    _call(_store_rt(st).stop, service_id)
    with st.engine.begin() as conn:                      # 旧的停完才放开启动，等着的请求由新版本处理
        conn.execute(update(model_services).where(T.service_id == service_id, T.status == "updating")
                     .values(status="on"))
    if old:
        _drop_snapshot(st, old)
    return {"service_id": service_id, "start_error": _try_wake(st, service_id)}


@router.post("/v1/model-services/{service_id}/start", status_code=202)
def start_service(service_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """启用并立即启动；启动失败过的也用它重试。"""
    require(p, *USERS)
    _row(st, service_id)
    with st.engine.begin() as conn:
        conn.execute(update(model_services).where(T.service_id == service_id, T.status != "on")
                     .values(status="on", reason=None))
    _audit(st, p, "model_service.start", service_id)
    _call(_wake, st, service_id)
    return {"service_id": service_id}


@router.post("/v1/model-services/{service_id}/stop", status_code=202)
def stop_service(service_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """停用：归还显存，之后的请求会被拒绝，直到再次启动。"""
    require(p, *USERS)
    _row(st, service_id, p)
    with st.engine.begin() as conn:
        conn.execute(update(model_services).where(T.service_id == service_id).values(
            status="off", reason=f"由 {p.sub} 停用", started_at=None, ready_at=None))
    _call(_store_rt(st).stop, service_id)
    _audit(st, p, "model_service.stop", service_id)
    return {"service_id": service_id}


@router.post("/v1/model-services/{service_id}/key")
def reset_key(service_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """换新的调用密钥，旧的立即失效；只显示这一次。"""
    require(p, *USERS)
    _row(st, service_id, p)
    key, digest = _new_key()
    with st.engine.begin() as conn:
        conn.execute(update(model_services).where(T.service_id == service_id).values(key_sha256=digest))
    _audit(st, p, "model_service.reset_key", service_id)
    return {"service_id": service_id, "api_key": key}


@router.get("/v1/model-services/{service_id}/log")
def service_log(service_id: str, offset: int = -100_000, p: Principal = Depends(principal),
                st: AppState = Depends(get_state)):
    """最近一次启动的日志"""
    require(p, *USERS)
    return _store(st, "GET", f"/runs/{_row(st, service_id)['store_id']}/log", params={"offset": offset})


@router.delete("/v1/model-services/{service_id}")
def delete_service(service_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """接口立即不可用；模型本身不受影响。"""
    require(p, *USERS)
    row, rt = _row(st, service_id, p), _store_rt(st)
    with st.engine.begin() as conn:
        conn.execute(update(model_services).where(T.service_id == service_id).values(
            deleted_at=utcnow(), status="off", started_at=None, name=f"{row['name']}~{service_id}"))
    _call(rt.delete, service_id)                         # 连同集群内地址
    _drop_snapshot(st, row["store_id"])
    _audit(st, p, "model_service.delete", service_id)
    return {"service_id": service_id}


# ----------------------------------------------------------------------------- 调用
_inflight: dict[str, int] = {}
_touched: dict[str, float] = {}
_lock = threading.Lock()


def _authorize(st: AppState, name: str, authorization: str | None, api_key: str | None, tenant: str | None) -> dict:
    """接口密钥，或平台登录（页面上测试用）。没有凭证时不透露接口是否存在。"""
    with st.engine.connect() as conn:
        row = conn.execute(select(model_services).where(T.name == name, T.deleted_at.is_(None))).mappings().first()
    token = authorization[7:].strip() if (authorization or "").lower().startswith("bearer ") else api_key or ""
    if token.startswith(KEY_PREFIX):
        digest = hashlib.sha256(token.encode()).hexdigest()
        if not hmac.compare_digest(digest, row["key_sha256"] if row else ""):
            raise ApiError("unauthenticated", "invalid key", details={"reason": "密钥不对，或接口不存在"})
    else:
        require(st.auth.authenticate(authorization, api_key, tenant), *USERS)
    if row is None:
        raise ApiError("not_found", "service not found", details={"reason": "接口不存在或已删除"})
    return dict(row)


def _touch(st: AppState, sid: str) -> None:
    """记下最近一次使用，最多 10 秒写一次库"""
    if time.monotonic() - _touched.get(sid, -60) < 10:
        return
    _touched[sid] = time.monotonic()
    with st.engine.begin() as conn:
        conn.execute(update(model_services).where(T.service_id == sid).values(last_used_at=utcnow()))


class _Relay(StreamingResponse):
    """无论正常结束、出错还是调用方提前断开，都会收尾"""

    def __init__(self, content, close, **kw) -> None:
        super().__init__(content, **kw)
        self._close = close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._close()


async def _read_body(request: Request) -> bytes:
    too_big = ApiError("payload_too_large", "request body over 20 MB", details={"reason": "请求内容超过 20 MB"})
    if int(request.headers.get("content-length") or 0) > MAX_BODY:
        raise too_big
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY:
            raise too_big
    return bytes(body)


@router.api_route("/v1/serve/{name}/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
                  include_in_schema=False)
async def serve(name: str, path: str, request: Request, st: AppState = Depends(get_state)):
    h = request.headers
    row = await run_in_threadpool(_authorize, st, name, h.get("authorization"), h.get("x-api-key"), h.get("x-tenant"))
    rt, sid = _store_rt(st), row["service_id"]
    with _lock:
        if _inflight.get(sid, 0) >= MAX_INFLIGHT:
            raise ApiError("rate_limited", "too many concurrent requests", retry_after=1,
                           details={"reason": f"同时处理的请求超过 {MAX_INFLIGHT} 个，请稍后重试"})
        _inflight[sid] = _inflight.get(sid, 0) + 1
    client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(CALL_TIMEOUT_S, connect=3),
                               transport=rt.serve_transport)

    async def done() -> None:
        with _lock:
            _inflight[sid] -= 1
        await client.aclose()
    try:
        body = await _read_body(request)
        resp = await _forward(st, rt, client, row, path, request, body)
    except BaseException:
        await done()
        raise

    async def close() -> None:
        await resp.aclose()
        await done()
    headers = {k: v for k, v in resp.headers.items()
               if k not in NOT_RETURNED and not k.startswith("access-control-")}
    # 内容来自用户代码，又和平台页面同源：不允许它在浏览器里执行脚本
    headers.update({"Content-Security-Policy": "sandbox; default-src 'none'", "X-Content-Type-Options": "nosniff"})
    return _Relay(resp.aiter_raw(), close, status_code=resp.status_code, headers=headers)


async def _forward(st, rt, client, row: dict, path: str, request: Request, body: bytes) -> httpx.Response:
    sid, deadline, why = row["service_id"], time.monotonic() + WAKE_WAIT_S, "正在启动"
    query = f"?{request.url.query}" if request.url.query else ""
    headers = [(k, v) for k, v in request.headers.items() if k not in NOT_FORWARDED]
    while True:
        if row["status"] == "off":
            raise ApiError("conflict", "service is stopped", details={"reason": "接口已停用"})
        if row["status"] == "failed":
            raise ApiError("model_unavailable", "service failed to start",
                           details={"reason": f"接口启动失败：{row['reason']}"})
        if row["started_at"] is None:
            try:
                await run_in_threadpool(_wake, st, sid)
                why = "正在启动"
            except WorkspaceError as exc:                # 例如配额暂时不够；等到超时再告诉调用方
                why = str(exc)
        else:
            why = row["reason"] or why
            try:
                await run_in_threadpool(_touch, st, sid)
                url = f"{rt.serve_url(sid, row['port'])}/{quote(path, safe='/:@!$&()*+,;=~-._')}{query}"
                return await client.send(client.build_request(request.method, url, headers=headers, content=body),
                                         stream=True)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                pass                                     # 还没有连上，请求没有发出去，可以放心重试
            except httpx.TimeoutException as exc:
                raise ApiError("inference_timeout", "service did not answer in time",
                               details={"reason": f"接口 {CALL_TIMEOUT_S} 秒内没有返回结果"}) from exc
            except httpx.HTTPError as exc:
                raise ApiError("model_unavailable", f"service error: {type(exc).__name__}",
                               details={"reason": "接口处理时断开了连接，请查看接口日志"}) from exc
        if time.monotonic() > deadline:
            raise ApiError("model_unavailable", "service is starting", retry_after=15,
                           details={"reason": f"接口还没有就绪（{why}），请稍后重试"})
        await asyncio.sleep(POLL_S)
        row = await run_in_threadpool(_row, st, sid)

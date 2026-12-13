"""平台自己的代码执行页面（SPEC §17.7 C-34）：浏览器只连平台，由这里转给工作区 Pod 里的 Jupyter 服务。

- HTTP：只转发文件（contents）、会话、内核三类接口；Pod 的访问令牌由后端附上，不下发给浏览器；
- WebSocket：浏览器不能给 WebSocket 设请求头，登录令牌放在第一条消息里，验证通过后才连内核。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import Callable
from urllib.parse import quote

import httpx
from biopulse_core.errors import ApiError
from fastapi import APIRouter, Depends, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from ..auth import Principal
from ..deps import get_state, principal
from ..state import AppState
from .workspaces import _get, _runtime

router = APIRouter(tags=["workspaces"])
ALLOWED = re.compile(r"(contents|sessions|kernels)(/.*)?")
ID = re.compile(r"[0-9A-Za-z-]{1,64}")
MAX_MSG = 64 * 2**20
CODES = {400: "validation_failed", 404: "not_found", 409: "conflict"}
NOT_RUNNING = "连不上开发环境，它可能正在启动或已经停止"


def _target(st: AppState, wid: str, p: Principal) -> tuple[str, dict]:
    ws = _get(st, wid, p)
    return _runtime(st).lab_url(wid), {"Authorization": f"token {ws['access_key']}"}


@router.api_route("/v1/workspaces/{workspace_id}/jupyter/{path:path}", include_in_schema=False,
                  methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def jupyter(workspace_id: str, path: str, request: Request, p: Principal = Depends(principal),
                  st: AppState = Depends(get_state)):
    if not ALLOWED.fullmatch(path) or {".", ".."} & set(path.split("/")):
        raise ApiError("not_found", "unknown path")
    base, headers = await run_in_threadpool(_target, st, workspace_id, p)
    url = f"{base}/api/{quote(path)}" + (f"?{request.url.query}" if request.url.query else "")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(25, connect=4), trust_env=False,
                                     transport=st.workspace_runtime.lab_transport) as c:
            r = await c.request(request.method, url, content=await request.body(),
                                headers={**headers, "Content-Type": "application/json"})
    except httpx.HTTPError as exc:
        raise ApiError("dependency_unavailable", "workspace unreachable", details={"reason": NOT_RUNNING}) from exc
    if r.status_code >= 400:                       # 不原样透传：Pod 返回的 401 会让前端误以为平台登录失效
        try:
            reason = str(r.json().get("message") or "")
        except ValueError:
            reason = ""
        raise ApiError(CODES.get(r.status_code, "dependency_unavailable"), f"jupyter returned {r.status_code}",
                       details={"reason": reason[:300] or f"开发环境返回错误 {r.status_code}"})
    return Response(r.content, r.status_code, media_type=r.headers.get("content-type"))


async def _pump(recv: Callable, send: Callable) -> None:
    while True:
        await send(await recv())


@router.websocket("/v1/workspaces/{workspace_id}/kernels/{kernel_id}/channels")
async def channels(sock: WebSocket, workspace_id: str, kernel_id: str, session_id: str):
    """首条消息 {"token", "tenant"}；之后双向原样转发。

    关闭码 4400 参数不对 / 4401 未登录 / 4403 无权限 / 4503 环境连不上。
    """
    st: AppState = sock.app.state.bp
    await sock.accept()
    if not ID.fullmatch(kernel_id) or not ID.fullmatch(session_id):
        return await sock.close(4400)
    try:
        hello = json.loads(await asyncio.wait_for(sock.receive_text(), 10))
        who = await run_in_threadpool(st.auth.authenticate, f"Bearer {hello['token']}", None, hello.get("tenant"))
        base, headers = await run_in_threadpool(_target, st, workspace_id, who)
    except ApiError as exc:
        return await sock.close({"unauthenticated": 4401, "forbidden": 4403}.get(exc.code, 4503))
    except (ValueError, KeyError, TypeError, TimeoutError):
        return await sock.close(4401)
    except WebSocketDisconnect:
        return None
    url = f"ws{base.removeprefix('http')}/api/kernels/{kernel_id}/channels?session_id={session_id}"
    try:
        async with connect(url, additional_headers=headers, max_size=MAX_MSG, open_timeout=8, proxy=None) as up:
            await sock.send_text('{"connected": true}')

            async def down(msg: str | bytes) -> None:
                if isinstance(msg, str):           # 二进制帧只用于交互控件，本页面不支持
                    await sock.send_text(msg)

            tasks = [asyncio.create_task(_pump(sock.receive_text, up.send)),
                     asyncio.create_task(_pump(up.recv, down))]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in tasks:
                    t.cancel()
                for r in await asyncio.gather(*tasks, return_exceptions=True):
                    if isinstance(r, Exception) and not isinstance(r, (ConnectionClosed, WebSocketDisconnect,
                                                                       RuntimeError)):
                        raise r
    except (OSError, WebSocketException):
        pass
    with contextlib.suppress(RuntimeError, WebSocketDisconnect):
        await sock.close(4503)

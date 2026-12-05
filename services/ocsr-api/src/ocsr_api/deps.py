"""FastAPI 依赖：取 AppState、认证主体、请求 ID。"""

from __future__ import annotations

from fastapi import Header, Request

from .auth import Principal
from .state import AppState


def get_state(request: Request) -> AppState:
    return request.app.state.bp


def principal(request: Request, authorization: str | None = Header(default=None),
              x_api_key: str | None = Header(default=None), x_tenant: str | None = Header(default=None)) -> Principal:
    st: AppState = request.app.state.bp
    p = st.auth.authenticate(authorization, x_api_key, x_tenant)
    request.state.principal = p
    return p


def request_id(request: Request) -> str:
    return request.state.request_id

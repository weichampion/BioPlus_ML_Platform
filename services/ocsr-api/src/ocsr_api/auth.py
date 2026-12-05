"""认证与租户（SPEC §6.4 / §4.4）。

- Web：OIDC Authorization Code + PKCE，API 校验 access token（JWKS，RS256）；
- 服务账号：API Key（`bp_<key_id>.<secret>`，库里只存 sha256）或 JWT；
- dev 模式：HS256 本地签发（仅 AUTH_MODE=dev，可用 /v1/dev/token 获取）。
- tenant 从 token claim 解析；请求带 `X-Tenant` 时必须属于该主体的租户集合（后端强制交叉校验）。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import jwt
from biopulse_core.errors import ApiError
from biopulse_core.schema import api_keys
from sqlalchemy import select

ROLES = {"viewer", "annotator", "ml-engineer", "admin", "sre", "service"}
DEV_ISSUER = "biopulse-dev"


@dataclass(frozen=True)
class Principal:
    sub: str
    tenant: str
    roles: frozenset[str]
    tenants: frozenset[str] = field(default_factory=frozenset)
    kind: str = "user"

    def has(self, *roles: str) -> bool:
        return bool(self.roles & set(roles))


def issue_dev_token(secret: str, sub: str, tenant: str, roles: list[str], ttl_s: int = 8 * 3600,
                    tenants: list[str] | None = None) -> str:
    now = int(time.time())
    return jwt.encode({"iss": DEV_ISSUER, "sub": sub, "tenant": tenant, "roles": roles,
                       "tenants": tenants or [tenant], "iat": now, "exp": now + ttl_s}, secret, algorithm="HS256")


class Authenticator:
    def __init__(self, settings, engine) -> None:
        self.settings = settings
        self.engine = engine
        self._jwks = None
        if settings.auth_mode == "oidc":  # pragma: no cover - 需要 IdP
            self._jwks = jwt.PyJWKClient(f"{settings.oidc_issuer.rstrip('/')}/protocol/openid-connect/certs"
                                         if "/realms/" in settings.oidc_issuer
                                         else f"{settings.oidc_issuer.rstrip('/')}/.well-known/jwks.json")

    def _from_claims(self, claims: dict, kind: str = "user") -> Principal:
        roles = claims.get("roles") or claims.get("realm_access", {}).get("roles", [])
        tenant = claims.get("tenant")
        if not tenant:
            raise ApiError("unauthenticated", "token has no tenant claim")
        tenants = frozenset(claims.get("tenants") or [tenant])
        return Principal(sub=str(claims["sub"]), tenant=tenant, roles=frozenset(r for r in roles if r in ROLES),
                         tenants=tenants | {tenant}, kind=kind)

    def _api_key(self, raw: str) -> Principal:
        try:
            key_id, secret = raw[3:].split(".", 1)
        except ValueError as exc:
            raise ApiError("unauthenticated", "malformed api key") from exc
        digest = hashlib.sha256(secret.encode()).hexdigest()
        with self.engine.connect() as conn:
            row = conn.execute(select(api_keys).where(api_keys.c.key_id == key_id)).mappings().first()
        if row is None or row["revoked_at"] is not None or row["secret_sha256"] != digest:
            raise ApiError("unauthenticated", "invalid api key")
        return Principal(sub=f"apikey:{key_id}", tenant=row["tenant_id"], roles=frozenset(row["roles"]) & ROLES,
                         tenants=frozenset([row["tenant_id"]]), kind="service")

    def authenticate(self, authorization: str | None, api_key: str | None, x_tenant: str | None) -> Principal:
        token = None
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        token = token or api_key
        if not token:
            raise ApiError("unauthenticated", "missing credentials")
        if token.startswith("bp_"):
            principal = self._api_key(token)
        else:
            try:
                if self.settings.auth_mode == "dev":
                    claims = jwt.decode(token, self.settings.auth_dev_secret, algorithms=["HS256"], issuer=DEV_ISSUER)
                else:  # pragma: no cover
                    key = self._jwks.get_signing_key_from_jwt(token).key
                    claims = jwt.decode(token, key, algorithms=["RS256"], audience=self.settings.oidc_audience,
                                        issuer=self.settings.oidc_issuer)
            except jwt.PyJWTError as exc:
                raise ApiError("unauthenticated", "invalid token") from exc
            principal = self._from_claims(claims)
        if x_tenant and x_tenant != principal.tenant:
            # 平台服务账号（job-worker）可代任意租户执行：tenants=["*"] 且具备 service 角色
            platform_service = "*" in principal.tenants and principal.has("service")
            if x_tenant not in principal.tenants and not platform_service:
                raise ApiError("forbidden", "tenant not allowed for this principal")
            principal = Principal(principal.sub, x_tenant, principal.roles, principal.tenants, principal.kind)
        return principal


def require(principal: Principal, *roles: str) -> None:
    if not principal.has(*roles):
        raise ApiError("forbidden", f"requires one of roles {sorted(roles)}")


def hash_api_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()

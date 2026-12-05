"""幂等键（SPEC §5.1：写接口支持 Idempotency-Key，24h 去重）。

参考 Stripe 的语义：
- 同 key + 同请求指纹 → 回放首次响应；
- 同 key + 不同请求 → 409 conflict；
- 首次请求仍在处理 → 409（retryable）；
- 首次请求以可重试错误结束 → 释放 key，允许重试。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from biopulse_core.errors import ApiError

TTL_S = 24 * 3600


@dataclass
class Replay:
    status: int
    body: dict
    headers: dict


def fingerprint(*parts: bytes | str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else p.encode())
        h.update(b"\x00")
    return h.hexdigest()


class IdempotencyStore:
    def __init__(self, redis_client) -> None:
        self.redis = redis_client

    @staticmethod
    def _key(tenant: str, scope: str, key: str) -> str:
        return f"idem:{tenant}:{scope}:{key}"

    def begin(self, tenant: str, scope: str, key: str, fp: str) -> Replay | None:
        if len(key) > 128:
            raise ApiError("invalid_request", "Idempotency-Key too long")
        k = self._key(tenant, scope, key)
        if self.redis.set(k, json.dumps({"state": "pending", "fp": fp}), nx=True, ex=TTL_S):
            return None
        raw = self.redis.get(k)
        if raw is None:      # 恰好过期：按新请求处理
            return self.begin(tenant, scope, key, fp)
        rec = json.loads(raw)
        if rec["fp"] != fp:
            raise ApiError("conflict", "Idempotency-Key reused with a different request")
        if rec["state"] == "pending":
            raise ApiError("conflict", "a request with this Idempotency-Key is in progress",
                           details={"retryable": True}, retry_after=1)
        return Replay(rec["status"], rec["body"], rec.get("headers", {}))

    def complete(self, tenant: str, scope: str, key: str, fp: str, status: int, body: dict, headers: dict) -> None:
        self.redis.set(self._key(tenant, scope, key),
                       json.dumps({"state": "done", "fp": fp, "status": status, "body": body, "headers": headers}),
                       ex=TTL_S)

    def release(self, tenant: str, scope: str, key: str) -> None:
        self.redis.delete(self._key(tenant, scope, key))

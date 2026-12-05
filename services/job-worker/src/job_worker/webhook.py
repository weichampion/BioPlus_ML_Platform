"""Webhook 投递（FR-API-02：HMAC 签名、重试 3 次、指数退避）。

签名头（与 Stripe 同构，防重放）：
    X-BioPulse-Signature: t=<unix>,v1=<hex(hmac_sha256(secret, f"{t}.{body}"))>
"""

from __future__ import annotations

import hashlib
import hmac
import json
import random
import time

import httpx


def sign(secret: str, body: bytes, ts: int | None = None) -> str:
    ts = ts or int(time.time())
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def verify(secret: str, body: bytes, header: str, tolerance_s: int = 300) -> bool:
    parts = dict(p.split("=", 1) for p in header.split(","))
    ts = int(parts["t"])
    if abs(time.time() - ts) > tolerance_s:
        return False
    return hmac.compare_digest(sign(secret, body, ts), header)


def deliver(url: str, secret: str, payload: dict, *, attempts: int = 3, base_delay_s: float = 1.0,
            client: httpx.Client | None = None, sleep=time.sleep) -> tuple[bool, list[str]]:
    body = json.dumps(payload, separators=(",", ":"), default=str).encode()
    client = client or httpx.Client(timeout=10)
    errors: list[str] = []
    for i in range(attempts):
        try:
            r = client.post(url, content=body, headers={"Content-Type": "application/json",
                                                         "X-BioPulse-Signature": sign(secret, body),
                                                         "X-BioPulse-Event": payload.get("event", "")})
            if r.status_code < 300:
                return True, errors
            errors.append(f"HTTP {r.status_code}")
        except httpx.HTTPError as exc:
            errors.append(exc.__class__.__name__)
        if i + 1 < attempts:
            sleep(base_delay_s * (2 ** i) + random.uniform(0, base_delay_s / 2))   # noqa: S311 - jitter
    return False, errors

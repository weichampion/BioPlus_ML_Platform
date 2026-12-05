"""时间有序 ID（ULID 兼容格式：26 位 Crockford Base32）。

- 前 48 bit 为毫秒时间戳，便于按时间排序与游标分页（SPEC §5.1：limit + cursor）；
- 后 80 bit 随机。
"""

from __future__ import annotations

import os
import time

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def ulid(ts_ms: int | None = None) -> str:
    ts = int(time.time() * 1000) if ts_ms is None else ts_ms
    value = (ts << 80) | int.from_bytes(os.urandom(10), "big")
    out = []
    for _ in range(26):
        out.append(_ALPHABET[value & 31])
        value >>= 5
    return "".join(reversed(out))


def new_id(prefix: str) -> str:
    """带类型前缀的 ID，如 `job-01HQ...`、`rel-01HQ...`。"""
    return f"{prefix}-{ulid()}"

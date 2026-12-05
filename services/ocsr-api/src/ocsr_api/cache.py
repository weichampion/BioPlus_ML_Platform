"""结果缓存（SPEC §10.4）。

| 层 | 键 | TTL |
| L1 进程内 | sha256(image)+model_version | 10min |
| L2 Redis | 同上 + preprocess_hash | 7d |
| 负缓存 | 非法图片 hash | 1h |

FR-SERVE-08：key 必须含 triton_version（ReleaseRef.cache_tag），灰度/回滚不会脏读。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict

from prometheus_client import Counter

log = logging.getLogger(__name__)
CACHE_HITS = Counter("ocsr_cache_hits_total", "Cache lookups", ["layer", "result"])


class TTLCache:
    def __init__(self, maxsize: int = 10_000, ttl_s: float = 600) -> None:
        self.maxsize, self.ttl_s = maxsize, ttl_s
        self._d: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            item = self._d.get(key)
            if item is None:
                return None
            if item[0] < time.monotonic():
                self._d.pop(key, None)
                return None
            self._d.move_to_end(key)
            return item[1]

    def set(self, key: str, value) -> None:
        with self._lock:
            self._d[key] = (time.monotonic() + self.ttl_s, value)
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)


class ResultCache:
    def __init__(self, redis_client, l1: TTLCache | None = None, l2_ttl_s: int = 7 * 86400,
                 negative_ttl_s: int = 3600) -> None:
        self.redis = redis_client
        self.l1 = l1 or TTLCache()
        self.l2_ttl_s = l2_ttl_s
        self.negative_ttl_s = negative_ttl_s

    @staticmethod
    def key(task: str, image_sha: str, cache_tag: str, preprocess_hash: str, options_hash: str) -> str:
        return f"res:{task}:{image_sha}:{cache_tag}:{preprocess_hash[:12]}:{options_hash[:12]}"

    def get(self, key: str) -> dict | None:
        v = self.l1.get(key)
        if v is not None:
            CACHE_HITS.labels("l1", "hit").inc()
            return v
        try:
            raw = self.redis.get(key)
        except Exception:  # noqa: BLE001
            raw = None
        if raw:
            CACHE_HITS.labels("l2", "hit").inc()
            v = json.loads(raw)
            self.l1.set(key, v)
            return v
        CACHE_HITS.labels("l2", "miss").inc()
        return None

    def set(self, key: str, value: dict) -> None:
        self.l1.set(key, value)
        try:
            self.redis.set(key, json.dumps(value, separators=(",", ":")), ex=self.l2_ttl_s)
        except Exception:  # noqa: BLE001 - L2 不可用时退化为仅 L1（SPEC §13.1）
            log.debug("l2 cache write failed", exc_info=True)

    def negative(self, image_sha: str) -> dict | None:
        try:
            raw = self.redis.get(f"neg:{image_sha}")
        except Exception:  # noqa: BLE001
            return None
        return json.loads(raw) if raw else None

    def set_negative(self, image_sha: str, code: str, message: str) -> None:
        try:
            self.redis.set(f"neg:{image_sha}", json.dumps({"code": code, "message": message}),
                           ex=self.negative_ttl_s)
        except Exception:  # noqa: BLE001
            log.debug("negative cache write failed", exc_info=True)

"""限流与配额（SPEC §5.6 / §6.1 quota）。

- 每租户交互 RPS 20（突发 40）、批 RPS 5：Redis Lua 令牌桶（原子、多副本共享）；
- 日页数：Redis 计数器（按 UTC 日期）；
- Redis 不可用：退化为进程内令牌桶（SPEC §13.1：Redis 不可用 → 本地兜底）。
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import threading
import time
from dataclasses import dataclass

from biopulse_core.errors import ApiError
from biopulse_core.schema import quotas
from sqlalchemy import select

log = logging.getLogger(__name__)

_BUCKET_LUA = """
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local b = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(b[1]) or burst
local ts = tonumber(b[2]) or now
tokens = math.min(burst, tokens + (now - ts) * rate / 1000)
local allowed = 0
local retry_ms = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_ms = math.ceil((cost - tokens) * 1000 / rate)
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('PEXPIRE', KEYS[1], math.ceil(burst * 1000 / rate) + 1000)
return {allowed, tostring(tokens), retry_ms}
"""


@dataclass(frozen=True)
class TenantQuota:
    interactive_rps: int = 20
    interactive_burst: int = 40
    batch_rps: int = 5
    daily_pages: int = 20_000
    max_concurrent_jobs: int = 2        # 同时运行的异步任务（调度器执行，C-20）
    max_queued_jobs: int = 50           # 排队上限：超过即 429 背压
    gpu_hours_month: float = 200.0      # 月度训练 GPU·时额度（C-23：工作台展示用量 / 额度）


@dataclass(frozen=True)
class Decision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: int

    def headers(self) -> dict[str, str]:
        h = {"X-RateLimit-Limit": str(self.limit), "X-RateLimit-Remaining": str(max(self.remaining, 0))}
        if not self.allowed:
            h["Retry-After"] = str(self.retry_after_s)
        return h


class _LocalBucket:
    def __init__(self) -> None:
        self.state: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def take(self, key: str, rate: float, burst: float, cost: float = 1) -> tuple[bool, float, int]:
        now = time.monotonic()
        with self.lock:
            tokens, ts = self.state.get(key, (burst, now))
            tokens = min(burst, tokens + (now - ts) * rate)
            if tokens >= cost:
                self.state[key] = (tokens - cost, now)
                return True, tokens - cost, 0
            self.state[key] = (tokens, now)
            return False, tokens, math.ceil((cost - tokens) * 1000 / rate)


class QuotaService:
    def __init__(self, redis_client, engine, cache_ttl_s: float = 60.0) -> None:
        self.redis = redis_client
        self.engine = engine
        self._script = redis_client.register_script(_BUCKET_LUA)
        self._local = _LocalBucket()
        self._cache: dict[str, tuple[float, TenantQuota]] = {}
        self.cache_ttl_s = cache_ttl_s

    def quota(self, tenant: str) -> TenantQuota:
        hit = self._cache.get(tenant)
        if hit and time.monotonic() - hit[0] < self.cache_ttl_s:
            return hit[1]
        q = TenantQuota()
        try:
            with self.engine.connect() as conn:
                row = conn.execute(select(quotas).where(quotas.c.tenant_id == tenant)).mappings().first()
            if row:
                q = TenantQuota(row["interactive_rps"], row["interactive_burst"], row["batch_rps"], row["daily_pages"],
                                row["max_concurrent_jobs"], row["max_queued_jobs"], float(row["gpu_hours_month"]))
        except Exception:  # noqa: BLE001 - PG 不可用用默认值（SPEC §13.1）
            log.warning("quota lookup failed; using defaults", exc_info=True)
        self._cache[tenant] = (time.monotonic(), q)
        return q

    def invalidate(self, tenant: str) -> None:
        """配额修改后立即生效（本实例）；其他实例在 cache_ttl_s 内收敛。"""
        self._cache.pop(tenant, None)

    def check_rate(self, tenant: str, priority: str) -> Decision:
        q = self.quota(tenant)
        if priority == "interactive":
            rate, burst = q.interactive_rps, q.interactive_burst
        else:
            rate, burst = q.batch_rps, q.batch_rps * 2
        key = f"rl:{tenant}:{priority}"
        try:
            allowed, remaining, retry_ms = self._script(keys=[key], args=[rate, burst, int(time.time() * 1000), 1])
            allowed, remaining, retry_ms = bool(int(allowed)), float(remaining), int(retry_ms)
        except Exception:  # noqa: BLE001
            allowed, remaining, retry_ms = self._local.take(key, rate, burst)
        return Decision(allowed, burst, int(remaining), max(1, math.ceil(retry_ms / 1000)))

    def enforce_rate(self, tenant: str, priority: str) -> Decision:
        d = self.check_rate(tenant, priority)
        if not d.allowed:
            raise ApiError("rate_limited", "rate limit exceeded", retry_after=d.retry_after_s, headers=d.headers(),
                           details={"priority": priority})
        return d

    def _pages_key(self, tenant: str, day: dt.date | None = None) -> str:
        day = day or dt.datetime.now(dt.UTC).date()
        return f"quota:{tenant}:pages:{day:%Y%m%d}"

    def consume_pages(self, tenant: str, pages: int) -> int:
        """日页数配额；超限抛 quota_exceeded（Retry-After = 到 UTC 次日零点）。"""
        q = self.quota(tenant)
        key = self._pages_key(tenant)
        try:
            used = int(self.redis.incrby(key, pages))
            if used == pages:
                self.redis.expire(key, 2 * 86400)
        except Exception:  # noqa: BLE001
            return 0
        if used > q.daily_pages:
            self.redis.decrby(key, pages)
            now = dt.datetime.now(dt.UTC)
            tomorrow = dt.datetime.combine(now.date() + dt.timedelta(days=1), dt.time(), tzinfo=dt.UTC)
            raise ApiError("quota_exceeded", "daily page quota exhausted",
                           retry_after=int((tomorrow - now).total_seconds()),
                           details={"daily_pages": q.daily_pages, "used": used - pages})
        return used

    def pages_used(self, tenant: str) -> int:
        try:
            return int(self.redis.get(self._pages_key(tenant)) or 0)
        except Exception:  # noqa: BLE001
            return 0

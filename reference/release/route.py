"""
route.py —— 线上路由配置（stable / canary / weight）

写入用单条 Redis Lua 完成 CAS + SET + PUBLISH：
  - 不存在"部分请求看到半成品"；
  - orchestrator 订阅 pub/sub 立即刷新，5s 轮询兜底；
  - generation 防止旧 Controller 覆盖新配置。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class StageRef:
    name: str
    version: int


@dataclass(frozen=True)
class ReleaseRef:
    release_id: str
    models: dict[str, StageRef]   # stage -> ref


@dataclass
class RouteConfig:
    model: str
    generation: int
    stable: ReleaseRef
    canary: ReleaseRef | None = None
    canary_weight: int = 0
    updated_at: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> "RouteConfig":
        d = json.loads(raw)
        def _ref(x: dict | None) -> ReleaseRef | None:
            if not x:
                return None
            return ReleaseRef(
                release_id=x["release_id"],
                models={k: StageRef(**v) for k, v in x["models"].items()},
            )
        return cls(
            model=d["model"],
            generation=int(d["generation"]),
            stable=_ref(d["stable"]),
            canary=_ref(d.get("canary")),
            canary_weight=int(d.get("canary_weight", 0)),
            updated_at=float(d.get("updated_at", time.time())),
        )


_LUA_CAS = """
local cur = redis.call('GET', KEYS[1])
if cur then
  local ok, obj = pcall(cjson.decode, cur)
  if ok and tonumber(obj['generation']) ~= tonumber(ARGV[2]) then
    return redis.error_reply('generation_conflict')
  end
end
redis.call('SET', KEYS[1], ARGV[1])
redis.call('PUBLISH', KEYS[2], ARGV[1])
return 1
"""


class RouteStore:
    def __init__(self, redis_client, prefix: str = "route"):
        self.redis = redis_client
        self.prefix = prefix
        self._script = redis_client.register_script(_LUA_CAS)

    def _key(self, model: str) -> str:
        return f"{self.prefix}:{model}"

    def _channel(self, model: str) -> str:
        return f"{self.prefix}:{model}:changed"

    def get(self, model: str) -> RouteConfig | None:
        raw = self.redis.get(self._key(model))
        return RouteConfig.from_json(raw) if raw else None

    def _write(self, cfg: RouteConfig, expected_generation: int) -> None:
        self._script(
            keys=[self._key(cfg.model), self._channel(cfg.model)],
            args=[cfg.to_json(), str(expected_generation)],
        )

    def set_canary(self, model: str, release: ReleaseRef, weight: int) -> RouteConfig:
        if not 0 <= weight <= 100:
            raise ValueError("weight must be 0..100")
        cfg = self.get(model)
        if cfg is None:
            raise KeyError(f"no route for model={model}; create stable first")
        expected = cfg.generation
        cfg.generation += 1
        cfg.canary = release
        cfg.canary_weight = weight
        cfg.updated_at = time.time()
        self._write(cfg, expected)
        return cfg

    def set_weight(self, model: str, weight: int) -> RouteConfig:
        cfg = self.get(model)
        if cfg is None:
            raise KeyError(model)
        expected = cfg.generation
        cfg.generation += 1
        cfg.canary_weight = weight
        cfg.updated_at = time.time()
        self._write(cfg, expected)
        return cfg

    def promote(self, model: str) -> RouteConfig:
        cfg = self.get(model)
        if cfg is None or cfg.canary is None:
            raise ValueError("nothing to promote")
        expected = cfg.generation
        cfg.generation += 1
        cfg.stable = cfg.canary
        cfg.canary = None
        cfg.canary_weight = 0
        cfg.updated_at = time.time()
        self._write(cfg, expected)
        return cfg

    def rollback(self, model: str, previous: ReleaseRef | None = None) -> RouteConfig:
        """未 promote：清 canary 即可；已 promote：把 stable 指回 previous。"""
        cfg = self.get(model)
        if cfg is None:
            raise KeyError(model)
        expected = cfg.generation
        cfg.generation += 1
        cfg.canary = None
        cfg.canary_weight = 0
        if previous is not None:
            cfg.stable = previous
        cfg.updated_at = time.time()
        self._write(cfg, expected)
        return cfg

    def init_stable(self, model: str, release: ReleaseRef) -> RouteConfig:
        cfg = RouteConfig(model=model, generation=1, stable=release, updated_at=time.time())
        self._write(cfg, expected_generation=0)
        return cfg

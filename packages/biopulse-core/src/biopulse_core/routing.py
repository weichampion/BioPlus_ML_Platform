"""线上路由配置（SPEC §9.7）。

```json
{"model": "ocsr", "generation": 42,
 "stable":   {"release_id": "rel-A", "semantic_version": "1.7.2", "models": [{"stage","name","version"}]},
 "canary":   {"release_id": "rel-B", ...} | null,
 "previous": {"release_id": "rel-0", ...} | null,
 "canary_weight": 5}
```

- 写入：单条 Redis Lua 完成 generation CAS + SET + PUBLISH（只有 release-controller 调用 `RouteWriter`，FR-ARCH-01）；
- 读取：ocsr-api 订阅 `route:{model}:changed` 即时刷新 + 5s 轮询兜底；
- 分流：`crc32(doc_id) % 100 < canary_weight` → canary（同一文档稳定落在同一臂）。
"""

from __future__ import annotations

import json
import time
import zlib
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class StageRef:
    stage: str
    name: str
    version: int


@dataclass(frozen=True)
class ReleaseRef:
    release_id: str
    semantic_version: str
    models: tuple[StageRef, ...]
    runtime: str = "onnx"

    def version_of(self, triton_name: str) -> int:
        for m in self.models:
            if m.name == triton_name:
                return m.version
        raise KeyError(triton_name)

    def cache_tag(self) -> str:
        """缓存 key 必须含 triton_version（FR-SERVE-08）。"""
        return "+".join(f"{m.name}:{m.version}" for m in self.models)

    @classmethod
    def from_dict(cls, d: dict | None) -> ReleaseRef | None:
        if not d:
            return None
        return cls(release_id=d["release_id"], semantic_version=d.get("semantic_version", ""),
                   models=tuple(StageRef(**m) for m in d["models"]), runtime=d.get("runtime", "onnx"))


@dataclass
class RouteConfig:
    model: str
    generation: int
    stable: ReleaseRef
    canary: ReleaseRef | None = None
    previous: ReleaseRef | None = None
    canary_weight: int = 0
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> RouteConfig:
        d = json.loads(raw)
        return cls(model=d["model"], generation=int(d["generation"]),
                   stable=ReleaseRef.from_dict(d["stable"]), canary=ReleaseRef.from_dict(d.get("canary")),
                   previous=ReleaseRef.from_dict(d.get("previous")),
                   canary_weight=int(d.get("canary_weight", 0)), updated_at=float(d.get("updated_at", 0)))

    def pick(self, doc_id: str) -> tuple[str, ReleaseRef]:
        """返回 (arm, release)。"""
        if self.canary is not None and self.canary_weight > 0:
            if zlib.crc32(doc_id.encode()) % 100 < self.canary_weight:
                return "canary", self.canary
        return "stable", self.stable


class RouteConflict(RuntimeError):
    """generation 不匹配：有人先写了，调用方需重读重试。"""


_LUA_CAS = """
local cur = redis.call('GET', KEYS[1])
local expected = tonumber(ARGV[2])
if cur then
  local obj = cjson.decode(cur)
  if tonumber(obj['generation']) ~= expected then
    return redis.error_reply('generation_conflict')
  end
elseif expected ~= 0 then
  return redis.error_reply('generation_conflict')
end
redis.call('SET', KEYS[1], ARGV[1])
redis.call('PUBLISH', KEYS[2], ARGV[1])
return 1
"""


def route_key(model: str, prefix: str = "route") -> str:
    return f"{prefix}:{model}"


def route_channel(model: str, prefix: str = "route") -> str:
    return f"{prefix}:{model}:changed"


class RouteReader:
    def __init__(self, redis_client, prefix: str = "route") -> None:
        self.redis = redis_client
        self.prefix = prefix

    def get(self, model: str) -> RouteConfig | None:
        raw = self.redis.get(route_key(model, self.prefix))
        return RouteConfig.from_json(raw) if raw else None


class RouteWriter(RouteReader):
    """只允许 release-controller 使用（部署时以 Redis ACL 限制 `route:*` 写权限）。"""

    def __init__(self, redis_client, prefix: str = "route") -> None:
        super().__init__(redis_client, prefix)
        self._script = redis_client.register_script(_LUA_CAS)

    def _write(self, cfg: RouteConfig, expected_generation: int) -> RouteConfig:
        try:
            self._script(keys=[route_key(cfg.model, self.prefix), route_channel(cfg.model, self.prefix)],
                         args=[cfg.to_json(), str(expected_generation)])
        except Exception as exc:
            if "generation_conflict" in str(exc):
                raise RouteConflict(cfg.model) from exc
            raise
        return cfg

    def _mutate(self, model: str, fn) -> RouteConfig:
        cfg = self.get(model)
        if cfg is None:
            raise KeyError(f"no route for model={model}")
        expected = cfg.generation
        fn(cfg)
        cfg.generation = expected + 1
        cfg.updated_at = time.time()
        return self._write(cfg, expected)

    def init_stable(self, model: str, release: ReleaseRef) -> RouteConfig:
        cfg = RouteConfig(model=model, generation=1, stable=release)
        return self._write(cfg, expected_generation=0)

    def set_canary(self, model: str, release: ReleaseRef, weight: int) -> RouteConfig:
        _check_weight(weight)

        def fn(cfg: RouteConfig) -> None:
            cfg.canary = release
            cfg.canary_weight = weight
        return self._mutate(model, fn)

    def set_weight(self, model: str, release_id: str, weight: int) -> RouteConfig:
        _check_weight(weight)

        def fn(cfg: RouteConfig) -> None:
            if cfg.canary is None or cfg.canary.release_id != release_id:
                raise ValueError(f"release {release_id} is not the current canary")
            cfg.canary_weight = weight
        return self._mutate(model, fn)

    def promote(self, model: str, release_id: str) -> RouteConfig:
        def fn(cfg: RouteConfig) -> None:
            if cfg.stable.release_id == release_id and cfg.canary is None:
                return  # 幂等：已 promote
            if cfg.canary is None or cfg.canary.release_id != release_id:
                raise ValueError(f"release {release_id} is not the current canary")
            cfg.previous = cfg.stable
            cfg.stable = cfg.canary
            cfg.canary = None
            cfg.canary_weight = 0
        return self._mutate(model, fn)

    def rollback(self, model: str, release_id: str, previous: ReleaseRef | None = None) -> RouteConfig:
        """未 promote：清 canary；已 promote：stable 指回 previous（FR-REL-04：只切路由）。"""
        def fn(cfg: RouteConfig) -> None:
            if cfg.canary is not None and cfg.canary.release_id == release_id:
                cfg.canary = None
                cfg.canary_weight = 0
                return
            if cfg.stable.release_id == release_id:
                target = previous or cfg.previous
                if target is None:
                    raise ValueError("no previous release to roll back to")
                cfg.stable = target
                cfg.previous = None
                cfg.canary = None
                cfg.canary_weight = 0
        return self._mutate(model, fn)


def _check_weight(weight: int) -> None:
    if not 0 <= int(weight) <= 100:
        raise ValueError("weight must be within 0..100")

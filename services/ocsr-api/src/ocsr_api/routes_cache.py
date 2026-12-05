"""路由读取缓存（SPEC §9.7：orchestrator 订阅 + 5s 轮询）。

请求路径只读内存，不访问 Redis；Redis 不可用时继续使用最后一次已知路由。
"""

from __future__ import annotations

import logging
import threading
import time

from biopulse_core.routing import ReleaseRef, RouteConfig, RouteReader, StageRef

log = logging.getLogger(__name__)


class RouteCache:
    def __init__(self, redis_client, poll_s: float = 5.0) -> None:
        self.reader = RouteReader(redis_client)
        self.redis = redis_client
        self.poll_s = poll_s
        self._routes: dict[str, RouteConfig] = {}
        self._known: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        for target, name in ((self._poll_loop, "route-poll"), (self._sub_loop, "route-sub")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()

    def refresh(self, model: str) -> RouteConfig | None:
        try:
            cfg = self.reader.get(model)
        except Exception:  # noqa: BLE001
            log.warning("route refresh failed for %s", model, exc_info=True)
            return self._routes.get(model)
        with self._lock:
            self._known.add(model)
            if cfg is not None:
                cur = self._routes.get(model)
                if cur is None or cfg.generation >= cur.generation:
                    self._routes[model] = cfg
            else:
                self._routes.pop(model, None)
        return cfg

    def get(self, model: str) -> RouteConfig | None:
        with self._lock:
            cfg = self._routes.get(model)
            known = model in self._known
        if cfg is None and not known:
            return self.refresh(model)
        return cfg

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.poll_s):
            for model in list(self._known):
                self.refresh(model)

    def _sub_loop(self) -> None:
        while not self._stop.is_set():
            try:
                ps = self.redis.pubsub(ignore_subscribe_messages=True)
                ps.psubscribe("route:*:changed")
                while not self._stop.is_set():
                    msg = ps.get_message(timeout=1.0)
                    if msg and msg.get("type") == "pmessage":
                        cfg = RouteConfig.from_json(msg["data"])
                        with self._lock:
                            cur = self._routes.get(cfg.model)
                            if cur is None or cfg.generation >= cur.generation:
                                self._routes[cfg.model] = cfg
                            self._known.add(cfg.model)
            except Exception:  # noqa: BLE001
                log.debug("route subscription error; retrying", exc_info=True)
                time.sleep(1.0)


def mock_route(spec) -> RouteConfig:
    """MOCK_INFERENCE 且尚无发布时的占位路由（版本 1），便于前端/联调。"""
    ref = ReleaseRef(release_id="mock", semantic_version="0.0.0-mock",
                     models=tuple(StageRef(spec.runtime.stage_of(n), n, 1) for n in spec.runtime.triton_models))
    return RouteConfig(model=spec.model_key, generation=0, stable=ref)

"""Redis 客户端工厂。

`fakeredis://<name>` 用于本地/测试：同名 URL 在同一进程内共享一个内存服务器，
这样 API、Controller、Worker 在单进程测试里看到同一份路由与限流状态。
"""

from __future__ import annotations

import os
import threading

import redis

_fake_servers: dict[str, object] = {}
_lock = threading.Lock()


def make_redis(url: str, *, decode_responses: bool = True) -> redis.Redis:
    if url.startswith("fakeredis://"):
        import fakeredis  # noqa: PLC0415 - 仅开发依赖

        name = url[len("fakeredis://"):] or "default"
        with _lock:
            server = _fake_servers.get(name)
            if server is None:
                server = fakeredis.FakeServer()
                _fake_servers[name] = server
        return fakeredis.FakeRedis(server=server, decode_responses=decode_responses)
    max_conns = int(os.environ.get("REDIS_MAX_CONNECTIONS", "128"))
    return redis.Redis.from_url(url, decode_responses=decode_responses, socket_timeout=5.0,
                                socket_connect_timeout=3.0, health_check_interval=30, max_connections=max_conns)


def reset_fake(name: str | None = None) -> None:
    """测试用：清空某个（或全部）内存 Redis。"""
    with _lock:
        if name is None:
            _fake_servers.clear()
        else:
            _fake_servers.pop(name, None)

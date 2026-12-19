"""按需启动的 GPU 服务（C-40）：平时 0 副本，有请求时向显存仲裁器申请外部租约再扩到 1 副本，空闲后缩回 0。

- 显存账：仲裁器的外部租约，holder = Deployment 名。Pod 带 `gpu-arbiter.io/holder` 标签，
  仲裁器按租约记账，不把它算成常驻服务；显存不够时租约排队，不会超卖。
- 多个 API 副本共用 Redis 里的“最近使用时间”，各自的后台循环都朝同一个目标对齐。
  每一步都可以重复执行：仲裁器按 holder 去重租约，扩缩容只是设置副本数。
- API 侧（ServiceGate）：服务没起来就叫醒它，在本次请求的时限内等一等；等不到就返回“正在启动”，
  由调用方稍后重试。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
HOLDER_LABEL = "gpu-arbiter.io/holder"
ACTIVE = ("QUEUED", "HELD", "PREEMPTING")


class OnDemandError(RuntimeError):
    pass


class OnDemand:
    """一个按需服务的控制面：读写 K8s Deployment 的副本数和仲裁器租约。所有方法都是同步的，在线程里调用。

    租约优先级默认 6000（同开发环境）：高于训练作业，低于仲裁器自己的在线模型（elastic-inference 及以上
    仲裁器会拒绝，避免挡住在线模型）。租约不可抢占，服务运行中不会被挤掉，空闲后自己释放。
    """

    touch_every_s = 5.0

    def __init__(self, name: str, *, namespace: str, node: str, gpumem_mb: int, arbiter_url: str, redis,
                 idle_s: int = 600, priority: int = 6000, k8s: httpx.Client | None = None,
                 arbiter: httpx.Client | None = None) -> None:
        self.name, self.ns, self.node, self.mb, self.idle_s, self.priority = (
            name, namespace, node, gpumem_mb, idle_s, priority)
        self.redis = redis
        self.k8s = k8s or httpx.Client(base_url="https://kubernetes.default.svc", verify=str(SA_DIR / "ca.crt"),
                                       timeout=10, trust_env=False)
        self.in_cluster = k8s is None
        self.arb = arbiter or httpx.Client(base_url=arbiter_url.rstrip("/"), timeout=10, trust_env=False)
        self._key = f"ondemand:{name}:used"
        self._touched = 0.0
        self.state = "off"                                # 最近一次对齐的结果：off | queued | up

    # ---------------------------------------------------------------- 使用记录
    def touch(self, force: bool = False) -> None:
        now = time.time()
        if force or now - self._touched >= self.touch_every_s:
            self._touched = now
            self.redis.set(self._key, str(now))

    def wanted(self) -> bool:
        return time.time() - float(self.redis.get(self._key) or 0) < self.idle_s

    # ---------------------------------------------------------------- K8s / 仲裁器
    def _k8s(self, method: str, path: str, **kw) -> dict:
        headers = {"Authorization": f"Bearer {(SA_DIR / 'token').read_text()}"} if self.in_cluster else {}
        r = self.k8s.request(method, path, headers={**headers, **kw.pop("headers", {})}, **kw)
        if r.status_code >= 400:
            raise OnDemandError(f"K8s {method} {path} -> {r.status_code}: {r.text[:200]}")
        return r.json()

    def _scale_path(self) -> str:
        return f"/apis/apps/v1/namespaces/{self.ns}/deployments/{self.name}/scale"

    def replicas(self) -> int:
        return int(self._k8s("GET", self._scale_path()).get("spec", {}).get("replicas") or 0)

    def scale(self, n: int) -> None:
        self._k8s("PATCH", self._scale_path(), json={"spec": {"replicas": n}},
                  headers={"Content-Type": "application/merge-patch+json"})
        log.info("%s scaled to %d", self.name, n)

    def _arb(self, method: str, path: str, **kw) -> dict:
        r = self.arb.request(method, path, **kw)
        if r.status_code >= 400:
            raise OnDemandError(f"arbiter {method} {path} -> {r.status_code}: {r.text[:200]}")
        return r.json()

    def lease(self) -> dict | None:
        items = [x for x in self._arb("GET", "/v1/leases").get("items", [])
                 if x.get("holder") == self.name and x.get("state") in ACTIVE]
        return max(items, key=lambda x: x.get("created_at") or 0, default=None)

    def _request_lease(self) -> dict:
        return self._arb("POST", "/v1/leases", json={
            "holder": self.name, "tenant": "platform", "priority": self.priority, "gpumem_mb": self.mb,
            "node": self.node, "ttl_sec": 60, "preemptible": False, "resubmit_on_preempt": False,
            "pod_selector": {"namespace": self.ns, "labelSelector": f"{HOLDER_LABEL}={self.name}"},
            "note": f"on-demand service {self.name}"})

    # ---------------------------------------------------------------- 对齐
    def reconcile(self) -> str:
        """让集群符合“最近有人用 → 运行，否则 → 0 副本、不占租约”。返回 off | queued | up。"""
        lease = self.lease()
        if not self.wanted():
            if self.replicas():
                self.scale(0)
            if lease:
                self._arb("DELETE", f"/v1/leases/{lease['lease_id']}")
                log.info("%s idle for %ss: released %sMB", self.name, self.idle_s, self.mb)
            self.state = "off"
            return self.state
        if lease is None:
            lease = self._request_lease()
            log.info("%s requested %sMB on %s: %s", self.name, self.mb, self.node, lease.get("state"))
        beat = self._arb("POST", f"/v1/leases/{lease['lease_id']}/heartbeat")
        if beat.get("state") == "queued":
            self.state = "queued"                         # 显存不够，仲裁器正在排队或腾挪
            return self.state
        if beat.get("state") != "ok":                      # 被回收（lost / preempting）：停下，下一轮重新申请
            self.scale(0)
            self.state = "off"
            return self.state
        if not self.replicas():
            self.scale(1)
        self.state = "up"
        return self.state

    def start(self, every_s: float = 5.0) -> threading.Event:
        stop = threading.Event()

        def loop() -> None:
            while not stop.wait(every_s):
                try:
                    self.reconcile()
                except Exception:  # noqa: BLE001 - 线程不能退出，否则服务停不下来
                    log.warning("reconcile %s failed", self.name, exc_info=True)

        threading.Thread(target=loop, name=f"on-demand-{self.name}", daemon=True).start()
        return stop


class ServiceGate:
    """API 侧的门：服务就绪才放行请求。没有 OnDemand 时（常驻服务）只做就绪检查。"""

    wake_every_s = 3.0
    give_up_s = 300.0

    def __init__(self, client: httpx.AsyncClient, ctrl: OnDemand | None = None, *, health_path: str = "/health",
                 warm: Callable[[], Awaitable[None]] | None = None) -> None:
        self.client, self.ctrl, self.health_path, self.warm = client, ctrl, health_path, warm
        self.up = False
        self._task: asyncio.Task | None = None
        self._woke = 0.0

    async def touch(self) -> None:
        if self.ctrl is not None:
            await asyncio.to_thread(self.ctrl.touch)

    def down(self) -> None:
        """请求连不上时调用：下一次请求会重新叫醒服务"""
        self.up = False

    async def _health(self) -> bool:
        try:
            return (await self.client.get(self.health_path, timeout=1.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def _bring_up(self) -> None:
        # 只等有限的时间；之后没有新请求就不再拉起（叫醒不刷新使用时间，空闲照样会缩回 0）
        give_up = time.monotonic() + self.give_up_s
        while not await self._health():
            if time.monotonic() > give_up:
                return
            if self.ctrl is not None and time.monotonic() - self._woke >= self.wake_every_s:
                self._woke = time.monotonic()
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self.ctrl.reconcile)
            await asyncio.sleep(0.5)
        if self.warm is not None:
            await self.warm()
        self.up = True

    async def ensure(self, timeout_s: float) -> None:
        """在 timeout_s 内等服务就绪；等不到抛 ServiceStarting。启动过程在后台继续，不随请求取消。"""
        if self.up:
            return
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._bring_up())
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(self._task), timeout=max(0.0, timeout_s))
        if self.up:
            return
        queued = self.ctrl is not None and self.ctrl.state == "queued"
        raise ServiceStarting(queued)


class ServiceStarting(Exception):
    def __init__(self, queued: bool = False) -> None:
        super().__init__("service is starting")
        self.queued = queued

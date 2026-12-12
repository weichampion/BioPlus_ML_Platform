"""GPU Lease 的 gpu-arbiter 实现：让 TrainingRunner 向 13 号机的显存仲裁器申请显存（按 MB，非整卡）。

与 `biopulse_core.lease.GpuLeaseManager` 接口相同（acquire / heartbeat / release），TrainingRunner 不需要改：
- FR-TEN-09：acquire 拿不到 → 返回 queued，Runner 按 poll_s 轮询（轮询本身就是排队续命）；
- FR-TEN-10：心跳 TTL 由仲裁器执行，3×TTL 无心跳回收；
- FR-TEN-11：仲裁器为更高优先级（在线模型 / 已审批加急作业）抢占时，heartbeat 返回 preempting →
  Runner checkpoint 后以退出码 3 结束；managed 模式下仲裁器同时删除 Job（SIGTERM），并自动重新排队续训；
- FR-TEN-07 / FR-TEN-12：抢占次数限制与审计在仲裁器侧（history.jsonl）。

两种模式（由环境变量自动判断）：
- managed：Pod 由仲裁器代建（Airflow 的 arbiter 训练阶段），容器里有 GPU_ARBITER_LEASE_ID —— 直接接管该租约；
  release 为空操作（Job 结束即释放；主动 DELETE 会让仲裁器删除本 Job，杀掉还在收尾的进程）。
- external：其它方式启动的 Pod，按 holder=job_id 申请租约（Pod 需带标签 gpu-arbiter.io/holder=<job_id>）。

环境变量：GPU_ARBITER_URL（默认 13 号机 Service）、GPU_ARBITER_GPUMEM_MB（external 模式申请量；
缺省取 HAMi 注入的 CUDA_DEVICE_MEMORY_LIMIT_0）。
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

log = logging.getLogger(__name__)

DEFAULT_URL = "http://llm-router-n13.llm-serving.svc.cluster.local:18000"


@dataclass(frozen=True)
class LeaseResult:                       # 与 biopulse_core.lease.LeaseResult 同形，避免训练镜像依赖 sqlalchemy
    state: str                           # acquired | renewed | queued | preempting | busy | error
    gpu_id: str
    holder_job: str | None = None
    detail: str = ""

    @property
    def granted(self) -> bool:
        return self.state in ("acquired", "renewed")


def _hami_limit_mb() -> int:
    v = os.environ.get("CUDA_DEVICE_MEMORY_LIMIT_0") or os.environ.get("CUDA_DEVICE_MEMORY_LIMIT") or ""
    m = re.fullmatch(r"\s*(\d+)\s*([kKmMgG]?)\s*", v)
    if not m:
        return 0
    n, u = int(m.group(1)), m.group(2).lower()
    return {"k": n // 1024, "m": n, "g": n * 1024, "": n // 2**20}[u]


def holder_label(holder: str) -> str:
    """与仲裁器 slug() 一致：Pod 标签 gpu-arbiter.io/holder 的取值"""
    return re.sub(r"[^a-z0-9-]+", "-", holder.lower()).strip("-")[:50] or "x"


class ArbiterLeases:
    def __init__(self, url: str | None = None, *, gpumem_mb: int = 0, lease_id: str | None = None,
                 ttl_s: int | None = None, timeout: float = 10) -> None:
        self.url = (url or os.environ.get("GPU_ARBITER_URL") or DEFAULT_URL).rstrip("/")
        self.gpumem_mb = int(gpumem_mb or os.environ.get("GPU_ARBITER_GPUMEM_MB") or _hami_limit_mb() or 0)
        self.managed_id = lease_id if lease_id is not None else os.environ.get("GPU_ARBITER_LEASE_ID") or None
        self.ttl_s = ttl_s
        self.timeout = timeout
        self._ids: dict[str, str] = {}               # job_id -> lease_id（external 模式）

    @property
    def managed(self) -> bool:
        return bool(self.managed_id)

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,  # noqa: S310 - URL 来自部署配置
                                     headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # 集群内地址不走代理
        try:
            with opener.open(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            if exc.code == 404:
                return {"state": "lost", "detail": detail}
            raise RuntimeError(f"gpu-arbiter {method} {path} -> {exc.code}: {detail}") from exc

    @staticmethod
    def _map(lease: dict, gpu_id: str) -> LeaseResult:
        st = lease.get("state")
        if st == "HELD":
            return LeaseResult("acquired", gpu_id, lease.get("holder"), lease.get("lease_id", ""))
        if st == "QUEUED":
            return LeaseResult("queued", gpu_id, None, lease.get("blocked") or "queued")
        if st == "PREEMPTING":
            return LeaseResult("preempting", gpu_id, lease.get("holder"), f"preempted by {lease.get('preempted_by')}")
        return LeaseResult("busy", gpu_id, None, f"lease ended: {lease.get('end_reason')}")

    # ------------------------------------------------------------------ GpuLeaseManager 接口
    def acquire(self, gpu_id: str, *, tenant: str, job_id: str, priority: int, ttl: int = 180,
                preemptible: bool = True, allow_preempt: bool = False) -> LeaseResult:
        try:
            if self.managed:
                return self._map(self._call("GET", f"/v1/leases/{self.managed_id}"), gpu_id)
            if job_id in self._ids:                     # 排队中：轮询即续命
                lease = self._call("GET", f"/v1/leases/{self._ids[job_id]}")
                if lease.get("state") in ("QUEUED", "HELD", "PREEMPTING"):
                    return self._map(lease, gpu_id)
                self._ids.pop(job_id, None)             # 已结束（被取消 / 排队超时）：重新申请
            if self.gpumem_mb <= 0:
                raise RuntimeError("gpumem_mb unknown: set GPU_ARBITER_GPUMEM_MB or run under a HAMi gpumem limit")
            lease = self._call("POST", "/v1/leases", {
                "holder": job_id, "tenant": tenant, "priority": int(priority), "gpumem_mb": self.gpumem_mb,
                "ttl_sec": int(self.ttl_s or ttl), "preemptible": bool(preemptible),
                "allow_preempt": bool(allow_preempt), "resubmit_on_preempt": False,
                "note": "biopulse TrainingRunner (external)",
                # 本进程已经跑在某台机器上，租约只能记在这台
                # （NODE_NAME 用 downward API 注入；不给时仲裁器按 pod_selector 反查）
                **({"node": os.environ["NODE_NAME"]} if os.environ.get("NODE_NAME") else {}),
                # 超过宽限期仍未释放时，仲裁器按此强制删除本 Pod
                # （Pod 需带 gpu-arbiter.io/holder=<holder_label(job_id)>）
                **({"pod_selector": {"namespace": os.environ["POD_NAMESPACE"],
                                     "labelSelector": f"gpu-arbiter.io/holder={holder_label(job_id)}"}}
                   if os.environ.get("POD_NAMESPACE") else {})})
            self._ids[job_id] = lease["lease_id"]
            return self._map(lease, gpu_id)
        except (OSError, RuntimeError) as exc:          # 仲裁器暂时不可达：当作排队，Runner 会继续轮询
            log.warning("gpu-arbiter acquire failed: %s", exc)
            return LeaseResult("error", gpu_id, None, str(exc)[:200])

    def heartbeat(self, gpu_id: str, job_id: str) -> str:
        lid = self.managed_id or self._ids.get(job_id)
        if not lid:
            return "lost"
        try:
            st = self._call("POST", f"/v1/leases/{lid}/heartbeat").get("state")
        except (OSError, RuntimeError) as exc:          # 网络抖动不等于失去租约；连续失败由仲裁器 3×TTL 兜底
            log.warning("gpu-arbiter heartbeat failed: %s", exc)
            return "ok"
        return {"ok": "ok", "queued": "ok", "preempting": "preempting"}.get(st, "lost")

    def release(self, gpu_id: str, job_id: str) -> bool:
        if self.managed:
            return True                                 # Job 结束即释放；见模块说明
        lid = self._ids.pop(job_id, None)
        if not lid:
            return False
        try:
            self._call("DELETE", f"/v1/leases/{lid}")
            return True
        except (OSError, RuntimeError) as exc:
            log.warning("gpu-arbiter release failed: %s", exc)
            return False

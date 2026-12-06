"""集群 GPU 资源可见性（管理端"资源使用状况"，SPEC §1.4 旅程 C / FR-PROD-07）。

数据源（可组合，任一失败不影响其他，错误随结果返回）：
- PrometheusGpuSource：DCGM exporter 指标 → 每张卡的利用率 / 显存 / 温度 / 功耗（实际使用）；
- KubernetesGpuSource：节点 allocatable + 各 Pod 的 GPU 申请（含 HAMi 的 gpumem / gpucores 切片）→ 谁占着卡（分配）；
- StaticGpuSource：环境变量 GPU_INVENTORY（JSON）兜底，开发环境用。

HAMi 在 Pod 上写分配注解（如 `hami.io/vgpu-devices-allocated`），能解析时给出具体 GPU UUID；解析不到时按节点汇总。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Protocol

import httpx

log = logging.getLogger(__name__)

GPU_RESOURCES = ("nvidia.com/gpu", "nvidia.com/gpumem", "nvidia.com/gpumem-percentage", "nvidia.com/gpucores")
HAMI_ALLOC_ANNOTATIONS = ("hami.io/vgpu-devices-allocated", "hami.io/vgpu-devices-to-allocate")


@dataclass
class GpuDevice:
    node: str
    index: str
    model: str = ""
    uuid: str = ""
    util_pct: float | None = None
    mem_used_mb: float | None = None
    mem_total_mb: float | None = None
    temp_c: float | None = None
    power_w: float | None = None
    source: str = ""


@dataclass
class GpuNode:
    node: str
    model: str = ""
    gpus: float = 0
    allocatable_gpus: float = 0
    role: str = ""                 # dedicated taint：inference / training / ""
    allocated: dict = field(default_factory=dict)   # 资源名 → 已申请量


@dataclass
class GpuAllocation:
    node: str
    namespace: str
    pod: str
    phase: str
    priority_class: str = ""
    tenant: str = ""
    workload: str = ""
    gpu: float = 0
    gpumem_mb: float | None = None
    gpumem_pct: float | None = None
    gpucores: float | None = None
    exclusive: bool = False
    devices: list[str] = field(default_factory=list)


class GpuSource(Protocol):
    name: str

    def collect(self) -> dict: ...


# ----------------------------------------------------------------------------- Prometheus / DCGM
class PrometheusGpuSource:
    name = "prometheus"
    METRICS = {"util_pct": "DCGM_FI_DEV_GPU_UTIL", "mem_used_mb": "DCGM_FI_DEV_FB_USED",
               "mem_free_mb": "DCGM_FI_DEV_FB_FREE", "temp_c": "DCGM_FI_DEV_GPU_TEMP",
               "power_w": "DCGM_FI_DEV_POWER_USAGE"}

    def __init__(self, base_url: str, client: httpx.Client | None = None) -> None:
        self.base = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=5)

    def _query(self, expr: str) -> list[dict]:
        r = self.client.get(f"{self.base}/api/v1/query", params={"query": expr})
        r.raise_for_status()
        return r.json()["data"]["result"]

    def collect(self) -> dict:
        devices: dict[tuple, GpuDevice] = {}
        free: dict[tuple, float] = {}
        for attr, metric in self.METRICS.items():
            for series in self._query(metric):
                m = series["metric"]
                node = m.get("Hostname") or m.get("kubernetes_node") or m.get("node") or m.get("instance", "?")
                key = (node, str(m.get("gpu", "0")))
                dev = devices.setdefault(key, GpuDevice(node=node, index=key[1], model=m.get("modelName", ""),
                                                        uuid=m.get("UUID", ""), source=self.name))
                value = float(series["value"][1])
                if attr == "mem_free_mb":
                    free[key] = value
                else:
                    setattr(dev, attr, value)
        for key, dev in devices.items():          # DCGM 没有总量指标：总量 = 已用 + 空闲
            if key in free:
                dev.mem_total_mb = (dev.mem_used_mb or 0.0) + free[key]
        return {"devices": [asdict(d) for d in sorted(devices.values(), key=lambda d: (d.node, d.index))]}


# ----------------------------------------------------------------------------- Kubernetes / HAMi
def _qty(v) -> float:
    if v is None:
        return 0.0
    s = str(v)
    for suffix, mul in (("Ki", 1 / 1024), ("Mi", 1), ("Gi", 1024)):
        if s.endswith(suffix):
            return float(s[:-2]) * mul
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_hami_devices(annotation: str | None) -> list[str]:
    """`GPU-xxxx,NVIDIA,6144,30:;GPU-yyyy,...` → [GPU-xxxx, ...]（格式随 HAMi 版本可能变化，尽力解析）。"""
    if not annotation:
        return []
    out = []
    for chunk in annotation.replace(";", ":").split(":"):
        uuid = chunk.split(",")[0].strip()
        if uuid:
            out.append(uuid)
    return out


class KubernetesGpuSource:
    name = "kubernetes"

    def __init__(self, core_api=None) -> None:
        if core_api is None:  # pragma: no cover - 需要集群
            from kubernetes import client, config  # noqa: PLC0415

            try:
                config.load_incluster_config()
            except config.ConfigException:
                config.load_kube_config()
            core_api = client.CoreV1Api()
        self.api = core_api

    def collect(self) -> dict:
        nodes: dict[str, GpuNode] = {}
        for n in self.api.list_node().items:
            alloc = n.status.allocatable or {}
            cap = n.status.capacity or {}
            if _qty(cap.get("nvidia.com/gpu")) <= 0 and _qty(alloc.get("nvidia.com/gpu")) <= 0:
                continue
            role = ""
            for t in n.spec.taints or []:
                if t.key == "dedicated":
                    role = t.value or ""
            labels = n.metadata.labels or {}
            nodes[n.metadata.name] = GpuNode(
                node=n.metadata.name, model=labels.get("gpu-model") or labels.get("nvidia.com/gpu.product", ""),
                gpus=_qty(cap.get("nvidia.com/gpu")), allocatable_gpus=_qty(alloc.get("nvidia.com/gpu")), role=role)
        allocations: list[GpuAllocation] = []
        pods = self.api.list_pod_for_all_namespaces(field_selector="status.phase!=Succeeded,status.phase!=Failed")
        for p in pods.items:
            req: dict[str, float] = {}
            for c in p.spec.containers or []:
                limits = (c.resources.limits or {}) if c.resources else {}
                requests = (c.resources.requests or {}) if c.resources else {}
                for r in GPU_RESOURCES:
                    v = limits.get(r, requests.get(r))
                    if v is not None:
                        req[r] = req.get(r, 0.0) + _qty(v)
            if req.get("nvidia.com/gpu", 0) <= 0:
                continue
            labels = p.metadata.labels or {}
            ann = p.metadata.annotations or {}
            node = p.spec.node_name or "(pending)"
            a = GpuAllocation(
                node=node, namespace=p.metadata.namespace, pod=p.metadata.name, phase=p.status.phase or "",
                priority_class=p.spec.priority_class_name or "", tenant=labels.get("biopulse.ai/tenant", ""),
                workload=labels.get("biopulse.ai/workload", ""), gpu=req.get("nvidia.com/gpu", 0),
                gpumem_mb=req.get("nvidia.com/gpumem"), gpumem_pct=req.get("nvidia.com/gpumem-percentage"),
                gpucores=req.get("nvidia.com/gpucores"),
                exclusive=req.get("nvidia.com/gpucores") == 100 or req.get("nvidia.com/gpumem-percentage") == 100,
                devices=next((parse_hami_devices(ann[k]) for k in HAMI_ALLOC_ANNOTATIONS if ann.get(k)), []))
            allocations.append(a)
            if node in nodes:
                for r, v in req.items():
                    nodes[node].allocated[r] = nodes[node].allocated.get(r, 0) + v
        return {"nodes": [asdict(n) for n in sorted(nodes.values(), key=lambda n: n.node)],
                "allocations": [asdict(a) for a in sorted(allocations, key=lambda a: (a.node, a.namespace, a.pod))]}


# ----------------------------------------------------------------------------- 静态兜底
class StaticGpuSource:
    name = "static"

    def __init__(self, inventory: list[dict]) -> None:
        self.inventory = inventory

    def collect(self) -> dict:
        return {"devices": [asdict(GpuDevice(**{**d, "source": self.name})) for d in self.inventory]}


def collect(sources: list[GpuSource]) -> dict:
    out: dict = {"devices": [], "nodes": [], "allocations": [], "sources": [], "errors": []}
    for s in sources:
        try:
            part = s.collect()
            for k in ("devices", "nodes", "allocations"):
                out[k].extend(part.get(k, []))
            out["sources"].append(s.name)
        except Exception as exc:  # noqa: BLE001 - 数据源故障降级展示
            log.warning("gpu source %s failed", s.name, exc_info=True)
            out["errors"].append({"source": s.name, "error": f"{exc.__class__.__name__}: {str(exc)[:200]}"})
    return out


def sources_from_env() -> list[GpuSource]:
    """PROM_URL → DCGM；GPU_K8S_SOURCE=1 → K8s API（需要 ClusterRole：nodes/pods list）；GPU_INVENTORY → 静态。"""
    out: list[GpuSource] = []
    if os.environ.get("PROM_URL"):
        out.append(PrometheusGpuSource(os.environ["PROM_URL"]))
    if os.environ.get("GPU_K8S_SOURCE") == "1":
        try:
            out.append(KubernetesGpuSource())
        except Exception:  # noqa: BLE001  pragma: no cover
            log.warning("kubernetes gpu source unavailable", exc_info=True)
    if os.environ.get("GPU_INVENTORY"):
        out.append(StaticGpuSource(json.loads(os.environ["GPU_INVENTORY"])))
    return out

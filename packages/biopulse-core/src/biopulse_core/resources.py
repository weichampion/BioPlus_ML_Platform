"""集群 GPU 与 K8s 服务资源可见性（管理端"资源使用状况"，SPEC §1.4 旅程 C / FR-PROD-07 / §17.7 C-22, C-25）。

数据源（可组合，任一失败不影响其他，错误随结果返回）：
- PrometheusGpuSource：DCGM exporter 指标 → 每张卡的利用率 / 显存 / 温度 / 功耗（实际使用）；
- NvmlGpuSource：本机及可选 SSH 节点 `nvidia-smi` 实时采样（无 DCGM 时直接读取真实 GPU 状态）；
- KubernetesGpuSource：节点 allocatable + 各 Pod 的 GPU 申请（含 HAMi 的 gpumem / gpucores 切片）→ 谁占着卡（分配）；
- StaticGpuSource：环境变量 GPU_INVENTORY（JSON）兜底，开发环境用；
- KubernetesClusterSource：K8s 节点、命名空间、Pod、Quota、metrics-server、Volcano 队列与集群服务发现。
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import socket
import subprocess
from collections import defaultdict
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
    """Kubernetes quantity → float（CPU 为 cores，内存为 MiB）。"""
    if v is None:
        return 0.0
    s = str(v)
    for suffix, mul in (("Ki", 1 / 1024), ("Mi", 1), ("Gi", 1024), ("Ti", 1024 * 1024),
                        ("n", 1e-9), ("u", 1e-6), ("m", 0.001)):
        if s.endswith(suffix):
            return float(s[:-len(suffix)]) * mul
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
            _, _, hami_model, _ = _hami_node_gpus(getattr(n.metadata, "annotations", None) or {})
            nodes[n.metadata.name] = GpuNode(
                node=n.metadata.name,
                model=labels.get("gpu-model") or labels.get("nvidia.com/gpu.product") or hami_model,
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


# ----------------------------------------------------------------------------- NVML / nvidia-smi 真机采集
class NvmlGpuSource:
    """无 DCGM 时通过本机（及可选 SSH 远端节点）`nvidia-smi` 实时读取真实 GPU 利用率/显存/温度/功耗。"""

    name = "nvml"
    _QUERY = "index,name,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"

    def __init__(self, ssh_nodes: list[tuple[str, str]] | None = None, runner=subprocess.run) -> None:
        self.local_node = os.environ.get("K8S_NODE_NAME") or socket.gethostname()
        self.ssh_nodes = ssh_nodes if ssh_nodes is not None else self._parse_ssh_nodes()
        self.runner = runner

    @staticmethod
    def _parse_ssh_nodes() -> list[tuple[str, str]]:
        raw = os.environ.get("GPU_SSH_NODES", "").strip()
        out: list[tuple[str, str]] = []
        for item in [x.strip() for x in raw.split(",") if x.strip()]:
            if "=" in item:
                node, target = item.split("=", 1)
                out.append((node.strip(), target.strip()))
            else:
                out.append((item, f"root@{item}"))
        return out

    @staticmethod
    def _float_or_none(val: str) -> float | None:
        val = val.strip()
        if not val or val in ("[N/A]", "N/A"):
            return None
        try:
            return float(val)
        except ValueError:
            return None

    def _parse_lines(self, node: str, text: str) -> list[dict]:
        devices = []
        for line in text.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            devices.append(asdict(GpuDevice(
                node=node,
                index=parts[0],
                model=parts[1],
                uuid=parts[2],
                util_pct=self._float_or_none(parts[3]),
                mem_used_mb=self._float_or_none(parts[4]),
                mem_total_mb=self._float_or_none(parts[5]),
                temp_c=self._float_or_none(parts[6]),
                power_w=self._float_or_none(parts[7]),
                source=self.name,
            )))
        return devices

    def collect(self) -> dict:
        cmd = ["nvidia-smi", f"--query-gpu={self._QUERY}", "--format=csv,noheader,nounits"]
        devices: list[dict] = []
        res = self.runner(cmd, capture_output=True, text=True, timeout=4, check=False)
        if res.returncode == 0:
            devices.extend(self._parse_lines(self.local_node, res.stdout))
        for node, target in self.ssh_nodes:
            ssh_cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", target, *cmd]
            r = self.runner(ssh_cmd, capture_output=True, text=True, timeout=5, check=False)
            if r.returncode == 0:
                devices.extend(self._parse_lines(node, r.stdout))
        return {"devices": sorted(devices, key=lambda d: (d["node"], d["index"]))}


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


# ----------------------------------------------------------------------------- Kubernetes 集群总览
def _age_s(ts, now: dt.datetime | None = None) -> int | None:
    if ts is None:
        return None
    if isinstance(ts, str):
        try:
            ts = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.UTC)
    now = now or dt.datetime.now(dt.UTC)
    return max(0, int((now - ts).total_seconds()))


def _hami_node_gpus(annotations: dict) -> tuple[int, int, str, float | None]:
    """HAMi 节点注册注解 → (物理卡数, 可切片总数, 型号, 单卡显存 MiB)。"""
    raw = (annotations or {}).get("hami.io/node-nvidia-register")
    if not raw:
        return 0, 0, "", None
    try:
        entries = json.loads(raw)
    except (TypeError, ValueError):
        return 0, 0, "", None
    if not isinstance(entries, list):
        return 0, 0, "", None
    slots = sum(int(e.get("count", 0) or 0) for e in entries)
    model = str(entries[0].get("type", "")) if entries else ""
    mem = entries[0].get("devmem") if entries else None
    return len(entries), slots, model, float(mem) if mem is not None else None


def _pod_requests(pod) -> tuple[float, float, float]:
    """(CPU cores, 内存 MiB, nvidia.com/gpu) 的 requests（缺省回退 limits）。"""
    cpu = mem = gpu = 0.0
    for c in getattr(getattr(pod, "spec", None), "containers", None) or []:
        res = getattr(c, "resources", None)
        if res is None:
            continue
        requests = getattr(res, "requests", None) or {}
        limits = getattr(res, "limits", None) or {}
        for key, kind in (("cpu", "cpu"), ("memory", "mem")):
            v = requests.get(key, limits.get(key))
            if kind == "cpu":
                cpu += _qty(v)
            else:
                mem += _qty(v)
        gpu += _qty(requests.get("nvidia.com/gpu", limits.get("nvidia.com/gpu")))
    return cpu, mem, gpu


def _pod_phase(pod) -> str:
    return str(getattr(getattr(pod, "status", None), "phase", "Unknown") or "Unknown")


def _pod_problem(pod) -> dict | None:
    phase = _pod_phase(pod)
    status = getattr(pod, "status", None)
    waiting = []
    restarts = 0
    for cs in getattr(status, "container_statuses", None) or []:
        restarts += int(getattr(cs, "restart_count", 0) or 0)
        st = getattr(cs, "state", None)
        w = getattr(st, "waiting", None) if st else None
        if w is not None and getattr(w, "reason", None):
            waiting.append(str(w.reason))
    reason = waiting[0] if waiting else (str(getattr(status, "reason", "") or "") or phase)
    is_problem = phase not in ("Running", "Succeeded") or any(
        r in waiting for r in ("CrashLoopBackOff", "ImagePullBackOff", "ErrImagePull",
                               "CreateContainerConfigError", "RunContainerError"))
    if not is_problem:
        return None
    meta = getattr(pod, "metadata", None)
    return {"namespace": getattr(meta, "namespace", "") or "", "pod": getattr(meta, "name", "") or "",
            "phase": phase, "reason": reason, "restarts": restarts,
            "node": getattr(getattr(pod, "spec", None), "node_name", None),
            "message": str(getattr(status, "message", "") or "")[:240],
            "age_s": _age_s(getattr(meta, "creation_timestamp", None))}


class KubernetesClusterSource:
    """K8s 集群总览：节点 CPU/内存/Pod/GPU、Pod 状态、命名空间、ResourceQuota、metrics-server、Volcano 队列与融合服务。

    `K8S_CLUSTER_SOURCE=1` 启用。API 在集群内用 ServiceAccount，在宿主机用 kubeconfig。
    """

    name = "kubernetes"

    def __init__(self, core_api=None, custom_api=None, now: dt.datetime | None = None) -> None:
        self._core = core_api
        self._custom = custom_api
        self._now = now
        self._errors: list[dict] = []

    def _clients(self):
        if self._core is None:  # pragma: no cover - 需要真实集群
            from kubernetes import client, config  # noqa: PLC0415

            try:
                config.load_incluster_config()
            except Exception:  # noqa: BLE001 - 宿主机 fallback 到 kubeconfig
                config.load_kube_config()
            self._core = client.CoreV1Api()
            self._custom = client.CustomObjectsApi()
        return self._core, self._custom

    def _metrics(self) -> dict:
        _, custom = self._clients()
        if custom is None:
            return {}
        try:
            data = custom.list_cluster_custom_object("metrics.k8s.io", "v1beta1", "nodes")
            return {item["metadata"]["name"]: {"cpu": _qty(item["usage"].get("cpu")),
                                               "memory_mb": _qty(item["usage"].get("memory"))}
                    for item in data.get("items", []) if "usage" in item}
        except Exception as exc:  # noqa: BLE001 - metrics-server 不可用不影响主视图
            self._errors.append({"source": "metrics-server", "error": f"{exc.__class__.__name__}: {str(exc)[:160]}"})
            return {}

    def _volcano(self) -> dict:
        _, custom = self._clients()
        out = {"queues": [], "podgroups": {"total": 0, "by_phase": {}}}
        if custom is None:
            return out
        try:
            qdata = custom.list_cluster_custom_object("scheduling.volcano.sh", "v1beta1", "queues")
            for item in qdata.get("items", []):
                if "usage" in item and "spec" not in item and "status" not in item:
                    continue
                spec = item.get("spec") or {}
                st = item.get("status") or {}
                out["queues"].append({
                    "name": (item.get("metadata") or {}).get("name", ""),
                    "state": st.get("state", "Open"),
                    "weight": spec.get("weight", 1),
                    "reclaimable": bool(spec.get("reclaimable", True)),
                    "capability": spec.get("capability") or {},
                    "allocated": st.get("allocated") or {},
                    "running": int(st.get("running", 0) or 0),
                    "pending": int(st.get("pending", 0) or 0),
                    "inqueue": int(st.get("inqueue", 0) or 0),
                })
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status", None) not in (404, 403):
                log.debug("volcano queues query skipped: %s", exc)
        try:
            pgdata = custom.list_cluster_custom_object("scheduling.volcano.sh", "v1beta1", "podgroups")
            phases: dict[str, int] = defaultdict(int)
            total = 0
            for item in pgdata.get("items", []):
                if "usage" in item and "spec" not in item and "status" not in item:
                    continue
                total += 1
                phase = str((item.get("status") or {}).get("phase") or "Unknown")
                phases[phase] += 1
            out["podgroups"] = {"total": total, "by_phase": dict(phases)}
        except Exception as exc:  # noqa: BLE001
            log.debug("volcano podgroups query skipped: %s", exc)
        return out

    def _cluster_services(self) -> list[dict]:
        core, _ = self._clients()
        if not hasattr(core, "list_service_for_all_namespaces"):
            return []
        known_roles = {
            ("ptp", "postgres"): "postgresql",
            ("imp", "postgres"): "postgresql",
            ("imp", "redis"): "redis",
            ("ptp", "minio"): "object-storage (s3)",
            ("imp", "rustfs"): "object-storage (s3)",
            ("ptp", "registry"): "container-registry",
            ("ptp", "label-studio"): "annotation (label-studio)",
            ("imp", "litellm"): "llm-gateway",
            ("ocsr-demo", "backend-service"): "ocsr-engine",
            ("volcano-system", "volcano-scheduler-service"): "batch-scheduler (volcano)",
            ("kube-system", "hami-scheduler"): "vgpu-scheduler (hami)",
            ("kube-system", "metrics-server"): "metrics-server",
            ("bp-online", "ocsr-api"): "biopulse-api",
            ("bp-online", "release-controller"): "biopulse-release-controller",
            ("bp-online", "decimer-ocsr"): "biopulse-decimer-ocsr",
            ("bp-online", "triton-ocsr"): "biopulse-triton",
            ("bp-online", "web"): "biopulse-web",
        }
        try:
            svcs = list(core.list_service_for_all_namespaces().items)
        except Exception:  # noqa: BLE001
            return []
        rows: list[dict] = []
        for s in svcs:
            ns = getattr(s.metadata, "namespace", "") or ""
            name = getattr(s.metadata, "name", "") or ""
            role = known_roles.get((ns, name))
            if role is None and not ns.startswith("bp-"):
                continue
            ports = []
            node_ports = []
            for p in getattr(s.spec, "ports", None) or []:
                ports.append(int(p.port))
                if getattr(p, "node_port", None):
                    node_ports.append(int(p.node_port))
            rows.append({
                "namespace": ns,
                "name": name,
                "role": role or "biopulse-service",
                "type": getattr(s.spec, "type", "ClusterIP") or "ClusterIP",
                "cluster_ip": getattr(s.spec, "cluster_ip", None),
                "ports": ports,
                "node_ports": node_ports,
            })
        rows.sort(key=lambda r: (0 if r["namespace"].startswith("bp-") else 1, r["namespace"], r["name"]))
        return rows

    def collect(self) -> dict:
        self._errors = []
        core, _ = self._clients()
        nodes = list(core.list_node().items)
        try:
            pods = list(core.list_pod_for_all_namespaces().items)
        except Exception as exc:  # noqa: BLE001
            pods = []
            self._errors.append({"source": "pods", "error": f"{exc.__class__.__name__}: {str(exc)[:160]}"})
        try:
            namespaces = [n.metadata.name for n in core.list_namespace().items]
        except Exception as exc:  # noqa: BLE001
            namespaces = sorted({getattr(p.metadata, "namespace", "") for p in pods if p.metadata.namespace})
            self._errors.append({"source": "namespaces", "error": f"{exc.__class__.__name__}: {str(exc)[:160]}"})
        try:
            quotas = list(core.list_resource_quota_for_all_namespaces().items)
        except Exception as exc:  # noqa: BLE001
            quotas = []
            self._errors.append({"source": "quotas", "error": f"{exc.__class__.__name__}: {str(exc)[:160]}"})
        metrics = self._metrics()

        by_node: dict[str, list] = defaultdict(list)
        phase_counts: dict[str, int] = defaultdict(int)
        pod_restarts = 0
        problems: list[dict] = []
        ns_stats: dict[str, dict] = {ns: {"name": ns, "pods": 0, "running": 0, "pending": 0, "failed": 0,
                                          "succeeded": 0, "cpu_requested": 0.0, "memory_mb_requested": 0.0,
                                          "gpu_requested": 0.0} for ns in namespaces}
        for pod in pods:
            phase = _pod_phase(pod)
            phase_counts[phase] += 1
            ns = getattr(pod.metadata, "namespace", "") or ""
            st = ns_stats.setdefault(ns, {"name": ns, "pods": 0, "running": 0, "pending": 0, "failed": 0,
                                          "succeeded": 0, "cpu_requested": 0.0, "memory_mb_requested": 0.0,
                                          "gpu_requested": 0.0})
            st["pods"] += 1
            if phase == "Running":
                st["running"] += 1
            elif phase == "Pending":
                st["pending"] += 1
            elif phase == "Failed":
                st["failed"] += 1
            elif phase == "Succeeded":
                st["succeeded"] += 1
            if phase not in ("Succeeded", "Failed"):
                cpu, mem, gpu = _pod_requests(pod)
                st["cpu_requested"] += cpu
                st["memory_mb_requested"] += mem
                st["gpu_requested"] += gpu
                node = getattr(getattr(pod, "spec", None), "node_name", None)
                if node:
                    by_node[node].append((pod, cpu, mem, gpu))
            for cs in getattr(getattr(pod, "status", None), "container_statuses", None) or []:
                pod_restarts += int(getattr(cs, "restart_count", 0) or 0)
            prob = _pod_problem(pod)
            if prob:
                problems.append(prob)

        node_rows = []
        for n in nodes:
            name = n.metadata.name
            labels = n.metadata.labels or {}
            alloc = n.status.allocatable or {}
            cap = n.status.capacity or {}
            roles = sorted(k.split("/", 1)[1] for k in labels if k.startswith("node-role.kubernetes.io/"))
            ready = next((c.status == "True" for c in (n.status.conditions or []) if c.type == "Ready"), False)
            addresses = {a.type: a.address for a in (n.status.addresses or [])}
            scheduled = by_node.get(name, [])
            cpu_req = sum(x[1] for x in scheduled)
            mem_req = sum(x[2] for x in scheduled)
            gpu_req = sum(x[3] for x in scheduled)
            physical, slots, hami_model, hami_mem = _hami_node_gpus(n.metadata.annotations or {})
            gpu_alloc = _qty(alloc.get("nvidia.com/gpu"))
            node_rows.append({
                "name": name, "ready": ready, "roles": roles,
                "unschedulable": bool(getattr(n.spec, "unschedulable", False)),
                "internal_ip": addresses.get("InternalIP"),
                "os_image": getattr(n.status.node_info, "os_image", ""),
                "kernel": getattr(n.status.node_info, "kernel_version", ""),
                "container_runtime": getattr(n.status.node_info, "container_runtime_version", ""),
                "age_s": _age_s(n.metadata.creation_timestamp, self._now),
                "cpu": {"capacity": _qty(cap.get("cpu")), "allocatable": _qty(alloc.get("cpu")),
                        "requested": round(cpu_req, 3),
                        "used": metrics.get(name, {}).get("cpu")},
                "memory_mb": {"capacity": _qty(cap.get("memory")), "allocatable": _qty(alloc.get("memory")),
                              "requested": round(mem_req, 1),
                              "used": metrics.get(name, {}).get("memory_mb")},
                "pods": {"capacity": int(_qty(cap.get("pods"))), "allocatable": int(_qty(alloc.get("pods"))),
                         "count": len(scheduled)},
                "gpu": {"product": labels.get("gpu.product") or labels.get("nvidia.com/gpu.product") or hami_model,
                        "hardware_model": hami_model or labels.get("nvidia.com/gpu.product", ""),
                        "physical": physical or (1 if gpu_alloc > 0 else 0),
                        "slots": slots or int(gpu_alloc), "allocatable": gpu_alloc,
                        "requested": round(gpu_req, 3), "memory_mb": hami_mem},
                "taints": [{"key": t.key, "value": t.value, "effect": t.effect} for t in (n.spec.taints or [])],
            })

        ns_rows = sorted(ns_stats.values(), key=lambda x: (-x["pods"], x["name"]))
        for r in ns_rows:
            for k in ("cpu_requested", "memory_mb_requested", "gpu_requested"):
                r[k] = round(r[k], 3)
        quota_rows = [{"namespace": q.metadata.namespace, "name": q.metadata.name,
                       "hard": getattr(q.status, "hard", None) or {}, "used": getattr(q.status, "used", None) or {}}
                      for q in quotas]
        problems.sort(key=lambda p: (p["phase"] not in ("Failed", "Unknown"), -p["restarts"]))
        ready_nodes = sum(1 for n in node_rows if n["ready"])
        total_cpu = sum(n["cpu"]["allocatable"] for n in node_rows)
        total_mem = sum(n["memory_mb"]["allocatable"] for n in node_rows)
        cpu_used = sum(n["cpu"]["used"] for n in node_rows if n["cpu"]["used"] is not None) if metrics else None
        mem_used = (sum(n["memory_mb"]["used"] for n in node_rows
                        if n["memory_mb"]["used"] is not None) if metrics else None)
        volcano = self._volcano()
        services = self._cluster_services()
        return {
            "sources": [self.name],
            "errors": self._errors,
            "nodes": node_rows,
            "namespaces": ns_rows,
            "quotas": quota_rows,
            "volcano": volcano,
            "services": services,
            "pods": {"total": len(pods), "running": phase_counts.get("Running", 0),
                     "pending": phase_counts.get("Pending", 0), "failed": phase_counts.get("Failed", 0),
                     "succeeded": phase_counts.get("Succeeded", 0), "restarts": pod_restarts,
                     "problems": problems[:30]},
            "totals": {"nodes": len(node_rows), "ready": ready_nodes,
                       "cpu_cores": round(total_cpu, 3),
                       "cpu_requested": round(sum(n["cpu"]["requested"] for n in node_rows), 3),
                       "cpu_used": None if cpu_used is None else round(cpu_used, 3),
                       "memory_mb": round(total_mem, 1),
                       "memory_requested": round(sum(n["memory_mb"]["requested"] for n in node_rows), 1),
                       "memory_used": None if mem_used is None else round(mem_used, 1),
                       "pods": len(pods), "pods_running": phase_counts.get("Running", 0),
                       "pods_pending": phase_counts.get("Pending", 0), "pods_failed": phase_counts.get("Failed", 0),
                       "pods_problem": len(problems), "restarts": pod_restarts,
                       "gpu_physical": sum(n["gpu"]["physical"] for n in node_rows),
                       "gpu_slots": sum(n["gpu"]["slots"] for n in node_rows),
                       "gpu_requested": round(sum(n["gpu"]["requested"] for n in node_rows), 3)},
        }


def cluster_sources_from_env() -> list:
    """`K8S_CLUSTER_SOURCE=1` → 真实 K8s 总览；懒加载，失败在 API 响应 errors 中展示。"""
    if os.environ.get("K8S_CLUSTER_SOURCE") != "1":
        return []
    return [KubernetesClusterSource()]


def collect_cluster(sources: list) -> dict:
    """合并多个 K8s 总览源；单源时原样返回，保持字段完整。"""
    empty = {"sources": [], "errors": [], "nodes": [], "namespaces": [], "quotas": [],
             "volcano": {"queues": [], "podgroups": {"total": 0, "by_phase": {}}},
             "services": [],
             "pods": {"total": 0, "running": 0, "pending": 0, "failed": 0, "succeeded": 0, "restarts": 0,
                      "problems": []}, "totals": {}}
    if not sources:
        return empty
    if len(sources) == 1:
        try:
            part = sources[0].collect()
            part.setdefault("sources", [sources[0].name])
            part.setdefault("errors", [])
            return part
        except Exception as exc:  # noqa: BLE001
            empty["errors"].append({"source": getattr(sources[0], "name", "kubernetes"),
                                    "error": f"{exc.__class__.__name__}: {str(exc)[:200]}"})
            return empty
    out = empty
    for s in sources:
        try:
            part = s.collect()
            out["sources"].extend(part.get("sources", [getattr(s, "name", "kubernetes")]))
            out["errors"].extend(part.get("errors", []))
            for k in ("nodes", "namespaces", "quotas", "services"):
                out[k].extend(part.get(k, []))
            if part.get("volcano", {}).get("queues"):
                out["volcano"]["queues"].extend(part["volcano"]["queues"])
            if not out["totals"] and part.get("totals"):
                out["totals"] = part["totals"]
            if part.get("pods"):
                p = part["pods"]
                for k in ("total", "running", "pending", "failed", "succeeded", "restarts"):
                    out["pods"][k] = out["pods"].get(k, 0) + int(p.get(k, 0) or 0)
                out["pods"]["problems"].extend(p.get("problems", []))
        except Exception as exc:  # noqa: BLE001
            out["errors"].append({"source": getattr(s, "name", "kubernetes"),
                                  "error": f"{exc.__class__.__name__}: {str(exc)[:200]}"})
    return out


def sources_from_env() -> list[GpuSource]:
    """PROM_URL → DCGM；GPU_NVML_SOURCE=1 → nvidia-smi；GPU_K8S_SOURCE=1 → K8s/HAMi；GPU_INVENTORY → 静态。"""
    out: list[GpuSource] = []
    if os.environ.get("PROM_URL"):
        out.append(PrometheusGpuSource(os.environ["PROM_URL"]))
    if os.environ.get("GPU_NVML_SOURCE") == "1":
        out.append(NvmlGpuSource())
    if os.environ.get("GPU_K8S_SOURCE") == "1":
        try:
            out.append(KubernetesGpuSource())
        except Exception:  # noqa: BLE001  pragma: no cover
            log.warning("kubernetes gpu source unavailable", exc_info=True)
    if os.environ.get("GPU_INVENTORY"):
        out.append(StaticGpuSource(json.loads(os.environ["GPU_INVENTORY"])))
    return out

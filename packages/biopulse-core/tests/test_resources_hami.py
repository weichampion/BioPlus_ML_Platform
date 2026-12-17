"""HAMi 监控：每张卡和每个 Pod 的实际显存 / 利用率，并入 K8s 的分配表。"""
# ruff: noqa: E501  （指标样例照抄真实输出，不折行）

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from biopulse_core.resources import HamiMonitorSource, collect, parse_prom_text

METRICS = """# HELP hami_host_gpu_memory_used_bytes x
hami_host_gpu_memory_used_bytes{device_index="0",device_type="NVIDIA-NVIDIA GeForce RTX 3090",device_uuid="GPU-a",node="llmsever",zone="vGPU"} 1.883275264e+10
hami_host_gpu_utilization_ratio{device_index="0",device_type="NVIDIA-NVIDIA GeForce RTX 3090",device_uuid="GPU-a",node="llmsever",zone="vGPU"} 99
hami_vgpu_memory_used_bytes{container="run",device_uuid="GPU-a",namespace="bp-dev",pod="arb-run-1-x",vdevice_index="0",zone="vGPU"} 9.024309248e+09
hami_vgpu_memory_limit_bytes{container="run",device_uuid="GPU-a",namespace="bp-dev",pod="arb-run-1-x",vdevice_index="0",zone="vGPU"} 1.2884901888e+10
hami_container_device_utilization_ratio{container="run",device_uuid="GPU-a",namespace="bp-dev",pod="arb-run-1-x",vdevice_index="0",zone="vGPU"} 97
hami_build_info{version="v2"} 1
not a metric line
"""


def _api(pods):
    register = json.dumps([{"id": "GPU-a", "count": 10, "devmem": 24576, "type": "NVIDIA-NVIDIA GeForce RTX 3090"}])
    node = SimpleNamespace(metadata=SimpleNamespace(name="llmsever", annotations={"hami.io/node-nvidia-register": register}))
    return SimpleNamespace(list_node=lambda: SimpleNamespace(items=[node]),
                           list_namespaced_pod=lambda ns, label_selector: SimpleNamespace(items=pods))


def _plugin(ip, phase="Running"):
    return SimpleNamespace(spec=SimpleNamespace(node_name="llmsever"), status=SimpleNamespace(pod_ip=ip, phase=phase))


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_parse_prom_text_reads_labels_and_values():
    rows = parse_prom_text(METRICS)
    assert ("hami_host_gpu_utilization_ratio", 99.0) in [(m, v) for m, _, v in rows]
    assert rows[0][1]["device_type"] == "NVIDIA-NVIDIA GeForce RTX 3090"


def test_hami_source_reads_each_node_by_pod_ip():
    seen = []

    def handler(req):
        seen.append(req.url.host)
        return httpx.Response(200, text=METRICS)

    out = HamiMonitorSource(_api([_plugin("10.0.0.5"), _plugin(None), _plugin("10.0.0.6", "Pending")]), _client(handler)).collect()
    assert seen == ["10.0.0.5"]                       # 没有 IP 或没在运行的跳过
    [dev] = out["devices"]
    assert dev["node"] == "llmsever" and dev["model"] == "NVIDIA GeForce RTX 3090"
    assert dev["util_pct"] == 99 and dev["mem_total_mb"] == 24576 and round(dev["mem_used_mb"]) == 17960
    u = out["usage"]["bp-dev/arb-run-1-x"]
    assert round(u["mem_used_mb"]) == 8606 and u["mem_limit_mb"] == 12288 and u["util_pct"] == 97


def test_hami_source_fails_only_when_no_node_answers():
    with pytest.raises(RuntimeError, match="读不到 HAMi 监控"):
        HamiMonitorSource(_api([_plugin("10.0.0.5")]), _client(lambda r: httpx.Response(503))).collect()


def test_collect_merges_actual_usage_into_allocations():
    class Alloc:
        name = "kubernetes"

        def collect(self):
            return {"allocations": [{"namespace": "bp-dev", "pod": "arb-run-1-x", "gpumem_mb": 12288},
                                    {"namespace": "llm-serving", "pod": "other", "gpumem_mb": 2048}]}

    class Usage:
        name = "hami"

        def collect(self):
            return {"devices": [], "usage": {"bp-dev/arb-run-1-x": {"mem_used_mb": 8606.0, "util_pct": 97}}}

    out = collect([Alloc(), Usage()])
    a, b = out["allocations"]
    assert (a["mem_used_mb"], a["util_pct"]) == (8606.0, 97)
    assert "mem_used_mb" not in b                    # 没有监控数据的保持原样，页面显示“—”
    assert out["sources"] == ["kubernetes", "hami"]

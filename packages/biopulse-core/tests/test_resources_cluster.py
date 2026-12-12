"""K8s 集群总览（管理员资源页）在假 API 对象上的聚合逻辑。"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

from biopulse_core.resources import KubernetesClusterSource, _qty


def _res(cpu="0", mem="0", gpu=None):
    req = {"cpu": cpu, "memory": mem}
    if gpu is not None:
        req["nvidia.com/gpu"] = gpu
    return SimpleNamespace(requests=req, limits={})


def _node(name, *, gpu=0, hami=None, role=None):
    labels = {"gpu.product": "rtx3090"} if gpu else {}
    if role:
        labels[f"node-role.kubernetes.io/{role}"] = ""
    ann = {"hami.io/node-nvidia-register": hami} if hami else {}
    return SimpleNamespace(
        metadata=SimpleNamespace(name=name, labels=labels, annotations=ann,
                                 creation_timestamp=dt.datetime.now(dt.UTC) - dt.timedelta(days=2)),
        spec=SimpleNamespace(unschedulable=False, taints=[]),
        status=SimpleNamespace(
            allocatable={"cpu": "24", "memory": "49143396Ki", "nvidia.com/gpu": str(gpu), "pods": "110"},
            capacity={"cpu": "24", "memory": "49245796Ki", "nvidia.com/gpu": str(gpu), "pods": "110"},
            conditions=[SimpleNamespace(type="Ready", status="True")],
            addresses=[SimpleNamespace(type="InternalIP", address=f"10.0.0.{1 if name == 'llm1' else 2}")],
            node_info=SimpleNamespace(os_image="Ubuntu", kernel_version="6.8", container_runtime_version="containerd"),
        ),
    )


def _pod(ns, name, node, cpu, mem, gpu=None, phase="Running", reason=None, restarts=0):
    waiting = SimpleNamespace(reason=reason) if reason else None
    return SimpleNamespace(
        metadata=SimpleNamespace(namespace=ns, name=name, creation_timestamp=dt.datetime.now(dt.UTC)),
        spec=SimpleNamespace(node_name=node, containers=[SimpleNamespace(resources=_res(cpu, mem, gpu))]),
        status=SimpleNamespace(phase=phase, reason=reason, message="",
                               container_statuses=[SimpleNamespace(restart_count=restarts,
                                                                   state=SimpleNamespace(waiting=waiting))]),
    )


class FakeCore:
    def __init__(self) -> None:
        self.nodes = [
            _node("llm1"),
            _node("llmsever", gpu=10, role="control-plane",
                  hami='[{"count":10,"devmem":24576,"type":"NVIDIA GeForce RTX 3090"}]'),
        ]
        self.pods = [
            _pod("imp", "backend", "llmsever", "500m", "1Gi", "1"),
            _pod("imp", "broken", "llm1", "1", "2Gi", phase="Pending", reason="CrashLoopBackOff", restarts=7),
            _pod("kube-system", "done", "llmsever", "0", "0", phase="Succeeded"),
        ]
        self.quotas = [SimpleNamespace(metadata=SimpleNamespace(namespace="imp", name="quota"),
                                       status=SimpleNamespace(hard={"cpu": "8"}, used={"cpu": "1"}))]

    def list_node(self):
        return SimpleNamespace(items=self.nodes)

    def list_pod_for_all_namespaces(self):
        return SimpleNamespace(items=self.pods)

    def list_namespace(self):
        return SimpleNamespace(items=[SimpleNamespace(metadata=SimpleNamespace(name="imp")),
                                      SimpleNamespace(metadata=SimpleNamespace(name="kube-system"))])

    def list_resource_quota_for_all_namespaces(self):
        return SimpleNamespace(items=self.quotas)


class FakeCustom:
    def list_cluster_custom_object(self, group, version, plural):
        return {"items": [{"metadata": {"name": "llmsever"},
                           "usage": {"cpu": "610m", "memory": "33267Mi"}}]}


def test_kubernetes_cluster_source_aggregates_two_nodes():
    src = KubernetesClusterSource(core_api=FakeCore(), custom_api=FakeCustom())
    out = src.collect()
    assert [n["name"] for n in out["nodes"]] == ["llm1", "llmsever"]
    assert out["totals"]["nodes"] == 2 and out["totals"]["ready"] == 2
    assert out["totals"]["pods"] == 3 and out["totals"]["pods_running"] == 1
    assert out["totals"]["pods_problem"] == 1 and out["totals"]["restarts"] == 7
    llm1, llmsever = out["nodes"]
    assert llm1["gpu"]["slots"] == 0 and llmsever["gpu"]["slots"] == 10
    assert llmsever["gpu"]["physical"] == 1 and llmsever["gpu"]["product"] == "rtx3090"
    assert llmsever["gpu"]["requested"] == 1
    assert llmsever["cpu"]["used"] == 0.61 and round(llmsever["memory_mb"]["used"]) == 33267
    assert llmsever["pods"]["count"] == 1 and llm1["pods"]["count"] == 1
    assert out["pods"]["problems"][0]["reason"] == "CrashLoopBackOff"
    ns = {n["name"]: n for n in out["namespaces"]}
    assert ns["imp"]["pods"] == 2 and ns["imp"]["running"] == 1 and ns["imp"]["gpu_requested"] == 1
    assert out["quotas"][0]["hard"] == {"cpu": "8"}
    assert out["errors"] == []


def test_quantity_parsing_for_cpu_and_memory():
    assert _qty("500m") == 0.5 and _qty("2") == 2.0
    assert _qty("1Gi") == 1024 and round(_qty("49143396Ki")) == 47992

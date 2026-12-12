"""Airflow 阶段 → gpu-arbiter（13 号机显存仲裁器）的 managed 作业。

与 KubernetesPodOperator 的区别：Pod 不由 Airflow 直接创建，而是先向仲裁器申请显存（按 MB），
排到后由仲裁器创建 K8s Job（钉到 llm1、注入 nvidia.com/gpumem、GPU_ARBITER_LEASE_ID 等）。
- 更高优先级（在线推理模型 / 已审批加急作业）需要显存时，仲裁器删除 Job → 容器 SIGTERM →
  TrainingRunner 在 grace 内 checkpoint、退出码 3 → 仲裁器自动以同一 holder 重新排队 → 续训。
  这一切发生在同一个 Airflow task 内部，不消耗 Airflow retries。
- 阶段输出：CLI 最后一行 JSON（与 /airflow/xcom/return.json 相同内容）经仲裁器日志接口取回，作为 XCom 返回。

为什么不用 Volcano 做这件事：集群的 GPU 由 HAMi 管理（nvidia.com/gpumem 由 hami-scheduler 记账并写设备绑定注解），
Volcano 既看不到 gpumem，也无法完成 HAMi 设备绑定（实测 Allocate 失败），见 docs/architecture/gpu-arbiter.md。
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import httpx

ARBITER_URL = os.environ.get("GPU_ARBITER_URL", "http://llm-router-n13.llm-serving.svc.cluster.local:18000")
TERMINAL_OK = {"completed"}


class ArbiterStageError(RuntimeError):
    pass


def holder_id(stage: str, run_id: str) -> str:
    """稳定的持有者 ID：同一 DAG run 的同一阶段（含 Airflow 重试）复用，仲裁器据此幂等与统计抢占次数"""
    return re.sub(r"[^a-z0-9-]+", "-", f"bp-{stage}-{run_id}".lower()).strip("-")[:50]


def pod_template(*, image: str, command: list[str], args: list[str], labels: dict, env: dict[str, str],
                 env_from: list[dict] | None = None, volumes: list[dict] | None = None,
                 volume_mounts: list[dict] | None = None, service_account: str | None = None,
                 requests: dict | None = None, limits: dict | None = None,
                 annotations: dict | None = None, restricted: bool = True, run_as_user: int = 1000) -> dict:
    """GPU 字段（nvidia.com/gpu、gpumem）、nodeSelector、priorityClass、terminationGracePeriod 由仲裁器注入。

    restricted=True：满足 bp-training-* 命名空间的 PodSecurity `restricted`（00-namespaces.yaml）——
    非 root、禁止提权、drop ALL、seccomp RuntimeDefault；同时不能用 hostPath（数据走 PVC / 对象存储）。"""
    spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "containers": [{
            "name": "base", "image": image, "imagePullPolicy": "IfNotPresent",
            "command": command, "args": args,
            "env": [{"name": k, "value": str(v)} for k, v in env.items()]
                   + [{"name": "POD_NAMESPACE", "valueFrom": {"fieldRef": {"fieldPath": "metadata.namespace"}}},
                      {"name": "NODE_NAME", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}}],
            "envFrom": env_from or [],
            "resources": {"requests": requests or {"cpu": "4", "memory": "16Gi"},
                          "limits": limits or {"cpu": "8", "memory": "24Gi"}},
            "volumeMounts": volume_mounts or [],
        }],
        "volumes": volumes or [],
    }
    if restricted:
        spec["securityContext"] = {"runAsNonRoot": True, "runAsUser": run_as_user, "runAsGroup": run_as_user,
                                   "fsGroup": run_as_user, "seccompProfile": {"type": "RuntimeDefault"}}
        spec["containers"][0]["securityContext"] = {"allowPrivilegeEscalation": False,
                                                    "capabilities": {"drop": ["ALL"]}}
    if service_account:
        spec["serviceAccountName"] = service_account
    return {"metadata": {"labels": labels, "annotations": annotations or {}}, "spec": spec}


def last_json_line(text: str) -> dict:
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {}


def run_stage(*, stage: str, run_id: str, template: dict, gpumem_mb: int, priority: Any = "training-full",
              tenant: str = "default", namespace: str = "bp-training-ocsr", grace_sec: int = 90,
              allow_preempt: bool = False, preemptible: bool = True, node: str | None = None,
              task_type: str | None = None, poll_s: float = 10,
              timeout_s: float = 12 * 3600, url: str = ARBITER_URL, client: httpx.Client | None = None,
              log=print) -> dict:
    """提交并等待完成；返回阶段输出 dict。被抢占→续跑在内部完成；最终失败抛 ArbiterStageError（交给 Airflow 重试）

    task_type：仲裁器的任务类型（training / training-bf16 / eval …，见仲裁器 ConfigMap 的 profiles），决定能去哪些节点、偏好哪些节点。
    node："13" / "17" / 节点名，None = 由仲裁器挑。模板挂了已绑定的 local-path PVC 时，仲裁器会自动只在 PV 所在节点调度。
    """
    c = client or httpx.Client(timeout=15, trust_env=False)
    holder = holder_id(stage, run_id)
    body = {"holder": holder, "tenant": tenant, "priority": priority, "gpumem_mb": int(gpumem_mb),
            "namespace": namespace, "pod_template": template, "grace_sec": int(grace_sec),
            "preemptible": bool(preemptible), "allow_preempt": bool(allow_preempt), "resubmit_on_preempt": True,
            "note": f"biopulse {stage} {run_id}", **({"node": node} if node else {}),
            **({"task_type": task_type} if task_type else {})}
    r = c.post(f"{url}/v1/leases", json=body)
    if r.status_code >= 400:
        raise ArbiterStageError(f"submit failed {r.status_code}: {r.text[:300]}")
    log(f"[gpu-arbiter] submitted {holder}: {r.json().get('state')} lease={r.json().get('lease_id')}")
    t0, last = time.monotonic(), None
    while True:
        items = [x for x in c.get(f"{url}/v1/leases").json()["items"] if x["holder"] == holder]
        live = [x for x in items if x["state"] in ("QUEUED", "HELD", "PREEMPTING")]
        cur = max(items, key=lambda x: x["created_at"]) if items else None
        sig = cur and (cur["lease_id"], cur["state"])
        if sig != last and cur:
            log(f"[gpu-arbiter] {holder} attempt={cur.get('attempt')} state={cur['state']} "
                f"{cur.get('blocked') or cur.get('job_name') or cur.get('end_reason') or ''}")
            last = sig
        if not live:
            break
        if time.monotonic() - t0 > timeout_s:
            raise ArbiterStageError(f"{holder} not finished within {timeout_s}s (state={live[0]['state']})")
        time.sleep(poll_s)
    if cur is None:
        raise ArbiterStageError(f"{holder}: lease disappeared")
    logs = c.get(f"{url}/v1/leases/{cur['lease_id']}/logs", params={"tail": 400}).json()
    if cur.get("end_reason") not in TERMINAL_OK:
        raise ArbiterStageError(f"{holder} ended with {cur.get('end_reason')} (exit={logs.get('exit_code')}):\n"
                                + (logs.get("log") or "")[-2000:])
    return last_json_line(logs.get("log", ""))

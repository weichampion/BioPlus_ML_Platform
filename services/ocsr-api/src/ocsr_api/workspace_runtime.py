"""开发环境的运行时（SPEC §17.7 C-32）：一个工作区 = 一个 Job（单 Pod）+ 一个 NodePort Service。

- 要 GPU：向显存仲裁器提交 managed 租约，由它排队、建 Job、注入 gpumem，平台不直接占用显存；
- 不要 GPU：直接在开发命名空间建 Job；
- 空闲回收：Pod 内的 nbserve.py 判断长时间无人使用后正常退出 → Job 完成 → 资源和显存归还；
- 镜像由管理员配置，Pod 的权限由这里固定：非 root、无特权、不挂 K8s token、模型目录只读。
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import httpx

SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
LABEL = "biopulse.ai/workspace"
LAB_PORT = 8889
ACTIVE_LEASE = ("QUEUED", "HELD", "PREEMPTING")
FATAL_WAIT = ("ErrImagePull", "ImagePullBackOff", "InvalidImageName", "CreateContainerConfigError",
              "CreateContainerError", "RunContainerError")


class WorkspaceError(RuntimeError):
    """集群或仲裁器拒绝了请求；message 可直接给管理员看。"""


class Shortage(WorkspaceError):
    """显存 / CPU / 内存不够，且不会马上空出来。"""


def _amount(q: str) -> float:
    """K8s 数量 → 基本单位（核 / 字节）"""
    m = re.fullmatch(r"([\d.]+)([a-zA-Z]*)", str(q))
    scale = {"": 1, "m": 1e-3, "k": 1e3, "M": 1e6, "G": 1e9, "Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40}
    return float(m[1]) * scale[m[2]]


def gpu_shortage(blocked: str, mb: int) -> str | None:
    """仲裁器的排队原因 → 给用户看的“显存不足”；None = 正在腾出显存，等一下就有。

    刚启动（驻留保护 20s）或还在启动中的空闲模型很快会被回收，不算不足。
    """
    m = re.search(r"缺 (\d+)MB；不可回收: (.*)", blocked)
    if not m:
        return None
    holders = [h for h in m[2].split(", ") if h != "无" and "驻留<" not in h]
    if not holders:
        return None
    names = {"其他开发环境" if h.startswith(("lease:ws-", "notebook(")) else h.split("(")[0].removeprefix("lease:")
             for h in holders}
    left = max(0, mb - int(m[1])) / 1024
    hint = f"目前最多还能申请 {int(left * 10) / 10} GB，" if left >= 1 else "目前没有可用显存，"
    return f"显存不足：申请 {mb / 1024:.1f} GB，{hint}占用者：{'、'.join(sorted(names))}"


class WorkspaceRuntime:
    poll_s = 0.7
    lab_transport = None                                 # 测试用：替换访问 Pod 的 HTTP 传输层

    def __init__(self, namespace: str, arbiter_url: str, node: str, public_host: str, *,
                 k8s: httpx.Client | None = None, arbiter: httpx.Client | None = None, idle_s: int = 1800) -> None:
        self.ns, self.node, self.public_host, self.idle_s = namespace, node, public_host, idle_s
        self.k8s = k8s or httpx.Client(
            base_url="https://kubernetes.default.svc", verify=str(SA_DIR / "ca.crt"), timeout=10, trust_env=False)
        self.in_cluster = k8s is None
        self.arb = arbiter or httpx.Client(base_url=arbiter_url.rstrip("/"), timeout=15, trust_env=False)

    # ---------------------------------------------------------------- HTTP
    def _k8s(self, method: str, path: str, ok: tuple[int, ...] = (), **kw) -> dict | None:
        headers = {"Authorization": f"Bearer {(SA_DIR / 'token').read_text()}"} if self.in_cluster else {}
        try:
            r = self.k8s.request(method, path, headers=headers, **kw)
        except httpx.HTTPError as exc:
            raise WorkspaceError(f"K8s API 不可用：{type(exc).__name__}") from exc
        if r.status_code in ok:
            return None
        if r.status_code >= 400:
            raise WorkspaceError(f"K8s 拒绝了请求（{r.status_code}）：{r.json().get('message', '')[:300]}")
        return r.json()

    def _arb(self, method: str, path: str, **kw) -> dict:
        try:
            r = self.arb.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise WorkspaceError(f"显存仲裁器不可用：{type(exc).__name__}") from exc
        if r.status_code >= 400:
            raise WorkspaceError(f"显存仲裁器拒绝了请求（{r.status_code}）：{r.text[:300]}")
        return r.json()

    # ---------------------------------------------------------------- 模板
    def pod_template(self, ws: dict, image: dict) -> dict:
        wid = ws["workspace_id"]
        env = {"HOME": "/home/dev", "USER": "dev", "SHELL": "/bin/bash", "NB_PORT": str(LAB_PORT),
               "NB_TOKEN": ws["access_key"], "NB_EXIT_WHEN_IDLE": str(self.idle_s),
               "NB_EXAMPLES": image["kind"], "OMP_NUM_THREADS": str(ws["cpu"]), "TOKENIZERS_PARALLELISM": "false"}
        res = {"cpu": str(ws["cpu"]), "memory": f"{ws['memory_gb']}Gi"}
        mounts = [("homes", "/home/dev", False, wid), ("models", "/data/models", True, None),
                  ("service", "/opt/notebook", True, None)]
        return {
            "metadata": {"labels": {"app": "workspace", LABEL: wid, "biopulse.ai/tenant": "shared-dev",
                                    "biopulse.ai/workload": "workspace"}},
            "spec": {
                "restartPolicy": "Never", "enableServiceLinks": False, "automountServiceAccountToken": False,
                "terminationGracePeriodSeconds": 60, "nodeSelector": {"kubernetes.io/hostname": self.node},
                "tolerations": [{"key": "node-role.kubernetes.io/control-plane", "operator": "Exists",
                                 "effect": "NoSchedule"}],
                "securityContext": {"runAsNonRoot": True, "runAsUser": 10001, "runAsGroup": 10001,
                                    "seccompProfile": {"type": "RuntimeDefault"}},
                "containers": [{
                    "name": "lab", "image": image["image"], "imagePullPolicy": "IfNotPresent",
                    "workingDir": "/home/dev",
                    "command": ["python3", "-u", "/opt/notebook/nbserve.py"],
                    "env": [{"name": k, "value": v} for k, v in env.items()],
                    "ports": [{"name": "lab", "containerPort": LAB_PORT}, {"name": "health", "containerPort": 8000}],
                    "readinessProbe": {"httpGet": {"path": "/health", "port": 8000}, "periodSeconds": 5,
                                       "timeoutSeconds": 3, "failureThreshold": 6},
                    "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                    # 内存按一半预留：开发环境多数时间用不满
                    "resources": {"requests": {"cpu": res["cpu"], "memory": f"{max(1, ws['memory_gb'] // 2)}Gi"},
                                  "limits": res},
                    "volumeMounts": [{"name": n, "mountPath": m, "readOnly": ro, **({"subPath": sp} if sp else {})}
                                     for n, m, ro, sp in mounts]
                    + [{"name": "tmp", "mountPath": "/tmp"}, {"name": "shm", "mountPath": "/dev/shm"}],  # noqa: S108
                }],
                "volumes": [{"name": n, "persistentVolumeClaim": {"claimName": f"workspace-{n}", "readOnly": ro}}
                            for n, _, ro, _ in mounts]
                + [{"name": "tmp", "emptyDir": {"sizeLimit": "10Gi"}},
                   {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "1Gi"}}],
            },
        }

    def lab_url(self, wid: str) -> str:
        """集群内访问工作区 Jupyter 服务的地址。"""
        return f"http://{wid}.{self.ns}.svc.cluster.local:{LAB_PORT}"

    # ---------------------------------------------------------------- 动作
    def ensure_service(self, wid: str) -> int:
        path = f"/api/v1/namespaces/{self.ns}/services"
        svc = self._k8s("GET", f"{path}/{wid}", ok=(404,)) or self._k8s("POST", path, json={
            "apiVersion": "v1", "kind": "Service", "metadata": {"name": wid, "labels": {LABEL: wid}},
            "spec": {"type": "NodePort", "selector": {LABEL: wid},
                     "ports": [{"name": "lab", "port": LAB_PORT, "targetPort": LAB_PORT}]}})
        return int(svc["spec"]["ports"][0]["nodePort"])

    def start(self, ws: dict, image: dict) -> bool:
        """返回是否真的新建了 Pod；已在运行时什么都不做。"""
        wid, tpl = ws["workspace_id"], self.pod_template(ws, image)
        if self.states().get(wid, {}).get("state") in ("running", "starting", "queued"):
            return False
        self._require_quota(ws)
        if ws["gpumem_mb"]:
            # 低于使用中的常驻开发环境、高于语音合成；不可抢占：不能把开发者写到一半的内核杀掉
            lease = self._arb("POST", "/v1/leases", json={
                "holder": wid, "tenant": ws["tenant"], "priority": "training-hpo", "gpumem_mb": ws["gpumem_mb"],
                "node": self.node, "namespace": self.ns, "pod_template": tpl, "grace_sec": 60, "preemptible": False,
                "resubmit_on_preempt": False, "note": f"workspace {ws['name']}"})
            self._require_gpu(lease, ws["gpumem_mb"])
            return True
        jobs = f"/apis/batch/v1/namespaces/{self.ns}/jobs"
        old = self._k8s("GET", f"{jobs}/{wid}", ok=(404,))
        if old:
            self._k8s("DELETE", f"{jobs}/{wid}", ok=(404,), json={"propagationPolicy": "Background"})
        tpl["spec"]["priorityClassName"] = "dev"
        self._k8s("POST", jobs, json={
            "apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": wid, "labels": {LABEL: wid}},
            "spec": {"backoffLimit": 0, "ttlSecondsAfterFinished": 600, "template": tpl}})
        return True

    def _require_quota(self, ws: dict) -> None:
        """CPU / 内存配额不足时，K8s 只会让 Job 一直建不出 Pod；提前算清楚并报错。"""
        quotas = self._k8s("GET", f"/api/v1/namespaces/{self.ns}/resourcequotas") or {}
        for q in quotas.get("items", []):
            hard, used = q.get("status", {}).get("hard", {}), q.get("status", {}).get("used", {})
            for key, label, want, unit in (("limits.cpu", "CPU ", ws["cpu"], 1),
                                           ("limits.memory", "内存", ws["memory_gb"], 2**30)):
                if key not in hard:
                    continue
                left = (_amount(hard[key]) - _amount(used.get(key, "0"))) / unit
                if want > left:
                    name = "核" if unit == 1 else "GB"
                    raise Shortage(f"{label}不足：申请 {want} {name}，目前最多还能申请 {max(0, int(left))} {name}")

    def _require_gpu(self, lease: dict, mb: int) -> None:
        """显存不足时撤回申请并报错，不排队；连续两次都不足才算，避开仲裁器调度的瞬间状态。"""
        short = 0
        for _ in range(8):
            if lease["state"] != "QUEUED":
                return
            why = gpu_shortage(str(lease.get("blocked") or ""), mb)
            short = short + 1 if why else 0
            if why and short >= 2:
                self._arb("DELETE", f"/v1/leases/{lease['lease_id']}")
                raise Shortage(why)
            time.sleep(self.poll_s)
            lease = self._arb("GET", f"/v1/leases/{lease['lease_id']}")

    def stop(self, wid: str) -> None:
        for lease in self._leases():
            if lease["holder"] == wid and lease["state"] in ACTIVE_LEASE:
                self._arb("DELETE", f"/v1/leases/{lease['lease_id']}")
        self._k8s("DELETE", f"/apis/batch/v1/namespaces/{self.ns}/jobs/{wid}", ok=(404,),
                  json={"propagationPolicy": "Background"})

    def delete(self, wid: str) -> None:
        """删除 Pod 和访问入口；用户文件保留在磁盘上，由管理员另行清理。"""
        self._k8s("DELETE", f"/api/v1/namespaces/{self.ns}/services/{wid}", ok=(404,))
        self.stop(wid)

    def _leases(self) -> list[dict]:
        return self._arb("GET", "/v1/leases").get("items", [])

    # ---------------------------------------------------------------- 状态
    def states(self) -> dict[str, dict]:
        """workspace_id → {state, detail}；不在返回里的就是已停止。"""
        out: dict[str, dict] = {}
        latest: dict[str, dict] = {}
        for lease in sorted(self._leases(), key=lambda x: x.get("created_at") or 0):
            latest[lease["holder"]] = lease
        for wid, lease in latest.items():
            if lease["state"] == "QUEUED":
                out[wid] = {"state": "queued", "detail": "正在腾出显存，请稍候"}
            elif lease["state"] in ACTIVE_LEASE:
                out[wid] = {"state": "starting", "detail": "正在创建 Pod"}
            elif lease.get("end_reason") not in (None, "completed", "released", "job_deleted"):
                out[wid] = {"state": "failed", "detail": str(lease["end_reason"])}
        pods = self._k8s("GET", f"/api/v1/namespaces/{self.ns}/pods", params={"labelSelector": LABEL})
        for pod in sorted((pods or {}).get("items", []), key=lambda p: p["metadata"]["creationTimestamp"]):
            wid, st = pod["metadata"]["labels"][LABEL], pod.get("status", {})
            if pod["metadata"].get("deletionTimestamp"):
                out[wid] = {"state": "stopping", "detail": "正在保存并退出"}
                continue
            conds = {c["type"]: c for c in st.get("conditions") or []}
            if st.get("phase") == "Failed":
                out.setdefault(wid, {"state": "failed", "detail": st.get("message") or "Pod 异常退出"})
            elif st.get("phase") in ("Pending", "Running"):
                cs = (st.get("containerStatuses") or [{}])[0]
                wait = (cs.get("state") or {}).get("waiting") or {}
                if conds.get("Ready", {}).get("status") == "True":
                    out[wid] = {"state": "running", "detail": ""}
                elif wait.get("reason") in FATAL_WAIT:
                    out[wid] = {"state": "failed", "detail": f"{wait['reason']}：{wait.get('message', '')[:200]}"}
                else:
                    why = conds.get("PodScheduled", {})
                    out[wid] = {"state": "starting", "detail": why.get("message", "")[:200]
                                if why.get("status") == "False" else "正在拉取镜像或启动"}
        return out


def runtime_from_env() -> WorkspaceRuntime | None:
    ns = os.environ.get("WORKSPACE_NAMESPACE", "").strip()
    if not ns:
        return None
    return WorkspaceRuntime(ns, os.environ["GPU_ARBITER_URL"], os.environ["WORKSPACE_NODE"],
                            os.environ["WORKSPACE_PUBLIC_HOST"], idle_s=int(os.environ.get("WORKSPACE_IDLE_S", "1800")))

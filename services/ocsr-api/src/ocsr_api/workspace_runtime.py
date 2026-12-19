"""开发环境的运行时（SPEC §17.7 C-32）：一个工作区 = 一个 Job（单 Pod）+ 一个 NodePort Service。

- 要 GPU：向显存仲裁器提交 managed 租约，由它排队、建 Job、注入 gpumem，平台不直接占用显存；
- 不要 GPU：直接在开发命名空间建 Job；
- 空闲回收：Pod 内的 nbserve.py 判断长时间无人使用后正常退出 → Job 完成 → 资源和显存归还；
- 镜像由管理员配置，Pod 的权限由这里固定：非 root、无特权、不挂 K8s token、模型目录只读。
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import httpx

SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
LABEL, RUN_LABEL, START_LABEL = "biopulse.ai/workspace", "biopulse.ai/code-run", "biopulse.ai/start"
LAB_PORT = 8889
SERVICE_START_S = 900                                    # 在线接口从建出 Pod 到就绪最多这么久
TRAINED = ("runs", "/data/trained", True, "trained")    # 训练产出的模型（C-37），所有开发环境和运行只读可见


def shared(run: dict) -> list[tuple]:
    """运行都能看到的只读目录：模型库，加上提交时选的数据集（C-39，17 号机 /data/datasets/<id>）"""
    ds = run["code"].get("dataset")
    return [TRAINED, *([("datasets", ds["dir"], True, ds["id"])] if ds else [])]
PY, RUNJOB = "/opt/notebook/py", "/opt/notebook/runjob.py"
# 不依赖镜像内容的 Python（musl 版解释器 + 自带加载器），见 deploy/workspaces/README.md
BUNDLED_PYTHON = [f"{PY}/lib/ld-musl-x86_64.so.1", "--library-path", f"{PY}/lib", f"{PY}/usr/local/bin/python3.13",
                  "-I", "-u"]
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
             if not h.startswith(("lease:run-", "lease:svc-"))
             else "正式运行" if h.startswith("lease:run-") else "在线接口" for h in holders}
    left = max(0, mb - int(m[1])) / 1024
    hint = f"目前最多还能申请 {int(left * 10) / 10} GB，" if left >= 1 else "目前没有可用显存，"
    return f"显存不足：申请 {mb / 1024:.1f} GB，{hint}占用者：{'、'.join(sorted(names))}"


class StoreRejected(WorkspaceError):
    """代码目录不能提交 / 文件不存在；message 可直接给用户看。"""


class WorkspaceRuntime:
    poll_s = 0.7
    lab_transport = serve_transport = None               # 测试用：替换访问 Pod 的 HTTP 传输层

    def __init__(self, namespace: str, arbiter_url: str, node: str, public_host: str, *,
                 k8s: httpx.Client | None = None, arbiter: httpx.Client | None = None, idle_s: int = 1800,
                 runs: httpx.Client | None = None) -> None:
        self.ns, self.node, self.public_host, self.idle_s = namespace, node, public_host, idle_s
        self.k8s = k8s or httpx.Client(
            base_url="https://kubernetes.default.svc", verify=str(SA_DIR / "ca.crt"), timeout=10, trust_env=False)
        self.in_cluster = k8s is None
        self.arb = arbiter or httpx.Client(base_url=arbiter_url.rstrip("/"), timeout=15, trust_env=False)
        self.runs = runs                                 # 未配置 = 不支持正式运行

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
        return self._pod(ws, image["image"], {LABEL: wid}, env, [("homes", "/home/dev", False, wid), TRAINED], {
            "name": "lab", "workingDir": "/home/dev", "command": ["python3", "-u", "/opt/notebook/nbserve.py"],
            "ports": [{"name": "lab", "containerPort": LAB_PORT}, {"name": "health", "containerPort": 8000}],
            "readinessProbe": {"httpGet": {"path": "/health", "port": 8000}, "periodSeconds": 5,
                               "timeoutSeconds": 3, "failureThreshold": 6}})

    def run_template(self, run: dict) -> dict:
        """正式运行（C-35）：代码和依赖来自快照；开发环境的文件只读可见，供按绝对路径读数据。"""
        env = {"HOME": "/home/dev", "USER": "dev", "PYTHONUNBUFFERED": "1", "PYTHONUSERBASE": "/job/site",
               "PATH": "/job/site/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin",
               "XDG_CACHE_HOME": "/tmp/cache", "HF_HOME": "/tmp/hf", "MPLCONFIGDIR": "/tmp/mpl", "MPLBACKEND": "Agg",  # noqa: S108
               "IPYTHONDIR": "/tmp/ipython", "OMP_NUM_THREADS": str(run["cpu"]), "TOKENIZERS_PARALLELISM": "false",  # noqa: S108
               "RUN_COMMAND": run["command"], "RUN_SMOKE": run["smoke_command"] or "",
               "RUN_MAX_SECONDS": str(run["max_hours"] * 3600)}
        rid, job = run["run_id"], ("runs", "/job", False, f"{run.get('store_id') or run['run_id']}/job")
        env.update(run.get("env") or {})
        if run["code"].get("model_dir"):                 # 用训练好的模型（C-37）
            env["MODEL_DIR"] = run["code"]["model_dir"]
            env["MODEL_FILE"] = run["code"].get("model_file") or ""
        if run["code"].get("input"):
            env["INPUT_FILE"] = f"/job/input/{run['code']['input']}"
        if run["code"].get("dataset"):
            env["DATASET_DIR"] = run["code"]["dataset"]["dir"]
        workdir = run["code"].get("workdir")
        if workdir:
            return self._image_template(run, env, job, workdir)
        if run["workspace_id"]:
            homes = [("homes", "/home/dev", True, run["workspace_id"])]
        else:
            homes, env["HOME"] = [], "/tmp"  # noqa: S108
        return self._pod(run, run["image"], {RUN_LABEL: rid}, env, [*homes, job, *shared(run)],
                         {"name": "run", "workingDir": "/job/work",
                          "command": ["python3", "-u", "/opt/notebook/runjob.py"]})

    def _image_template(self, run: dict, env: dict, job: tuple, workdir: str) -> dict:
        """代码包自带的镜像（C-36）：环境变量以镜像为准；镜像的工作目录先复制到可写的结果目录，再挂回原路径。"""
        for k in ("PATH", "PYTHONUSERBASE"):
            del env[k]
        env.update(HOME="/tmp", RUN_SEEDED="1", RUN_WORKDIR=workdir)  # noqa: S108
        work = f"{job[3]}/work"
        # 参考平台的基础镜像约定把结果写到 /work
        extra = [("runs", "/work", False, f"{work}/outputs")] if run["code"].get("ptp_workdir") else []
        if extra and "MODEL_DIR" in env:                 # 同一约定里，推理节点从这里拿上游的模型
            env["PTP_INPUT_JSON"] = json.dumps({"mode": "infer", "model": env["MODEL_DIR"],
                                                **({"input": env["INPUT_FILE"]} if "INPUT_FILE" in env else {})})
        mounts = [job, *shared(run), ("runs", workdir, False, work), *extra]
        tpl = self._pod(run, run["image"], {RUN_LABEL: run["run_id"]}, env, mounts,
                        {"name": "run", "workingDir": workdir, "command": [*BUNDLED_PYTHON, RUNJOB]})
        main = tpl["spec"]["containers"][0]
        tpl["spec"]["initContainers"] = [{
            **main, "name": "seed", "workingDir": "/", "command": [*BUNDLED_PYTHON, RUNJOB, "seed", workdir],
            "volumeMounts": [m for m in main["volumeMounts"] if m["mountPath"] not in (workdir, "/work")]}]
        return tpl

    def _pod(self, spec: dict, image: str, labels: dict, env: dict, data: list, container: dict) -> dict:
        res = {"cpu": str(spec["cpu"]), "memory": f"{spec['memory_gb']}Gi"}
        mounts = [*data, ("models", "/data/models", True, None), ("service", "/opt/notebook", True, None)]
        if not spec.get("gpumem_mb"):
            # 节点默认用 nvidia 运行时，CUDA / PyTorch 基础镜像自带 NVIDIA_VISIBLE_DEVICES=all：不要 GPU 的 Pod
            # 不屏蔽就能绕过 HAMi 看到整张卡。放在最后，用户的 env 盖不掉；要 GPU 的由 HAMi 指定卡
            env = {**env, "NVIDIA_VISIBLE_DEVICES": "void"}
        return {
            "metadata": {"labels": {"app": "code-run" if RUN_LABEL in labels else "workspace", **labels,
                                    "biopulse.ai/tenant": "shared-dev", "biopulse.ai/workload": "workspace"}},
            "spec": {
                "restartPolicy": "Never", "enableServiceLinks": False, "automountServiceAccountToken": False,
                "terminationGracePeriodSeconds": 60, "nodeSelector": {"kubernetes.io/hostname": self.node},
                "tolerations": [{"key": "node-role.kubernetes.io/control-plane", "operator": "Exists",
                                 "effect": "NoSchedule"}],
                "securityContext": {"runAsNonRoot": True, "runAsUser": 10001, "runAsGroup": 10001,
                                    "seccompProfile": {"type": "RuntimeDefault"}},
                "containers": [{
                    **container, "image": image, "imagePullPolicy": "IfNotPresent",
                    "env": [{"name": k, "value": v} for k, v in env.items()],
                    "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                    # 内存按一半预留：开发环境多数时间用不满
                    "resources": {"requests": {"cpu": res["cpu"], "memory": f"{max(1, spec['memory_gb'] // 2)}Gi"},
                                  "limits": res},
                    "volumeMounts": [{"name": n, "mountPath": m, "readOnly": ro, **({"subPath": sp} if sp else {})}
                                     for n, m, ro, sp in mounts]
                    + [{"name": "tmp", "mountPath": "/tmp"}, {"name": "shm", "mountPath": "/dev/shm"}],  # noqa: S108
                }],
                "volumes": [{"name": n, "persistentVolumeClaim": {"claimName": f"workspace-{n}", "readOnly": ro}}
                            for n, ro in {n: all(m[2] for m in mounts if m[0] == n) for n, *_ in mounts}.items()]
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
        # 低于使用中的常驻开发环境、高于语音合成；不可抢占：不能把开发者写到一半的内核杀掉
        lease = self._submit(wid, ws, tpl, LABEL, f"workspace {ws['name']}")
        if lease:
            self._require_gpu(lease, ws["gpumem_mb"])
        return True

    def _submit(self, name: str, spec: dict, tpl: dict, label: str, note: str) -> dict | None:
        """要 GPU：交给仲裁器排队和建 Job，返回租约；不要 GPU：直接建 Job。"""
        if spec["gpumem_mb"]:
            return self._arb("POST", "/v1/leases", json={
                "holder": name, "tenant": spec["tenant"], "priority": "training-hpo", "gpumem_mb": spec["gpumem_mb"],
                "node": self.node, "namespace": self.ns, "pod_template": tpl, "grace_sec": 60, "preemptible": False,
                "resubmit_on_preempt": False, "note": note})
        jobs = f"/apis/batch/v1/namespaces/{self.ns}/jobs"
        if self._k8s("GET", f"{jobs}/{name}", ok=(404,)):
            self._k8s("DELETE", f"{jobs}/{name}", ok=(404,), json={"propagationPolicy": "Background"})
        tpl["spec"]["priorityClassName"] = "dev"
        self._k8s("POST", jobs, json={
            "apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name, "labels": {label: name}},
            "spec": {"backoffLimit": 0, "ttlSecondsAfterFinished": 600, "template": tpl}})
        return None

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

    # ---------------------------------------------------------------- 正式运行（C-35）
    def start_run(self, run: dict) -> None:
        """显存不够时由仲裁器排队，不报错；CPU / 内存配额不够则直接报错。"""
        self._require_quota(run)
        self._submit(run["run_id"], run, self.run_template(run), RUN_LABEL, f"code run {run['name']}")

    def run_state(self, run: dict) -> tuple[str, str]:
        """(queued | starting | running | gone, 说明)；gone = 集群里已经没有这个运行"""
        rid, reason = run["run_id"], ""
        if run["gpumem_mb"]:
            mine = [x for x in self._leases() if x["holder"] == rid]
            lease = max(mine, key=lambda x: x.get("created_at") or 0, default=None)
            if lease and lease["state"] == "QUEUED":
                why = gpu_shortage(str(lease.get("blocked") or ""), run["gpumem_mb"])
                return "queued", why or "正在腾出显存，请稍候"
            if lease and lease["state"] not in ACTIVE_LEASE:
                reason = str(lease.get("end_reason") or "")
        pods = self._k8s("GET", f"/api/v1/namespaces/{self.ns}/pods", params={"labelSelector": f"{RUN_LABEL}={rid}"})
        for pod in (pods or {}).get("items", []):
            st = pod.get("status", {})
            cs = ((st.get("containerStatuses") or [{}])[0].get("state")) or {}
            if st.get("phase") in ("Succeeded", "Failed"):
                end = cs.get("terminated") or {}
                # 整个容器组一起被杀时只报 137；手动停止不会走到这里，Pod 已随 Job 删除
                if end.get("reason") == "OOMKilled" or end.get("exitCode") == 137:
                    return "gone", "内存不足，进程被系统结束：请提交时多申请一些内存"
                return "gone", st.get("message") or "Pod 异常退出"
            if cs.get("running"):
                return "running", ""
            init = ((st.get("initContainerStatuses") or [{}])[0].get("state") or {}).get("waiting") or {}
            wait = init if init.get("reason") in FATAL_WAIT else cs.get("waiting") or {}
            if wait.get("reason") in FATAL_WAIT:
                return "starting", f"{wait['reason']}：{wait.get('message', '')[:200]}"
            return "starting", "正在拉取镜像或启动"
        if reason or (run["gpumem_mb"] and lease is None):
            return "gone", f"Pod 没有正常运行：{reason or '显存租约已失效'}"
        if run["gpumem_mb"] or self._k8s("GET", f"/apis/batch/v1/namespaces/{self.ns}/jobs/{rid}", ok=(404,)):
            return "starting", "正在创建 Pod"
        return "gone", "Pod 已不存在"

    # ---------------------------------------------------------------- 在线接口（C-38）
    def ensure_endpoint(self, sid: str, port: int) -> None:
        """集群内的固定地址；外部只能经平台代理访问，所以不开 NodePort"""
        path = f"/api/v1/namespaces/{self.ns}/services"
        svc = self._k8s("GET", f"{path}/{sid}", ok=(404,))
        if svc and svc["spec"]["ports"][0]["port"] == port:
            return
        if svc:
            self._k8s("DELETE", f"{path}/{sid}", ok=(404,))
        self._k8s("POST", path, json={
            "apiVersion": "v1", "kind": "Service", "metadata": {"name": sid, "labels": {RUN_LABEL: sid}},
            "spec": {"type": "ClusterIP", "selector": {RUN_LABEL: sid}, "ports": [{"port": port, "targetPort": port}]}})

    def serve_url(self, sid: str, port: int) -> str:
        return f"http://{sid}.{self.ns}.svc.cluster.local:{port}"

    def start_service(self, svc: dict) -> None:
        """svc = 训练那次运行的字段 + service_id / port / health / start；start 区分同一个接口的每次启动"""
        sid, port = svc["run_id"], svc["port"]
        self.stop(sid)                                   # 上次留下的 Job
        self._require_quota(svc)
        self.ensure_endpoint(sid, port)
        tpl = self.run_template({**svc, "env": {"RUN_SERVICE": "1", "RUN_START": svc["start"],
                                                "PORT": str(port), "HOST": "0.0.0.0"}})  # noqa: S104
        tpl["metadata"]["labels"].update({"app": "model-service", START_LABEL: svc["start"]})
        probe = {"httpGet": {"path": svc["health"], "port": port}} if svc["health"] else {"tcpSocket": {"port": port}}
        tpl["spec"]["containers"][0].update(
            ports=[{"containerPort": port}],
            # 启动时查得勤，尽快放行等着的请求；就绪后放慢，少刷用户程序的日志
            startupProbe={**probe, "periodSeconds": 2, "timeoutSeconds": 5,
                          "failureThreshold": SERVICE_START_S // 2 + 60},
            readinessProbe={**probe, "periodSeconds": 15, "timeoutSeconds": 10, "failureThreshold": 4})
        tpl["spec"]["terminationGracePeriodSeconds"] = 30
        self._submit(sid, svc, tpl, RUN_LABEL, f"model service {svc['name']}")

    def service_state(self, svc: dict) -> tuple[str, str]:
        """(queued 还没有 Pod | starting | stuck 太久没就绪 | ready | gone, 说明)"""
        sid, reason = svc["run_id"], ""
        lease = None
        if svc["gpumem_mb"]:
            lease = max((x for x in self._leases() if x["holder"] == sid), key=lambda x: x.get("created_at") or 0,
                        default=None)
            if lease and lease["state"] == "QUEUED":
                why = gpu_shortage(str(lease.get("blocked") or ""), svc["gpumem_mb"])
                return "queued", why or "正在腾出显存，请稍候"
            if lease and lease["state"] not in ACTIVE_LEASE:
                reason = str(lease.get("end_reason") or "")
        pods = self._k8s("GET", f"/api/v1/namespaces/{self.ns}/pods",
                         params={"labelSelector": f"{RUN_LABEL}={sid},{START_LABEL}={svc['start']}"})
        for pod in (pods or {}).get("items", []):
            st = pod.get("status", {})
            if pod["metadata"].get("deletionTimestamp"):
                return "gone", "Pod 已被删除"
            cs = ((st.get("containerStatuses") or [{}])[0].get("state")) or {}
            if st.get("phase") in ("Succeeded", "Failed"):
                end = cs.get("terminated") or {}
                if end.get("reason") == "OOMKilled" or end.get("exitCode") == 137:
                    return "gone", "内存不足，进程被系统结束：请多申请一些内存"
                return "gone", st.get("message") or "服务进程已退出"
            if any(c["type"] == "Ready" and c["status"] == "True" for c in st.get("conditions") or []):
                return "ready", ""
            for x in [*(st.get("initContainerStatuses") or []), *(st.get("containerStatuses") or [])]:
                wait = (x.get("state") or {}).get("waiting") or {}
                if wait.get("reason") in FATAL_WAIT:
                    return "starting", f"{wait['reason']}：{wait.get('message', '')[:200]}"
            age = time.time() - datetime.fromisoformat(pod["metadata"]["creationTimestamp"]).timestamp()
            return ("stuck" if age > SERVICE_START_S else "starting",
                    "正在加载模型" if cs.get("running") else "正在拉取镜像或启动")
        if lease and lease["state"] in ACTIVE_LEASE or not svc["gpumem_mb"] and self._k8s(
                "GET", f"/apis/batch/v1/namespaces/{self.ns}/jobs/{sid}", ok=(404,)):
            return "queued", "正在创建 Pod"
        return "gone", reason or "Pod 已不存在"

    def store(self, method: str, path: str, **kw) -> dict:
        """17 号机上的快照 / 日志 / 结果服务（deploy/workspaces/runstore.py）"""
        try:
            r = self.runs.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise WorkspaceError(f"运行存储服务不可用：{type(exc).__name__}") from exc
        return self._store_reply(r)

    async def upload(self, path: str, name: str, size: int, chunks) -> dict:
        """把浏览器上传的文件边收边转给存储服务，不在这里落盘"""
        auth = {"Authorization": self.runs.headers["authorization"]}
        async with httpx.AsyncClient(base_url=self.runs.base_url, trust_env=False, headers=auth,
                                     timeout=httpx.Timeout(600, connect=4)) as client:
            try:
                r = await client.post(path, params={"name": name}, content=chunks,
                                      headers={"Content-Length": str(size)})
            except httpx.HTTPError as exc:
                raise WorkspaceError(f"上传没有完成：{type(exc).__name__}") from exc
        return self._store_reply(r)

    @staticmethod
    def _store_reply(r: httpx.Response) -> dict:
        if r.status_code >= 400:
            msg = r.json().get("message", "") if "json" in r.headers.get("content-type", "") else ""
            raise (StoreRejected if r.status_code in (404, 409, 422) else WorkspaceError)(msg or "运行存储服务出错")
        return r.json()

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
    url, token = os.environ.get("RUNSTORE_URL", "").strip(), os.environ.get("RUNSTORE_TOKEN", "")
    runs = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, trust_env=False,
                        timeout=httpx.Timeout(50, connect=4)) if url and token else None   # 冻结大目录要几十秒
    return WorkspaceRuntime(ns, os.environ["GPU_ARBITER_URL"], os.environ["WORKSPACE_NODE"],
                            os.environ["WORKSPACE_PUBLIC_HOST"], idle_s=int(os.environ.get("WORKSPACE_IDLE_S", "1800")),
                            runs=runs)

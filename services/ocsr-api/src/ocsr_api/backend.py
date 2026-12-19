"""推理后端：Triton gRPC（生产）、GPU/CPU 动态微批 ONNX Runtime（onnx-local）、按需启动的独立 ONNX 推理服务
（remote，C-40）、真实 DECIMER-V2 OCSR 引擎与 Mock。

FR-API-06：Triton / HTTP 调用复用持久连接池，禁止每请求建连。
FR-SERVE-04：交互/批处理映射到优先级队列（1 = 交互最高，2 = 批处理）。
C-24 高并发增强：OnnxLocalBackend 自动探测 CUDAExecutionProvider（回退 CPUExecutionProvider），
并内置按模型版本隔离的优先级动态微批聚合器（Dynamic Micro-Batcher），把并发请求合并为单次 `[B, ...]` 推理。
"""

from __future__ import annotations

import asyncio
import base64
import heapq
import io
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np
from biopulse_tasks import get_plugin
from PIL import Image

from .on_demand import ServiceGate, ServiceStarting
from .routes_cache import EXTERNAL_VERSION

log = logging.getLogger(__name__)


class BackendError(RuntimeError):
    def __init__(self, message: str, retryable: bool = True, timeout: bool = False, overloaded: bool = False,
                 starting: bool = False, queued: bool = False):
        super().__init__(message)
        self.overloaded = overloaded          # 容量满（非故障）：返回 429，不计入熔断
        self.starting = starting              # 按需服务正在启动（非故障）：返回 503 + Retry-After，不计入熔断
        self.queued = queued                  # 启动在等显存
        self.retryable = retryable
        self.timeout = timeout


class InferenceBackend(Protocol):
    async def infer(self, spec, triton_name: str, version: int, inputs: dict[str, np.ndarray], *,
                    priority: str, timeout_s: float) -> dict[str, np.ndarray]: ...

    async def ready(self) -> bool: ...


PRIORITY = {"interactive": 1, "batch": 2}


class MockBackend:
    def __init__(self, latency_ms: float = 0.0) -> None:
        self.latency_ms = latency_ms
        self.calls: list[tuple[str, int]] = []
        self.fail: set[str] = set()

    async def infer(self, spec, triton_name, version, inputs, *, priority, timeout_s):
        self.calls.append((triton_name, version))
        if triton_name in self.fail:
            raise BackendError(f"injected failure {triton_name}")
        if self.latency_ms:
            if self.latency_ms / 1000 > timeout_s:
                await asyncio.sleep(timeout_s)
                raise BackendError("triton timeout", timeout=True)
            await asyncio.sleep(self.latency_ms / 1000)
        return get_plugin(spec.task_type).mock_infer(spec, triton_name, inputs)

    async def ready(self):
        return True


_NP_TO_TRITON = {np.dtype("float32"): "FP32", np.dtype("float16"): "FP16", np.dtype("int32"): "INT32",
                 np.dtype("int64"): "INT64", np.dtype("uint8"): "UINT8", np.dtype("bool"): "BOOL"}


class TritonGrpcBackend:  # pragma: no cover - 需要 Triton
    def __init__(self, url: str) -> None:
        import tritonclient.grpc.aio as grpcclient  # noqa: PLC0415

        self._mod = grpcclient
        self.client = grpcclient.InferenceServerClient(url=url)
        self._outputs: dict[str, list[str]] = {}

    async def _output_names(self, name: str) -> list[str]:
        if name not in self._outputs:
            cfg = await self.client.get_model_config(name, as_json=True)
            self._outputs[name] = [o["name"] for o in cfg["config"]["output"]]
        return self._outputs[name]

    async def infer(self, spec, triton_name, version, inputs, *, priority, timeout_s):
        g = self._mod
        req = []
        for k, arr in inputs.items():
            arr = np.ascontiguousarray(arr)
            t = g.InferInput(k, list(arr.shape), _NP_TO_TRITON[arr.dtype])
            t.set_data_from_numpy(arr)
            req.append(t)
        outs = [g.InferRequestedOutput(n) for n in await self._output_names(triton_name)]
        t0 = time.perf_counter()
        try:
            res = await self.client.infer(triton_name, req, model_version=str(version), outputs=outs,
                                          priority=PRIORITY.get(priority, 2), timeout=int(timeout_s * 1e6),
                                          client_timeout=timeout_s)
        except Exception as exc:  # tritonclient.utils.InferenceServerException
            msg = str(exc)
            raise BackendError(msg, timeout="Deadline" in msg or "timeout" in msg.lower()) from exc
        _ = time.perf_counter() - t0
        return {n: res.as_numpy(n) for n in await self._output_names(triton_name)}

    async def ready(self):
        try:
            return await self.client.is_server_ready()
        except Exception:  # noqa: BLE001
            return False


_CUDA_PRELOADED = False


def _preload_cuda_libs() -> None:
    """自动预加载本机或 conda 环境中已安装的 CUDA 12/13 + cuDNN 9 动态库，无需手工 export LD_LIBRARY_PATH。"""
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return
    _CUDA_PRELOADED = True
    import ctypes  # noqa: PLC0415
    import glob  # noqa: PLC0415

    search_patterns = [
        os.environ.get("ORT_CUDA_LIB_GLOB", ""),
        str(Path(__file__).resolve().parents[4] / ".venv/lib/python*/site-packages/nvidia/*/lib"),
        "/app/llm/miniconda3/envs/*/lib/python*/site-packages/nvidia/*/lib",
        "/usr/local/cuda/lib64",
    ]
    lib_order = (
        "libcudart.so*",
        "libnvJitLink.so*",
        "libcublasLt.so*",
        "libcublas.so*",
        "libcufft.so*",
        "libcurand.so*",
        "libcusparse.so*",
        "libcudnn.so*",
        "libcudnn_ops.so*",
        "libcudnn_cnn.so*",
        "libcudnn_adv.so*",
        "libcudnn_graph.so*",
        "libcudnn_heuristic.so*",
        "libcudnn_engines_precompiled.so*",
        "libcudnn_engines_runtime_compiled.so*",
    )
    dirs: list[str] = []
    for pat in search_patterns:
        if pat:
            dirs.extend(sorted(glob.glob(pat)))
    for d in dirs:
        for lname in lib_order:
            for so_path in sorted(glob.glob(os.path.join(d, lname))):
                if os.path.isfile(so_path):
                    try:
                        ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        continue


# 单个 Relu 的 ONNX 模型，只用来确认 CUDA 能初始化
_PROBE_ONNX = "CAgSADozCgwKAXgSAXkiBFJlbHUSAWdaDwoBeBIKCggIARIECgIIAWIPCgF5EgoKCAgBEgQKAggBQgQKABAN"


def require_cuda_if_configured() -> None:
    """ORT_PROVIDERS=cuda 时在进程启动阶段验证 GPU 可用；失败则启动失败，滚动更新会停住而不是换上坏副本。"""
    if os.environ.get("ORT_PROVIDERS", "auto").strip().lower() not in ("cuda", "gpu"):
        return
    _preload_cuda_libs()
    import onnxruntime as ort  # noqa: PLC0415

    sess = ort.InferenceSession(base64.b64decode(_PROBE_ONNX),
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ORT_PROVIDERS=cuda but CUDA cannot be initialised (GPU or CUDA/cuDNN libraries missing)")


def create_ort_session(model_path: str | Path) -> tuple[Any, str]:
    """优先启用 CUDAExecutionProvider（真机 GPU），CUDA 运行库不可用时自动优雅降级到 CPUExecutionProvider。"""
    _preload_cuda_libs()
    import onnxruntime as ort  # noqa: PLC0415

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(8, os.cpu_count() or 1))
    so.inter_op_num_threads = 1
    mode = os.environ.get("ORT_PROVIDERS", "auto").strip().lower()
    avail = set(ort.get_available_providers())
    strict = mode in ("cuda", "gpu")                         # 指定 GPU 时不允许悄悄退回 CPU
    if strict and "CUDAExecutionProvider" not in avail:
        raise RuntimeError("ORT_PROVIDERS=cuda but onnxruntime has no CUDAExecutionProvider")
    if mode in ("auto", "cuda", "gpu") and "CUDAExecutionProvider" in avail:
        cuda: dict[str, str] = {"cudnn_conv_use_max_workspace": "0"}
        if limit_mb := int(os.environ.get("ORT_GPU_MEM_MB", "0")):   # 每个会话的显存上限
            cuda |= {"gpu_mem_limit": str(limit_mb * 2**20), "arena_extend_strategy": "kSameAsRequested"}
        try:
            sess = ort.InferenceSession(str(model_path), sess_options=so,
                                        providers=[("CUDAExecutionProvider", cuda), "CPUExecutionProvider"])
            active = sess.get_providers()[0]
            if active == "CUDAExecutionProvider":
                # 预跑一次极小输入确认 cuDNN/cublas 动态库确实可调用，否则立即回退 CPU
                in0 = sess.get_inputs()[0]
                shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in in0.shape]
                dt = np.float16 if "float16" in in0.type else np.float32
                sess.run(None, {in0.name: np.zeros(shape, dtype=dt)})
                return sess, "CUDAExecutionProvider"
            if strict:
                raise RuntimeError(f"CUDAExecutionProvider failed to initialise, got {active}")
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            log.info("CUDAExecutionProvider unavailable (%s); falling back to CPUExecutionProvider", exc)
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess, "CPUExecutionProvider"


@dataclass(order=True)
class _BatchReq:
    prio: int
    seq: int
    batch_size: int = field(compare=False)
    inputs: dict[str, np.ndarray] = field(compare=False)
    future: asyncio.Future = field(compare=False)


class OnnxLocalBackend:
    """支持 GPU（CUDAExecutionProvider）/ CPU 与优先级动态微批（Dynamic Micro-Batching）的本地 ONNX 后端。

    - 模型仓库布局与 Triton 完全一致：`{name}/{version}/model.onnx`；
    - 并发请求在 `batch_window_ms` 窗口内按优先级（interactive > batch）合并为 `[B, ...]` 单次执行，
      解决单进程高并发下逐条调用 ORT 的锁竞争与吞吐瓶颈（C-24）。
    """

    def __init__(self, repo_root: str, *, dynamic_batch: bool | None = None,
                 batch_window_ms: float | None = None, max_batch: int | None = None) -> None:
        require_cuda_if_configured()
        self.repo = Path(repo_root)
        self._sessions: dict[tuple[str, int], tuple[Any, str]] = {}
        self._sess_lock = threading.Lock()
        self.dynamic_batch = (os.environ.get("ORT_DYNAMIC_BATCH", "1") != "0"
                              if dynamic_batch is None else dynamic_batch)
        self.batch_window_s = ((float(os.environ.get("ORT_BATCH_WINDOW_MS", "2.5"))
                                if batch_window_ms is None else batch_window_ms) / 1000.0)
        self.default_max_batch = int(os.environ.get("ORT_MAX_BATCH", "64")) if max_batch is None else max_batch
        self._queues: dict[tuple[int, str, int], tuple[list[_BatchReq], asyncio.Event]] = {}
        self._workers: dict[tuple[int, str, int], asyncio.Task] = {}
        self._seq = 0
        self.stats = {"batches": 0, "items": 0, "max_observed_batch": 0, "providers": {}}

    def _session(self, name: str, version: int) -> tuple[Any, str]:
        key = (name, int(version))
        hit = self._sessions.get(key)
        if hit is not None:
            return hit
        with self._sess_lock:
            if key not in self._sessions:
                path = self.repo / name / str(version) / "model.onnx"
                if not path.exists():
                    raise BackendError(f"model {name}:{version} not found in local repository")
                sess, provider = create_ort_session(path)
                self._sessions[key] = (sess, provider)
                self.stats["providers"][f"{name}:{version}"] = provider
            return self._sessions[key]

    def prewarm(self, cfg) -> None:
        """路由生效前加载 stable / canary 的全部模型（CUDA 库冷加载实测近 10s，远超 2.8s deadline）。"""
        for release in (cfg.stable, cfg.canary):
            for m in (release.models if release is not None else ()):
                if int(m.version) != EXTERNAL_VERSION:
                    self._session(m.name, m.version)

    def _run_direct(self, sess: Any, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        names = [o.name for o in sess.get_outputs()]
        feeds = {i.name: np.ascontiguousarray(inputs[i.name]) for i in sess.get_inputs()}
        return dict(zip(names, sess.run(names, feeds), strict=True))

    async def _batch_worker(self, qkey: tuple[int, str, int], sess: Any, max_b: int) -> None:
        heap, wakeup = self._queues[qkey]
        while True:
            if not heap:
                wakeup.clear()
                try:
                    await asyncio.wait_for(wakeup.wait(), timeout=30.0)
                except TimeoutError:
                    if not heap:
                        self._workers.pop(qkey, None)
                        self._queues.pop(qkey, None)
                        return
                    continue
            # 短暂等待微批聚合窗口，凑满 max_b 则立即发车
            if self.batch_window_s > 0 and sum(r.batch_size for r in heap) < max_b:
                await asyncio.sleep(self.batch_window_s)
            batch: list[_BatchReq] = []
            total_b = 0
            while heap:
                nxt = heap[0]
                if nxt.future.done():
                    heapq.heappop(heap)
                    continue
                if batch and total_b + nxt.batch_size > max_b:
                    break
                heapq.heappop(heap)
                batch.append(nxt)
                total_b += nxt.batch_size
                if total_b >= max_b:
                    break
            if not batch:
                continue
            try:
                if len(batch) == 1:
                    out = await asyncio.to_thread(self._run_direct, sess, batch[0].inputs)
                    if not batch[0].future.done():
                        batch[0].future.set_result(out)
                else:
                    in_names = [i.name for i in sess.get_inputs()]
                    merged = {k: np.ascontiguousarray(np.concatenate([r.inputs[k] for r in batch], axis=0))
                              for k in in_names}
                    merged_out = await asyncio.to_thread(self._run_direct, sess, merged)
                    offset = 0
                    for req in batch:
                        b = req.batch_size
                        sliced = {k: v[offset:offset + b] for k, v in merged_out.items()}
                        offset += b
                        if not req.future.done():
                            req.future.set_result(sliced)
                self.stats["batches"] += 1
                self.stats["items"] += total_b
                if total_b > self.stats["max_observed_batch"]:
                    self.stats["max_observed_batch"] = total_b
            except Exception as exc:  # noqa: BLE001
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(exc)

    async def infer(self, spec, triton_name, version, inputs, *, priority, timeout_s):
        sess, _provider = await asyncio.to_thread(self._session, triton_name, version)
        max_b = min(self.default_max_batch, int(getattr(getattr(spec, "runtime", None), "max_batch", 64) or 64))
        first_arr = next(iter(inputs.values()))
        can_batch = (self.dynamic_batch and max_b > 1 and first_arr.ndim >= 2
                     and all(arr.shape[0] == first_arr.shape[0] for arr in inputs.values()))
        if not can_batch:
            try:
                return await asyncio.wait_for(asyncio.to_thread(self._run_direct, sess, inputs), timeout=timeout_s)
            except TimeoutError as exc:
                raise BackendError("local onnx timeout", timeout=True) from exc

        loop = asyncio.get_running_loop()
        qkey = (id(loop), triton_name, int(version))
        if qkey not in self._queues:
            self._queues[qkey] = ([], asyncio.Event())
        heap, wakeup = self._queues[qkey]
        if qkey not in self._workers or self._workers[qkey].done():
            self._workers[qkey] = loop.create_task(self._batch_worker(qkey, sess, max_b))
        self._seq += 1
        fut = loop.create_future()
        heapq.heappush(heap, _BatchReq(PRIORITY.get(priority, 2), self._seq, int(first_arr.shape[0]), inputs, fut))
        wakeup.set()
        try:
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except TimeoutError as exc:
            raise BackendError("local onnx timeout", timeout=True) from exc

    async def ready(self):
        return self.repo.exists()


NPZ = "application/x-npz"


def pack(arrays: dict[str, np.ndarray]) -> bytes:
    """推理服务的线上格式：numpy .npz，读取时不允许 pickle"""
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def unpack(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class RemoteOnnxBackend:
    """调用独立的推理服务（infer_server.py）。API 进程不碰 GPU；服务没起来时由 ServiceGate 叫醒它。"""

    def __init__(self, url: str, gate_ctrl=None, *, client: httpx.AsyncClient | None = None) -> None:
        self.client = client or httpx.AsyncClient(
            base_url=url.rstrip("/"), timeout=30.0, trust_env=False,        # 集群内地址不走代理
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=32))
        self.models: set[tuple[str, int]] = set()         # 当前路由用到的模型，服务每次启动后先加载
        self.gate = ServiceGate(self.client, gate_ctrl, warm=self._warm)
        self.stats: dict = {}

    async def _warm(self) -> None:
        r = await self.client.post("/v1/prewarm", json={"models": sorted(self.models)}, timeout=180.0)
        r.raise_for_status()
        if failed := r.json().get("failed"):
            log.warning("prewarm failed for %s", failed)

    def prewarm(self, cfg) -> None:
        """路由变化时记下要用的模型；服务在运行就顺手加载，没运行就等它下次启动时加载"""
        for release in (cfg.stable, cfg.canary):
            for m in (release.models if release is not None else ()):
                if int(m.version) != EXTERNAL_VERSION:
                    self.models.add((m.name, int(m.version)))
        if self.gate.up:
            self.gate.up = False                          # 下一个请求先补加载新模型

    async def infer(self, spec, triton_name, version, inputs, *, priority, timeout_s):
        t0 = time.monotonic()
        await self.gate.touch()
        self.models.add((triton_name, int(version)))
        try:
            await self.gate.ensure(timeout_s - 0.2)
        except ServiceStarting as exc:
            raise BackendError("inference service is starting", starting=True, queued=exc.queued) from exc
        left = max(0.05, timeout_s - (time.monotonic() - t0))
        max_b = int(getattr(getattr(spec, "runtime", None), "max_batch", 64) or 64)
        try:
            r = await self.client.post(f"/v1/infer/{triton_name}/{int(version)}", content=pack(inputs), timeout=left,
                                       headers={"Content-Type": NPZ, "X-Priority": priority,
                                                "X-Timeout-Ms": str(int(left * 1000)), "X-Max-Batch": str(max_b)})
        except httpx.TimeoutException as exc:
            raise BackendError("inference service timeout", timeout=True) from exc
        except httpx.TransportError as exc:               # 服务刚被缩容或重启
            self.gate.down()
            raise BackendError("inference service is starting", starting=True) from exc
        if r.status_code == 504:
            raise BackendError("inference service timeout", timeout=True)
        if r.status_code == 404:
            raise BackendError(r.text[:200], retryable=False)
        if r.status_code != 200:
            raise BackendError(f"inference service {r.status_code}: {r.text[:200]}")
        return unpack(r.content)

    async def ready(self) -> bool:
        return True                                        # 服务按需启动，没运行不影响 API 就绪


def _detect_molecule_boxes(det_tensor: np.ndarray, max_boxes: int = 12) -> np.ndarray:
    """在真实化学文档页 `[1, 3, H, W]`（归一化 `[-1, 1]`）上定位分子结构图候选区域。

    采用网格连通块聚类提取墨迹簇并过滤页眉页脚细碎文字行；单分子裁切图自动回退整图框。
    """
    arr = np.asarray(det_tensor[0], dtype=np.float32)  # [3, H, W]
    gray = ((arr.mean(axis=0) * 0.5 + 0.5) * 255.0).clip(0, 255)
    h, w = gray.shape
    ink = gray < 225.0
    ink_ratio = float(ink.mean())
    if ink_ratio < 0.0005:
        return np.asarray([[[0.02, 0.02, 0.98, 0.98, 0.92]]], dtype=np.float32)
    # 32x32 粗网格连通域，快速无外部 CV 库依赖
    gh, gw = 32, 32
    bh, bw = h // gh, w // gw
    grid = ink[:gh * bh, :gw * bw].reshape(gh, bh, gw, bw).mean(axis=(1, 3)) > 0.025
    visited = np.zeros_like(grid, dtype=bool)
    boxes: list[list[float]] = []
    for r in range(gh):
        for c in range(gw):
            if not grid[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            r0 = r1 = r
            c0 = c1 = c
            cells = 0
            while stack:
                cr, cc = stack.pop()
                cells += 1
                r0, r1 = min(r0, cr), max(r1, cr)
                c0, c1 = min(c0, cc), max(c1, cc)
                for nr in range(max(0, cr - 1), min(gh, cr + 2)):
                    for nc in range(max(0, cc - 1), min(gw, cc + 2)):
                        if grid[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
            box_h = (r1 - r0 + 1) / gh
            box_w = (c1 - c0 + 1) / gw
            aspect = box_w / max(box_h, 1e-3)
            # 过滤纯单行长文本段（极扁且高度很小）与极小噪点
            if cells < 3 or box_h < 0.06 or (aspect > 6.5 and box_h < 0.12):
                continue
            pad = 0.015
            boxes.append([
                max(0.0, c0 / gw - pad),
                max(0.0, r0 / gh - pad),
                min(1.0, (c1 + 1) / gw + pad),
                min(1.0, (r1 + 1) / gh + pad),
                min(0.99, 0.75 + min(cells, 40) / 200.0),
            ])
    if not boxes or len(boxes) == 1 and (boxes[0][2] - boxes[0][0]) > 0.75 and (boxes[0][3] - boxes[0][1]) > 0.75:
        return np.asarray([[[0.02, 0.02, 0.98, 0.98, 0.95]]], dtype=np.float32)
    boxes.sort(key=lambda b: (b[1], b[0]))
    return np.asarray([boxes[:max_boxes]], dtype=np.float32)


class DecimerHttpBackend:
    """对接集群内真实 DECIMER-V2 分子结构识别服务（K8s `ocsr-demo` / `decimer-ocsr`），消除 OCSR mock。"""

    def __init__(self, url: str, max_concurrency: int = 8, ctrl=None) -> None:
        self.url = url.rstrip("/")
        limits = httpx.Limits(max_connections=max(32, max_concurrency * 4),
                              max_keepalive_connections=max(16, max_concurrency * 2))
        self.client = httpx.AsyncClient(base_url=self.url, timeout=30.0, limits=limits,
                                        trust_env=False)   # 集群内地址不走代理
        self._sem = asyncio.Semaphore(max_concurrency)
        self._cache: dict[int, tuple[list[str], list[float]]] = {}
        self._next_handle = 1
        self.gate = ServiceGate(self.client, ctrl)        # ctrl = None：常驻部署，只检查就绪
        self.on_demand = ctrl is not None

    async def _predict_crop(self, chw: np.ndarray, timeout_s: float,
                            priority: str = "interactive") -> tuple[str, float]:
        rgb = ((np.asarray(chw, dtype=np.float32).transpose(1, 2, 0) * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        png_bytes = buf.getvalue()
        # 引擎按剩余时间自行准入（429 = 容量不足，非故障）；本地信号量只限制单副本的在途连接数
        t_enter = time.monotonic()
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=max(0.05, timeout_s))
        except TimeoutError as exc:
            raise BackendError("decimer ocsr at capacity", overloaded=True) from exc
        try:
            left = max(0.05, timeout_s - (time.monotonic() - t_enter))
            r = await self.client.post("/predict", files={"image": ("crop.png", png_bytes, "image/png")},
                                       headers={"X-Timeout-Ms": str(int(left * 1000)), "X-Request-Priority": priority},
                                       timeout=left)
        except httpx.TimeoutException as exc:
            raise BackendError("decimer ocsr timeout", timeout=True) from exc
        except httpx.TransportError as exc:
            if not self.on_demand:
                raise BackendError(f"decimer ocsr error: {exc}") from exc
            self.gate.down()
            raise BackendError("decimer ocsr is starting", starting=True) from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"decimer ocsr error: {exc}") from exc
        finally:
            self._sem.release()
        if r.status_code == 429:
            raise BackendError("decimer ocsr at capacity", overloaded=True)
        if r.status_code >= 500:
            raise BackendError(f"decimer ocsr 5xx: {r.text[:200]}")
        if r.status_code != 200:
            return "", 0.1
        data = r.json()
        smiles = str(data.get("smiles_canonical") or data.get("smiles") or "")
        conf = float(data.get("confidence", 0.9 if data.get("valid") else 0.35))
        return smiles, max(1e-4, min(conf, 1.0))

    async def infer(self, spec, triton_name, version, inputs, *, priority, timeout_s):
        from biopulse_tasks.plugins.ocsr import encode_smiles  # noqa: PLC0415

        stage = spec.runtime.stage_of(triton_name)
        if stage == "detector":
            boxes = await asyncio.to_thread(_detect_molecule_boxes, inputs["image"])
            return {"boxes": boxes}
        if stage == "encoder":
            if self.on_demand:
                t0 = time.monotonic()
                await self.gate.touch()
                try:
                    await self.gate.ensure(timeout_s - 0.2)
                except ServiceStarting as exc:
                    raise BackendError("decimer ocsr is starting", starting=True, queued=exc.queued) from exc
                timeout_s -= time.monotonic() - t0
            batch = np.asarray(inputs["image"])
            preds = await asyncio.gather(
                *(self._predict_crop(batch[i], timeout_s, priority) for i in range(batch.shape[0])))
            handle = self._next_handle
            self._next_handle += 1
            self._cache[handle] = ([p[0] for p in preds], [p[1] for p in preds])
            feats = np.zeros((batch.shape[0], 4, 8), dtype=np.float32)
            feats[:, 0, 0] = float(handle)
            return {"features": feats}
        if stage == "decoder":
            feats = np.asarray(inputs["features"])
            n = feats.shape[0]
            handle = int(round(float(feats[0, 0, 0]))) if n else 0
            smiles_list, confs = self._cache.pop(handle, ([""] * n, [0.1] * n))
            max_len = 128
            tokens = np.zeros((n, max_len), dtype=np.int32)
            lengths = np.zeros((n, 1), dtype=np.int32)
            scores = np.zeros((n, 1), dtype=np.float32)
            for i in range(n):
                sm = smiles_list[i] if i < len(smiles_list) else ""
                try:
                    ids = encode_smiles(sm)[:max_len] if sm else [1, 2]
                except ValueError:
                    ids = [1, 2]
                tokens[i, :len(ids)] = ids
                lengths[i, 0] = len(ids)
                scores[i, 0] = math.log(max(1e-4, confs[i] if i < len(confs) else 0.1))
            return {
                "tokens": tokens,
                "length": lengths,
                "score": scores,
                "smiles": np.asarray([s.encode("utf-8") for s in smiles_list], dtype=object),
            }
        raise BackendError(f"unsupported ocsr stage {stage}", retryable=False)

    async def ready(self) -> bool:
        try:
            r = await self.client.get("/health", timeout=3.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False


class HybridBackend:
    """多任务真实推理路由后端：外部路由（EXTERNAL_VERSION）的 OCSR 走 DECIMER-V2；已发布的模型一律走 primary。"""

    def __init__(self, primary: InferenceBackend, ocsr_backend: InferenceBackend | None = None) -> None:
        self.primary = primary
        self.ocsr_backend = ocsr_backend

    def prewarm(self, cfg) -> None:
        if hasattr(self.primary, "prewarm"):
            self.primary.prewarm(cfg)

    @property
    def stats(self) -> dict:
        return getattr(self.primary, "stats", {})

    async def infer(self, spec, triton_name, version, inputs, *, priority, timeout_s):
        if self.ocsr_backend is not None and int(version) == EXTERNAL_VERSION:
            return await self.ocsr_backend.infer(spec, triton_name, version, inputs,
                                                 priority=priority, timeout_s=timeout_s)
        return await self.primary.infer(spec, triton_name, version, inputs, priority=priority, timeout_s=timeout_s)

    async def ready(self) -> bool:
        # DECIMER 是按需启动的服务（没人用时为 0 副本）：它没起来只影响外部 OCSR 请求，不能让整个 API 不可用
        return await self.primary.ready()

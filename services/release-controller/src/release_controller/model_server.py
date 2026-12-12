"""模型服务端口：Triton Repository API（显式 load/unload）与测试替身。

NFR-SERVE-02：控制器只依赖 `(triton_name, triton_version)` 抽象，便于替换运行时。
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx

log = logging.getLogger(__name__)


class ModelServerError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelRef:
    stage: str
    triton_name: str
    version: int

    def __str__(self) -> str:
        return f"{self.triton_name}:{self.version}"


@dataclass(frozen=True)
class MemoryStatus:
    total_mb: int
    used_mb: int

    @property
    def free_mb(self) -> int:
        return self.total_mb - self.used_mb


class ModelServer(Protocol):
    def ready(self, ref: ModelRef) -> bool: ...
    def load(self, ref: ModelRef) -> None: ...
    def unload(self, ref: ModelRef) -> None: ...
    def infer(self, ref: ModelRef, body: dict) -> dict: ...
    def memory(self) -> MemoryStatus: ...


def check_memory_budget(required_mb: int, mem: MemoryStatus, headroom_mb: int = 2048) -> tuple[bool, str]:
    """FR-REL-15：load 前显存预算 = manifest.resources.gpu_mem_mb 之和 + 2GB 余量。"""
    ok = required_mb + headroom_mb <= mem.free_mb
    return ok, f"free={mem.free_mb}MB required={required_mb}MB headroom={headroom_mb}MB"


def load_group(server: ModelServer, refs: list[ModelRef], *, ready_timeout: float = 120.0,
               poll: float = 0.5) -> None:
    """三模型 saga（SPEC §9.5）：按顺序 load → 全部 ready；任一失败反序 unload 已加载版本（FR-REL-03）。"""
    loaded: list[ModelRef] = []
    try:
        for ref in refs:
            if not server.ready(ref):         # 幂等：已 ready 不重复 load（AC-REL-05）
                server.load(ref)
            loaded.append(ref)
        deadline = time.monotonic() + ready_timeout
        for ref in refs:
            while not server.ready(ref):      # FR-REL-16：等 ready（≤120s）
                if time.monotonic() > deadline:
                    raise ModelServerError(f"timeout waiting ready: {ref}")
                time.sleep(poll)
    except Exception as exc:
        for ref in reversed(loaded):
            try:
                server.unload(ref)
            except Exception:  # noqa: BLE001 - 卸载失败不能掩盖原始错误
                log.exception("compensating unload failed for %s", ref)
        raise ModelServerError(f"load_group failed: {exc}") from exc


def unload_group(server: ModelServer, refs: list[ModelRef]) -> None:
    for ref in reversed(refs):
        try:
            server.unload(ref)
        except Exception:  # noqa: BLE001
            log.exception("unload failed for %s", ref)


class TritonHttpAdmin:
    """Triton HTTP/REST（:8000）+ metrics（:8002）。"""

    def __init__(self, base_url: str, metrics_url: str | None = None, timeout: float = 30.0) -> None:
        self.base = base_url.rstrip("/")
        self.metrics_url = metrics_url or re.sub(r":8000$", ":8002", self.base) + "/metrics"
        self.client = httpx.Client(timeout=timeout)

    def ready(self, ref: ModelRef) -> bool:
        try:
            r = self.client.get(f"{self.base}/v2/models/{ref.triton_name}/versions/{ref.version}/ready")
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def load(self, ref: ModelRef) -> None:
        # Repository API 的 load 是"模型级"：sync 已把新版本目录放进仓库，reload 后由
        # version_policy latest{num_versions:3} 决定可见版本（SPEC §9.5），旧版本不中断。
        r = self.client.post(f"{self.base}/v2/repository/models/{ref.triton_name}/load", json={})
        if r.status_code >= 400:
            raise ModelServerError(f"load {ref} -> {r.status_code}: {r.text[:300]}")

    def unload(self, ref: ModelRef) -> None:
        # Triton 没有版本级 unload：调用方须先由 ModelSync.remove() 删除该版本目录，
        # 再触发模型级 reload；未变化的版本（stable/previous）在 reload 期间持续服务。
        r = self.client.post(f"{self.base}/v2/repository/models/{ref.triton_name}/load", json={})
        if r.status_code >= 400 and r.status_code != 404:
            raise ModelServerError(f"reload {ref} -> {r.status_code}: {r.text[:300]}")

    def infer(self, ref: ModelRef, body: dict) -> dict:
        r = self.client.post(f"{self.base}/v2/models/{ref.triton_name}/versions/{ref.version}/infer", json=body)
        if r.status_code >= 400:
            raise ModelServerError(f"infer {ref} -> {r.status_code}: {r.text[:300]}")
        return r.json()

    def memory(self) -> MemoryStatus:
        text = self.client.get(self.metrics_url).text
        used = sum(float(m) for m in re.findall(r"^nv_gpu_memory_used_bytes\{[^}]*\}\s+([0-9.e+]+)", text, re.M))
        total = sum(float(m) for m in re.findall(r"^nv_gpu_memory_total_bytes\{[^}]*\}\s+([0-9.e+]+)", text, re.M))
        if total <= 0:
            raise ModelServerError("triton metrics missing nv_gpu_memory_total_bytes")
        return MemoryStatus(int(total / 2**20), int(used / 2**20))


@dataclass
class FakeModelServer:
    """内存替身：MOCK 模式与测试使用，支持故障注入。"""

    total_mb: int = 22_528
    used_mb: int = 8_000
    latency_ms: float = 5.0
    fail_load: set[str] = field(default_factory=set)       # triton_name
    fail_ready: set[str] = field(default_factory=set)
    loaded: set[tuple[str, int]] = field(default_factory=set)
    load_calls: list[str] = field(default_factory=list)
    unload_calls: list[str] = field(default_factory=list)

    def ready(self, ref: ModelRef) -> bool:
        return (ref.triton_name, ref.version) in self.loaded and ref.triton_name not in self.fail_ready

    def load(self, ref: ModelRef) -> None:
        self.load_calls.append(str(ref))
        if ref.triton_name in self.fail_load:
            raise ModelServerError(f"injected load failure for {ref}")
        self.loaded.add((ref.triton_name, ref.version))

    def unload(self, ref: ModelRef) -> None:
        self.unload_calls.append(str(ref))
        self.loaded.discard((ref.triton_name, ref.version))

    def infer(self, ref: ModelRef, body: dict) -> dict:
        if not self.ready(ref):
            raise ModelServerError(f"{ref} not ready")
        return {"model_name": ref.triton_name, "model_version": str(ref.version), "outputs": [],
                "latency_ms": self.latency_ms}

    def memory(self) -> MemoryStatus:
        return MemoryStatus(self.total_mb, self.used_mb)


_TRITON_DTYPES = {"FP16": "float16", "FP32": "float32", "INT32": "int32", "INT64": "int64", "UINT8": "uint8",
                  "BOOL": "bool"}


class LocalOnnxModelServer:
    """无 GPU / 无 Triton 的开发后端：直接用 onnxruntime 加载模型仓库里的 `{name}/{version}/model.onnx`。

    语义与 Triton 一致（显式 load/unload、版本目录、ready），因此发布状态机、warmup、路由都按真实路径执行。
    只支持 ONNX 模型（Python backend 的 decoder 等仍需 Triton）。
    """

    def __init__(self, repo_root: str, total_mb: int = 22_528) -> None:
        from pathlib import Path  # noqa: PLC0415

        self.repo = Path(repo_root)
        self.total_mb = total_mb
        self.sessions: dict[tuple[str, int], object] = {}

    def _path(self, ref: ModelRef):
        return self.repo / ref.triton_name / str(ref.version) / "model.onnx"

    def ready(self, ref: ModelRef) -> bool:
        return (ref.triton_name, ref.version) in self.sessions

    def load(self, ref: ModelRef) -> None:
        import os  # noqa: PLC0415

        import onnxruntime as ort  # noqa: PLC0415

        p = self._path(ref)
        if not p.exists():
            raise ModelServerError(f"{p} not found (only ONNX models are supported locally)")
        try:
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(8, os.cpu_count() or 1))
            so.inter_op_num_threads = 1
            mode = os.environ.get("ORT_PROVIDERS", "auto").strip().lower()
            avail = set(ort.get_available_providers())
            sess = None
            if mode in ("auto", "cuda", "gpu") and "CUDAExecutionProvider" in avail:
                try:
                    cand = ort.InferenceSession(str(p), sess_options=so,
                                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                    if cand.get_providers()[0] == "CUDAExecutionProvider":
                        sess = cand
                except Exception:  # noqa: BLE001
                    if mode in ("cuda", "gpu"):
                        raise
            if sess is None:
                sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
            self.sessions[(ref.triton_name, ref.version)] = sess
        except Exception as exc:  # noqa: BLE001 - onnxruntime 抛多种异常
            raise ModelServerError(f"failed to load {ref}: {exc}") from exc

    def unload(self, ref: ModelRef) -> None:
        self.sessions.pop((ref.triton_name, ref.version), None)

    def infer(self, ref: ModelRef, body: dict) -> dict:
        import numpy as np  # noqa: PLC0415

        sess = self.sessions.get((ref.triton_name, ref.version))
        if sess is None:
            raise ModelServerError(f"{ref} not ready")
        feeds = {i["name"]: np.asarray(i["data"], dtype=_TRITON_DTYPES[i["datatype"]]).reshape(i["shape"])
                 for i in body.get("inputs", [])}
        t0 = time.perf_counter()
        outs = sess.run(None, feeds) if feeds else []
        return {"model_name": ref.triton_name, "model_version": str(ref.version),
                "outputs": [{"name": o.name, "shape": list(v.shape)} for o, v in zip(sess.get_outputs(), outs,
                                                                                    strict=False)],
                "latency_ms": (time.perf_counter() - t0) * 1000}

    def memory(self) -> MemoryStatus:
        import subprocess  # noqa: PLC0415

        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used",
                                "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=3, check=False)
            if r.returncode == 0 and r.stdout.strip():
                first = r.stdout.strip().splitlines()[0].split(",")
                return MemoryStatus(int(float(first[0].strip())), int(float(first[1].strip())))
        except Exception as exc:  # noqa: BLE001
            log.debug("nvidia-smi memory probe skipped: %s", exc)
        return MemoryStatus(self.total_mb, 0)

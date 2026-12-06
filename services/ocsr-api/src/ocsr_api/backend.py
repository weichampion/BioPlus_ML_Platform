"""推理后端：Triton gRPC（生产）与 Mock（MOCK_INFERENCE=1）。

FR-API-06：Triton 调用复用一个 gRPC channel，禁止每请求建连。
FR-SERVE-04：交互/批处理映射到 Triton priority（1 = 最高）。
"""

from __future__ import annotations

import asyncio
import time
from typing import Protocol

import numpy as np
from biopulse_tasks import get_plugin


class BackendError(RuntimeError):
    def __init__(self, message: str, retryable: bool = True, timeout: bool = False):
        super().__init__(message)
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


class OnnxLocalBackend:
    """开发后端：从模型仓库（与 Triton 同布局）加载 `{name}/{version}/model.onnx`，用 onnxruntime CPU 推理。
    让"训练 → 发布 → 推理"在没有 GPU/Triton 时也走真实模型；生产使用 TritonGrpcBackend。"""

    def __init__(self, repo_root: str) -> None:
        from pathlib import Path  # noqa: PLC0415

        self.repo = Path(repo_root)
        self._sessions: dict[tuple[str, int], object] = {}

    def _session(self, name: str, version: int):
        key = (name, int(version))
        if key not in self._sessions:
            import onnxruntime as ort  # noqa: PLC0415

            path = self.repo / name / str(version) / "model.onnx"
            if not path.exists():
                raise BackendError(f"model {name}:{version} not found in local repository")
            import os  # noqa: PLC0415

            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(8, os.cpu_count() or 1))
            so.inter_op_num_threads = 1
            self._sessions[key] = ort.InferenceSession(str(path), sess_options=so,
                                                       providers=["CPUExecutionProvider"])
        return self._sessions[key]

    async def infer(self, spec, triton_name, version, inputs, *, priority, timeout_s):
        sess = self._session(triton_name, version)

        def run():
            names = [o.name for o in sess.get_outputs()]
            feeds = {i.name: np.ascontiguousarray(inputs[i.name]) for i in sess.get_inputs()}
            return dict(zip(names, sess.run(names, feeds), strict=True))
        try:
            return await asyncio.wait_for(asyncio.to_thread(run), timeout=timeout_s)
        except TimeoutError as exc:
            raise BackendError("local onnx timeout", timeout=True) from exc

    async def ready(self):
        return self.repo.exists()

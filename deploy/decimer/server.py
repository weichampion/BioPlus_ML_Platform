"""DECIMER-V2 OCSR 推理服务（运行于 ocsr/backend 镜像，SPEC §17.7 C-25）。

- 置信度 = 模型逐 token 概率的几何平均（真实值）；解析不出合法分子时封顶 0.35，保证进入复核队列（FR-PROD-03）。
- 主进程只做调度：DECIMER_WORKERS 个子进程各持有一个模型（约 3GB 内存），空闲者取任务，在线优先于批处理。
- 准入以引擎为准：按 X-Timeout-Ms 估算，等不到结果的请求立即 429（API 有多少副本都不会压垮引擎）。
- 全部子进程加载并预热后才开始监听 → readinessProbe 不通过时不接流量。
"""

from __future__ import annotations

import asyncio
import heapq
import io
import itertools
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Header, HTTPException, UploadFile  # 注解在模块作用域解析，不能放进函数

INVALID_CONFIDENCE_CAP = 0.35
PRIORITY = {"interactive": 0, "batch": 1}


def sequence_confidence(token_confidences: list[float], valid: bool) -> float:
    """逐 token 概率 → 序列置信度（几何平均，对长度不敏感）。"""
    if not token_confidences:
        return 0.0
    gm = math.exp(sum(math.log(max(float(c), 1e-6)) for c in token_confidences) / len(token_confidences))
    return round(gm if valid else min(gm, INVALID_CONFIDENCE_CAP), 4)


def canonicalize(smiles: str) -> dict:
    from rdkit import Chem, RDLogger  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    raw = (smiles or "").strip()
    mol = Chem.MolFromSmiles(raw) if raw else None
    if mol is None or mol.GetNumAtoms() == 0:
        return {"smiles_canonical": raw, "inchikey": None, "valid": False}
    return {"smiles_canonical": Chem.MolToSmiles(mol), "inchikey": Chem.MolToInchiKey(mol), "valid": True}


# ------------------------------------------------------------------ 子进程
_predict = None


def setup_gpu(tf) -> None:
    """DECIMER_GPU_MEM_MB>0：必须用 GPU（没有就启动失败，不悄悄退回 CPU），并限制 TF 显存。

    实测不限制时 TF 会占 5GB+，限制到 900MB 速度与结果不变；另有约 200MB CUDA 上下文不在此限制内。
    """
    limit = int(os.getenv("DECIMER_GPU_MEM_MB", "0"))
    if limit <= 0:
        return
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("DECIMER_GPU_MEM_MB is set but TensorFlow sees no GPU")
    tf.config.set_logical_device_configuration(gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=limit)])
    tf.config.experimental.set_memory_growth = lambda *_: None     # DECIMER 导入时会调用，与上限互斥


def _load_model(barrier, threads: int) -> None:
    global _predict
    import numpy as np  # noqa: PLC0415
    import tensorflow as tf  # noqa: PLC0415

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    setup_gpu(tf)
    from DECIMER import predict_SMILES  # noqa: PLC0415  导入即加载模型
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Chem import Draw  # noqa: PLC0415

    # 用真实分子图预热：空白图几乎不触发解码，首个真实请求仍会多花 1s+
    for smi in ("CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"):
        predict_SMILES(np.asarray(Draw.MolToImage(Chem.MolFromSmiles(smi), size=(500, 500)).convert("RGB")),
                       confidence=True)
    _predict = predict_SMILES
    barrier.wait()


def _infer(data: bytes) -> dict:
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    try:
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    except (OSError, ValueError) as exc:
        return {"error": f"invalid image: {exc}"}
    t0 = time.perf_counter()
    smiles, tokens = _predict(rgb, confidence=True)
    info = canonicalize(str(smiles or ""))
    return {"engine": "decimer", "model": "DECIMER-V2", "smiles": info["smiles_canonical"], **info,
            "confidence": sequence_confidence([c for _, c in tokens], info["valid"]),
            "elapsed_ms": int((time.perf_counter() - t0) * 1000)}


# ------------------------------------------------------------------ 调度
class AtCapacity(RuntimeError):
    pass


class Scheduler:
    """N 个消费者 + 优先级堆；`run` 为协程函数，便于单测注入。"""

    def __init__(self, run, workers: int, latency_s: float = 1.0) -> None:
        self._run, self.workers, self.latency_s = run, workers, latency_s
        self._heap: list = []
        self._seq = itertools.count()
        self._wake = asyncio.Condition()
        self.busy = 0
        self._tasks = [asyncio.create_task(self._consume()) for _ in range(workers)]

    def estimate_s(self, prio: int) -> float:
        """预计完成时间：排在前面的同级/更高优先级任务 + 自身。"""
        ahead = sum(1 for item in self._heap if item[0] <= prio) + self.busy
        return (ahead // self.workers + 1) * self.latency_s

    async def submit(self, payload, prio: int, timeout_s: float):
        # 有空闲 worker 时必须放行：否则耗时估计一旦高于时限就会全部拒绝，且再无样本使其回落
        if self.busy + len(self._heap) >= self.workers and self.estimate_s(prio) > timeout_s:
            raise AtCapacity
        fut = asyncio.get_running_loop().create_future()
        async with self._wake:
            heapq.heappush(self._heap, (prio, next(self._seq), time.monotonic() + timeout_s, payload, fut))
            self._wake.notify()
        return await fut

    async def _consume(self) -> None:
        while True:
            async with self._wake:
                await self._wake.wait_for(lambda: self._heap)
                _, _, deadline, payload, fut = heapq.heappop(self._heap)
            if fut.done():
                continue
            if time.monotonic() >= deadline:              # 调用方已放弃，不浪费算力
                fut.set_exception(AtCapacity())
                continue
            self.busy += 1
            t0 = time.monotonic()
            try:
                out = await self._run(payload)
                self.latency_s += 0.2 * (time.monotonic() - t0 - self.latency_s)
                if not fut.done():
                    fut.set_result(out)
            except Exception as exc:  # noqa: BLE001 - 交给请求方处理，消费者不能退出
                if not fut.done():
                    fut.set_exception(exc)
            finally:
                self.busy -= 1

    def close(self) -> None:
        for t in self._tasks:
            t.cancel()


def create_app(infer=None):
    """infer：单测注入的推理协程；缺省时启动真实模型子进程。"""
    workers = int(os.getenv("DECIMER_WORKERS", "1"))
    threads = int(os.getenv("DECIMER_THREADS", "2"))
    state: dict = {"broken": False}

    @asynccontextmanager
    async def lifespan(_app):
        if infer is not None:
            state["sched"] = Scheduler(infer, workers)
            yield
            state["sched"].close()
            return
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(workers)                     # 确保每个子进程都已加载，而不是同一个先跑完
        pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=_load_model, initargs=(barrier, threads))
        loop = asyncio.get_running_loop()
        await asyncio.gather(*(loop.run_in_executor(pool, time.sleep, 0.2) for _ in range(workers)))
        state["sched"] = Scheduler(lambda data: loop.run_in_executor(pool, _infer, data), workers)
        yield
        state["sched"].close()
        pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="BioPulse DECIMER OCSR", version="decimer-v2", lifespan=lifespan)

    @app.get("/health")
    async def health():
        if state["broken"]:                                # 子进程被 OOM 等杀死：由 livenessProbe 重启 Pod
            raise HTTPException(503, "worker process died")
        s = state["sched"]
        return {"status": "ok", "engine": "decimer", "model": "DECIMER-V2", "workers": workers, "busy": s.busy,
                "device": "cuda" if int(os.getenv("DECIMER_GPU_MEM_MB", "0")) > 0 else "cpu",
                "queued": len(s._heap), "latency_s": round(s.latency_s, 3)}

    @app.post("/predict")
    async def predict(image: UploadFile = File(...), x_timeout_ms: int = Header(default=30000),
                      x_request_priority: str = Header(default="interactive")):
        try:
            out = await state["sched"].submit(await image.read(), PRIORITY.get(x_request_priority, 1),
                                              x_timeout_ms / 1000)
        except AtCapacity as exc:
            raise HTTPException(429, "engine at capacity", headers={"Retry-After": "1"}) from exc
        except BrokenProcessPool as exc:
            state["broken"] = True
            raise HTTPException(503, "worker process died") from exc
        if "error" in out:
            raise HTTPException(422, out["error"])
        return out

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.getenv("OCSR_PORT", "19000")))  # noqa: S104 - 容器内服务

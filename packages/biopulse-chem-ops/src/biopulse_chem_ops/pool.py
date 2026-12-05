"""RDKit 隔离进程池（FR-SERVE-07）。

- RDKit 在独立进程执行，单次超时 50ms；
- 子进程崩溃（segfault）只会让本次调用返回 `rdkit_crashed`，池自动重建，主进程不受影响；
- `inline=True` 用于测试或单进程开发模式。
"""

from __future__ import annotations

import concurrent.futures as cf
import logging
import multiprocessing as mp
import threading

from .chem import ChemResult, analyze_smiles

log = logging.getLogger(__name__)


def _warm() -> bool:
    analyze_smiles("C")
    return True


class ChemPool:
    def __init__(self, workers: int = 2, timeout_s: float = 0.05, inline: bool = False) -> None:
        self.workers = workers
        self.timeout_s = timeout_s
        self.inline = inline
        self._lock = threading.Lock()
        self._pool: cf.ProcessPoolExecutor | None = None
        self.timeouts = 0
        self.crashes = 0
        if not inline:
            self._start()

    def _start(self) -> None:
        ctx = mp.get_context("spawn")
        self._pool = cf.ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx)
        # 预热：首调用要 import RDKit（数百 ms），不能算进 50ms 预算
        list(self._pool.map(lambda_free_warm, range(self.workers)))

    def analyze(self, smiles: str) -> ChemResult:
        if self.inline:
            return analyze_smiles(smiles)
        with self._lock:
            pool = self._pool
        try:
            fut = pool.submit(analyze_smiles, smiles)
            return fut.result(timeout=self.timeout_s)
        except cf.TimeoutError:
            self.timeouts += 1
            return ChemResult(smiles, None, None, False, "rdkit_timeout")
        except cf.process.BrokenProcessPool:
            self.crashes += 1
            log.error("rdkit pool crashed; restarting")
            with self._lock:
                self._start()
            return ChemResult(smiles, None, None, False, "rdkit_crashed")

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)


def lambda_free_warm(_: int) -> bool:   # 顶层函数，便于 spawn pickling
    return _warm()

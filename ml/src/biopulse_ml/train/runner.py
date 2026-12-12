"""框架无关的训练运行器：GPU Lease + 心跳 + SIGTERM/抢占 checkpoint + 断点续训。

- FR-TEN-09：开始前必须拿到 GPU Lease，拿不到就排队等待；
- FR-TEN-11：心跳返回 preempting → 立即 checkpoint、释放 Lease、以退出码 3 结束（由编排重新排队）；
- FR-TRAIN-01：收到 SIGTERM 后 60s 内保存 checkpoint；启动时自动从最新 checkpoint 恢复；
- FR-TRAIN-03：只写 checkpoint / MLflow / artifacts，不碰生产模型仓库。

用法（伪代码）：
    runner = TrainingRunner(job_id, tenant, leases, ckpt_dir, save_fn, load_fn)
    for step in runner.steps(total_steps):   # 自动跳过已完成的 step
        train_step(step)
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

log = logging.getLogger(__name__)

EXIT_PREEMPTED = 3
EXIT_LEASE_TIMEOUT = 2


class NoLease:
    """CPU 训练 / 本地调试：不占 GPU，不需要 Lease（FR-TEN-09 只约束全量 GPU 训练）。"""

    def acquire(self, *a, **kw):
        from biopulse_core.lease import LeaseResult  # noqa: PLC0415

        return LeaseResult("acquired", a[0] if a else "none", kw.get("job_id"))

    def heartbeat(self, *a, **kw):
        return "ok"

    def release(self, *a, **kw):
        return True


class Preempted(SystemExit):
    def __init__(self) -> None:
        super().__init__(EXIT_PREEMPTED)


class TrainingRunner:
    def __init__(self, *, job_id: str, tenant: str, leases, ckpt_dir: str | Path,
                 save_fn: Callable[[Path, int], None], load_fn: Callable[[Path], int],
                 gpu_id: str = "3090", priority: int = 5000, ttl_s: int = 180, preemptible: bool = True,
                 checkpoint_every: int = 1000, wait_s: float = 3600, poll_s: float = 15,
                 install_signal_handlers: bool = True,
                 allow_preempt: Callable[[], bool] = lambda: False) -> None:
        self.job_id, self.tenant, self.leases = job_id, tenant, leases
        self.ckpt_dir = Path(ckpt_dir)
        self.save_fn, self.load_fn = save_fn, load_fn
        self.gpu_id, self.priority, self.ttl_s, self.preemptible = gpu_id, priority, ttl_s, preemptible
        self.checkpoint_every = checkpoint_every
        self.on_step: Callable[[int, int], None] = lambda done, total: None      # 进度回调
        self.allow_preempt = allow_preempt          # 有已审批的加急申请时才允许抢占（SPEC §17.7 C-21）
        self.wait_s, self.poll_s = wait_s, poll_s
        self._stop = threading.Event()
        self._preempt = threading.Event()
        self._hb_stop = threading.Event()
        if install_signal_handlers:
            signal.signal(signal.SIGTERM, lambda *_: self._stop.set())

    # ------------------------------------------------------------------ lease
    def acquire(self) -> None:
        deadline = time.monotonic() + self.wait_s
        while True:
            r = self.leases.acquire(self.gpu_id, tenant=self.tenant, job_id=self.job_id, priority=self.priority,
                                    ttl=self.ttl_s, preemptible=self.preemptible,
                                    allow_preempt=bool(self.allow_preempt()))
            if r.granted:
                break
            if time.monotonic() > deadline:
                raise SystemExit(EXIT_LEASE_TIMEOUT)
            log.info("waiting for gpu lease: %s (holder=%s)", r.state, r.holder_job)
            time.sleep(self.poll_s)
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def _heartbeat(self) -> None:
        while not self._hb_stop.wait(self.ttl_s / 3):
            state = self.leases.heartbeat(self.gpu_id, self.job_id)
            if state in ("preempting", "lost"):
                log.warning("lease %s: checkpoint and exit", state)
                self._preempt.set()
                return

    def release(self) -> None:
        self._hb_stop.set()
        self.leases.release(self.gpu_id, self.job_id)

    # ------------------------------------------------------------------ checkpoint
    def latest_checkpoint(self) -> Path | None:
        if not self.ckpt_dir.exists():
            return None
        ckpts = sorted(self.ckpt_dir.glob("step-*.ckpt"), key=lambda p: int(p.stem.split("-")[1]))
        return ckpts[-1] if ckpts else None

    def checkpoint(self, step: int) -> Path:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        final = self.ckpt_dir / f"step-{step}.ckpt"
        tmp = final.with_suffix(".tmp")
        self.save_fn(tmp, step)
        tmp.replace(final)            # 原子落盘：不会留下半个 checkpoint
        return final

    # ------------------------------------------------------------------ loop
    def steps(self, total: int) -> Iterator[int]:
        self.acquire()
        start = 0
        latest = self.latest_checkpoint()
        if latest is not None:
            start = self.load_fn(latest) + 1
            log.info("resumed from %s", latest)
        step = start
        self.on_step(step, total)
        try:
            while step < total:
                if self._stop.is_set() or self._preempt.is_set():
                    if step > 0:
                        self.checkpoint(step - 1)        # 最后一个已完成的 step
                    raise Preempted()
                yield step
                if (step + 1) % self.checkpoint_every == 0:
                    self.checkpoint(step)
                step += 1
                self.on_step(step, total)
            self.checkpoint(total - 1)
        finally:
            self.release()

    def request_stop(self) -> None:
        self._stop.set()

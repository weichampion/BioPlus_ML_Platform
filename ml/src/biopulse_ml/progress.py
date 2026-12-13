"""训练实时进度：写入 training_runs.progress，供训练详情页展示（SPEC §17.7 C-26）。

进度是旁路信息：写库失败只告警，绝不影响训练；限频写入，曲线点数有上限。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from biopulse_core.db import utcnow
from biopulse_core.schema import training_runs
from sqlalchemy import select, update

log = logging.getLogger(__name__)
MAX_POINTS = 400
# 进入曲线的训练过程指标；val_* 另外按前缀放行
TRAIN_KEYS = frozenset({"train_loss", "lr", "grad_norm", "img_s", "data_wait_pct", "gpu_mem_mb"})


class ProgressReporter:
    """包装 tracker（截取 train_loss / val_* 作曲线），并作为 TrainingRunner.on_step 的回调。"""

    def __init__(self, engine, run_id: str, tracker, *, model: str, epochs: int | None = None,
                 interval_s: float = 5.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.engine, self.training_run_id, self.tracker = engine, run_id, tracker
        self.interval_s, self.clock = interval_s, clock
        self._last = float("-inf")
        self._t0: tuple[float, int] | None = None
        self.state: dict = {"model": model, "epochs": epochs, "step": 0, "total": None, "eta_s": None,
                            "resumes": [], "curve": []}
        try:
            with engine.connect() as conn:                       # 续训：接着之前的曲线画
                prev = conn.execute(select(training_runs.c.progress).where(
                    training_runs.c.training_run_id == run_id)).scalar()
            if prev:
                self.state.update({k: prev[k] for k in ("step", "total", "resumes", "curve", "info") if k in prev})
        except Exception:  # noqa: BLE001
            log.warning("load progress failed", exc_info=True)

    # ---- runner 回调
    def on_step(self, done: int, total: int) -> None:
        """done：已完成步数。"""
        now = self.clock()
        if self._t0 is None:
            self._t0 = (now, done)
            if done > 0:
                self.state["resumes"] = [*self.state["resumes"], {"step": done, "at": utcnow().isoformat()}]
                self.state["curve"] = [p for p in self.state["curve"] if p["step"] <= done]
        t0, s0 = self._t0
        self.state.update(step=done, total=total)
        if done > s0:
            self.state["eta_s"] = round((now - t0) / (done - s0) * (total - done))
        if now - self._last >= self.interval_s or done >= total:
            self.flush()

    def flush(self) -> None:
        self._last = self.clock()
        self.state["updated_at"] = utcnow().isoformat()
        try:
            with self.engine.begin() as conn:
                conn.execute(update(training_runs).where(training_runs.c.training_run_id == self.training_run_id)
                             .values(progress=self.state))
        except Exception:  # noqa: BLE001
            log.warning("write progress failed", exc_info=True)

    # ---- tracker 接口（透传）
    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        self.tracker.log_metrics(metrics, step=step)
        if step is None:
            return
        point = {k: float(f"{float(v):.6g}") for k, v in metrics.items()
                 if isinstance(v, (int, float)) and (k in TRAIN_KEYS or k.startswith("val_"))}
        if not point:
            return
        curve = self.state["curve"]
        if curve and curve[-1]["step"] == step + 1:
            curve[-1].update(point)
        else:
            curve.append({"step": step + 1, **point})
        if len(curve) > MAX_POINTS:                              # 抽稀训练点，保留全部验证点
            self.state["curve"] = [p for i, p in enumerate(curve)
                                   if i % 2 == 0 or any(k.startswith("val_") for k in p)]

    def set_info(self, **info) -> None:
        """模型与训练配置的静态信息（参数量、计算量、优化器…），随下一次写入落库。"""
        self.state["info"] = {**self.state.get("info", {}), **info}

    def __getattr__(self, name: str):
        return getattr(self.tracker, name)

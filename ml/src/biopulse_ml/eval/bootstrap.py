"""模型对比：配对 bootstrap 95% CI（FR-TRAIN-07）与发布门槛（FR-TRAIN-08）。

发布门槛：CI 下界 > -0.5pp 且点估计 > +0.3pp（非劣 + 有提升）。
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap(new: np.ndarray, old: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                     seed: int = 42) -> dict:
    new, old = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    if new.shape != old.shape or new.ndim != 1 or len(new) == 0:
        raise ValueError("paired arrays must be 1-D and same length")
    diff = new - old
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {"delta": float(diff.mean()), "ci_low": float(np.quantile(means, alpha / 2)),
            "ci_high": float(np.quantile(means, 1 - alpha / 2)), "n": int(len(diff))}


def release_decision(cmp: dict, non_inferiority_pp: float = 0.5, min_gain_pp: float = 0.3) -> dict:
    lo_ok = cmp["ci_low"] > -non_inferiority_pp / 100
    gain_ok = cmp["delta"] > min_gain_pp / 100
    return {"passed": bool(lo_ok and gain_ok), "non_inferior": bool(lo_ok), "improved": bool(gain_ok),
            "rule": f"ci_low > -{non_inferiority_pp}pp and delta > +{min_gain_pp}pp", **cmp}

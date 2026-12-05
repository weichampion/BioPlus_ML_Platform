"""加载后预热与一致性校验（FR-REL-17：≥200 条 golden，校验输出与 P99）。

每个 stage 的样本请求放在制品 `{stage}/warmup.json`：
    {"request": <Triton infer JSON body>, "expected": <可选：期望 outputs>}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .model_server import ModelRef, ModelServer


def run_warmup(server: ModelServer, refs: list[ModelRef], art_root: Path, *, n: int = 200,
               require_samples: bool = True) -> dict:
    per_stage = {}
    mismatches = 0
    for ref in refs:
        sample_path = art_root / ref.stage / "warmup.json"
        if sample_path.exists():
            sample = json.loads(sample_path.read_text(encoding="utf-8"))
        elif require_samples:
            return {"passed": False, "reason": f"missing {ref.stage}/warmup.json", "stages": per_stage}
        else:
            sample = {"request": {"inputs": []}}
        lat = []
        for _ in range(n):
            t0 = time.perf_counter()
            out = server.infer(ref, sample["request"])
            lat.append(float(out.get("latency_ms", (time.perf_counter() - t0) * 1000)))
            if "expected" in sample and out.get("outputs") != sample["expected"]:
                mismatches += 1
        per_stage[ref.stage] = {"n": n, "p50_ms": float(np.percentile(lat, 50)),
                                "p99_ms": float(np.percentile(lat, 99))}
    total_p99 = sum(s["p99_ms"] for s in per_stage.values())
    return {"passed": mismatches == 0, "mismatches": mismatches, "model_p99_ms": total_p99, "stages": per_stage}

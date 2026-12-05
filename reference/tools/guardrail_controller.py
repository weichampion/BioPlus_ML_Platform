#!/usr/bin/env python3
"""
guardrail_controller.py —— 灰度自动回滚（spec §8.3）

每 30s 对比 canary 与 stable 的 SLI，连续 3 个窗口违反即：
  1) 把 Redis 中的 canary_weight 置 0（orchestrator 5s 内热加载）
  2) 调用 Triton 显式 unload canary 版本，释放显存
  3) 发 webhook 告警
整个过程不重启 Pod，目标 < 10s（spec §8.3 验收）。

用法:
  python guardrail_controller.py --experiment exp-2026-12-ocsr-v2 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse

import requests


PROM = os.environ.get("PROM_URL", "http://prometheus.bp-observability:9090")
TRITON = os.environ.get("TRITON_URL", "http://triton-ocsr.bp-online:8000")
WEBHOOK = os.environ.get("ALERT_WEBHOOK", "")
REDIS_KEY = "ocsr:route:canary_weight"

# 与 spec §8.3 guardrail 表一致
RULES = [
    # (名称, PromQL(canary), PromQL(stable), 比较, 阈值)
    ("error_rate",
     'sum(rate(ocsr_requests_total{status=~"5..",arm="canary"}[5m])) / sum(rate(ocsr_requests_total{arm="canary"}[5m]))',
     'sum(rate(ocsr_requests_total{status=~"5..",arm="stable"}[5m])) / sum(rate(ocsr_requests_total{arm="stable"}[5m]))',
     "le_delta", 0.005),
    ("p99_ms",
     'histogram_quantile(0.99, sum(rate(ocsr_request_duration_seconds_bucket{arm="canary"}[5m])) by (le)) * 1000',
     'histogram_quantile(0.99, sum(rate(ocsr_request_duration_seconds_bucket{arm="stable"}[5m])) by (le)) * 1000',
     "le_ratio", 1.2),
    ("rdkit_valid",
     'sum(rate(ocsr_rdkit_valid_total{result="valid",arm="canary"}[30m])) / sum(rate(ocsr_rdkit_valid_total{arm="canary"}[30m]))',
     None,
     "ge_abs", 0.995),
    ("degraded_ratio",
     'sum(rate(ocsr_degraded_total{arm="canary"}[30m])) / sum(rate(ocsr_requests_total{arm="canary"}[30m]))',
     None,
     "le_abs", 0.02),
]


def query(expr: str) -> float | None:
    r = requests.get(f"{PROM}/api/v1/query", params={"query": expr}, timeout=5)
    r.raise_for_status()
    data = r.json()["data"]["result"]
    if not data:
        return None
    return float(data[0]["value"][1])


def violated(name: str, cv: float | None, sv: float | None, cmp: str, thr: float) -> bool:
    if cv is None:
        return False  # 无流量，不判定
    if cmp == "le_delta":
        return sv is not None and cv > sv + thr
    if cmp == "le_ratio":
        return sv is not None and sv > 0 and cv > sv * thr
    if cmp == "ge_abs":
        return cv < thr
    if cmp == "le_abs":
        return cv > thr
    raise ValueError(cmp)


def rollback(version: str, dry_run: bool) -> None:
    print(f"[rollback] version={version} dry_run={dry_run}")
    if dry_run:
        return
    # 1) 权重归零
    import redis  # noqa: PLC0415

    r = redis.Redis.from_url(os.environ["REDIS_URL"])
    r.set(REDIS_KEY, "0")
    # 2) 显式 unload 全部模型（顺序：decoder -> encoder -> detector）
    for model in ("ocsr_decoder", "ocsr_encoder", "ocsr_detector"):
        url = f"{TRITON}/v2/repository/models/{model}/versions/{version}/unload"
        resp = requests.post(url, timeout=5)
        print(f"[rollback] unload {url} -> {resp.status_code}")
    # 3) 告警
    if WEBHOOK:
        requests.post(WEBHOOK, json={"text": f"OCSR canary {version} auto-rolled back"}, timeout=5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="canary 的 Triton model_version")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--violations-to-rollback", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    streak = 0
    while True:
        bad = []
        for name, cexpr, sexpr, cmp, thr in RULES:
            cv = query(cexpr)
            sv = query(sexpr) if sexpr else None
            if violated(name, cv, sv, cmp, thr):
                bad.append({"rule": name, "canary": cv, "stable": sv, "cmp": cmp, "threshold": thr})
        if bad:
            streak += 1
            print(json.dumps({"ts": time.time(), "streak": streak, "violations": bad}))
        else:
            streak = 0
        if streak >= args.violations_to_rollback:
            rollback(args.version, args.dry_run)
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())

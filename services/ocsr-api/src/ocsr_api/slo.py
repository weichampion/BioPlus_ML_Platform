"""运维控制台的推理 SLO（SPEC §1.6 平台 SLO；§17.7 C-23）。

数据源：
- 配置了 PROM_URL → Prometheus（集群级，最近 window 的速率 / 分位数，按模型下钻）；
- 否则 → 本实例 prometheus_client 注册表（进程启动以来累计，单实例，仅供开发环境参考）。

指标口径：
- 请求量：ocsr_requests_total{route="infer"}（成功推理）+ 所有 5xx；
- 错误率：5xx / 上述总量（SPEC：非 5xx 占比 ≥ 99.5%）；
- P99：ocsr_request_duration_seconds{route="infer"}。
"""

from __future__ import annotations

import math
import os
from collections import defaultdict

import httpx

from . import metrics

TARGETS = {"error_rate": 0.005, "p99_ms": 900.0}     # SPEC §1.6：非 5xx ≥ 99.5%；单 crop 同步 P99 ≤ 900ms（ONNX）


def _quantile(buckets: list[tuple[float, float]], q: float) -> float | None:
    """累计桶 [(le, count)] → 分位数（与 PromQL histogram_quantile 相同的线性插值）。"""
    buckets = sorted(buckets)
    if not buckets or buckets[-1][1] <= 0:
        return None
    rank = q * buckets[-1][1]
    prev_le, prev_c = 0.0, 0.0
    for le, c in buckets:
        if c >= rank:
            if math.isinf(le):
                return prev_le
            return prev_le + (le - prev_le) * ((rank - prev_c) / (c - prev_c) if c > prev_c else 0)
        prev_le, prev_c = le, c
    return prev_le


def local_slo() -> dict:
    ok: dict[str, float] = defaultdict(float)
    err5xx: dict[str, float] = defaultdict(float)
    for fam in metrics.REQUESTS.collect():
        for s in fam.samples:
            if not s.name.endswith("_total"):
                continue
            model = s.labels.get("model") or ""
            if s.labels.get("status", "").startswith("5"):
                err5xx[model] += s.value
            elif s.labels.get("route") == "infer":
                ok[model] += s.value
    buckets: dict[str, dict[float, float]] = defaultdict(lambda: defaultdict(float))
    for fam in metrics.LATENCY.collect():
        for s in fam.samples:
            if s.name.endswith("_bucket") and s.labels.get("route") == "infer":
                le = float(s.labels["le"])
                buckets[s.labels.get("model", "")][le] += s.value
                buckets["*"][le] += s.value
    total_ok, total_err = sum(ok.values()), sum(err5xx.values())
    total = total_ok + total_err
    p99 = _quantile(list(buckets["*"].items()), 0.99)
    models = []
    for m in sorted(k for k in ok if k):
        mp99 = _quantile(list(buckets[m].items()), 0.99)
        n = ok[m] + err5xx.get(m, 0.0)
        models.append({"model": m, "requests": int(n), "rps": None,
                       "p99_ms": round(mp99 * 1000, 1) if mp99 is not None else None,
                       "error_rate": round(err5xx.get(m, 0.0) / n, 5) if n else None})
    return {"source": "local", "window": "since_start", "requests": int(total), "rps": None,
            "p99_ms": round(p99 * 1000, 1) if p99 is not None else None,
            "error_rate": round(total_err / total, 5) if total else None, "models": models}


class PromSlo:
    def __init__(self, base_url: str, window: str = "5m", client: httpx.Client | None = None) -> None:
        self.base, self.window = base_url.rstrip("/"), window
        self.client = client or httpx.Client(timeout=5)

    def _q(self, expr: str) -> list[dict]:
        r = self.client.get(f"{self.base}/api/v1/query", params={"query": expr})
        r.raise_for_status()
        return r.json().get("data", {}).get("result", [])

    def _scalar(self, expr: str) -> float | None:
        res = self._q(expr)
        if not res:
            return None
        v = float(res[0]["value"][1])
        return None if math.isnan(v) else v

    def _by_model(self, expr: str) -> dict[str, float]:
        out = {}
        for r in self._q(expr):
            v = float(r["value"][1])
            if not math.isnan(v):
                out[r["metric"].get("model", "")] = v
        return out

    def collect(self) -> dict:
        w = self.window
        ok = f'rate(ocsr_requests_total{{route="infer"}}[{w}])'
        err = f'rate(ocsr_requests_total{{status=~"5.."}}[{w}])'
        lat = f'rate(ocsr_request_duration_seconds_bucket{{route="infer"}}[{w}])'
        rps = self._scalar(f"sum({ok}) + sum({err}) or sum({ok})")
        err_rps = self._scalar(f"sum({err})") or 0.0
        p99 = self._scalar(f"histogram_quantile(0.99, sum by (le) ({lat}))")
        m_rps = self._by_model(f"sum by (model) ({ok})")
        m_err = self._by_model(f"sum by (model) ({err})")
        m_p99 = self._by_model(f"histogram_quantile(0.99, sum by (le, model) ({lat}))")
        models = []
        for m in sorted(k for k in m_rps if k):
            n = m_rps[m] + m_err.get(m, 0.0)
            models.append({"model": m, "requests": None, "rps": round(m_rps[m], 2),
                           "p99_ms": round(m_p99[m] * 1000, 1) if m in m_p99 else None,
                           "error_rate": round(m_err.get(m, 0.0) / n, 5) if n else None})
        return {"source": "prometheus", "window": w, "requests": None,
                "rps": round(rps, 2) if rps is not None else None,
                "p99_ms": round(p99 * 1000, 1) if p99 is not None else None,
                "error_rate": round(err_rps / rps, 5) if rps else None, "models": models}


def collect_slo(prom: PromSlo | None = None) -> dict:
    """优先 Prometheus；失败时退回本实例，并把错误带给前端提示。"""
    url = os.environ.get("PROM_URL")
    if prom is None and url:
        prom = PromSlo(url)
    if prom is not None:
        try:
            return {**prom.collect(), "targets": TARGETS}
        except Exception as exc:  # noqa: BLE001 - 监控不可用不影响控制台其他部分
            return {**local_slo(), "targets": TARGETS, "error": f"prometheus: {str(exc)[:160]}"}
    return {**local_slo(), "targets": TARGETS}

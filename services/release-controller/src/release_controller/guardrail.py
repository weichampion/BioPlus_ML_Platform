"""灰度 guardrail（SPEC §9.3 / §9.7 / AC-REL-04）。

参考 Argo Rollouts 的 AnalysisTemplate：每个窗口对比 canary 与 stable 的 SLI，
连续 N 个窗口违规（默认 3）→ 自动回滚；无流量不判定。
规则名来自 TaskSpec.release.guardrails，未知规则忽略并告警（不能因为配置错误误回滚）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import httpx

log = logging.getLogger(__name__)


class SliSource(Protocol):
    def sli(self, rule: str, model: str, arm: str) -> float | None: ...


@dataclass(frozen=True)
class Rule:
    name: str
    cmp: str          # le_delta | le_ratio | ge_abs | le_abs
    threshold: float
    needs_stable: bool


RULES: dict[str, Rule] = {
    "error_rate": Rule("error_rate", "le_delta", 0.005, True),       # canary 5xx 率不得比 stable 高 0.5pp
    "p99": Rule("p99", "le_ratio", 1.2, True),                        # canary P99 ≤ 1.2 × stable
    "rdkit_valid": Rule("rdkit_valid", "ge_abs", 0.995, False),       # 线上合法率 ≥ 99.5%
    "drift": Rule("drift", "le_delta", 0.05, True),                   # 置信度均值下降 ≤ 0.05（取负值比较）
    "degraded_ratio": Rule("degraded_ratio", "le_abs", 0.02, False),
}


def violated(rule: Rule, canary: float | None, stable: float | None) -> bool:
    if canary is None:
        return False
    if rule.cmp == "le_delta":
        return stable is not None and canary > stable + rule.threshold
    if rule.cmp == "le_ratio":
        return stable is not None and stable > 0 and canary > stable * rule.threshold
    if rule.cmp == "ge_abs":
        return canary < rule.threshold
    if rule.cmp == "le_abs":
        return canary > rule.threshold
    raise ValueError(rule.cmp)


def evaluate(source: SliSource, model: str, guardrails: list[str]) -> list[dict]:
    """返回违规列表（空 = 健康）。"""
    bad = []
    for name in guardrails:
        rule = RULES.get(name)
        if rule is None:
            log.warning("unknown guardrail %s ignored", name)
            continue
        try:
            cv = source.sli(name, model, "canary")
            sv = source.sli(name, model, "stable") if rule.needs_stable else None
        except Exception as exc:  # noqa: BLE001 - 指标源故障不等于模型故障
            log.warning("guardrail source error for %s: %s", name, exc)
            continue
        if violated(rule, cv, sv):
            bad.append({"rule": name, "canary": cv, "stable": sv, "cmp": rule.cmp, "threshold": rule.threshold})
    return bad


class PrometheusSli:  # pragma: no cover - 需要 Prometheus
    QUERIES = {
        "error_rate": 'sum(rate(ocsr_requests_total{{model="{m}",arm="{a}",status=~"5.."}}[5m])) '
                      '/ sum(rate(ocsr_requests_total{{model="{m}",arm="{a}"}}[5m]))',
        "p99": 'histogram_quantile(0.99, sum(rate('
               'ocsr_request_duration_seconds_bucket{{model="{m}",arm="{a}"}}[5m])) by (le))',
        "rdkit_valid": 'sum(rate(ocsr_rdkit_valid_total{{model="{m}",arm="{a}",result="valid"}}[30m])) '
                       '/ sum(rate(ocsr_rdkit_valid_total{{model="{m}",arm="{a}"}}[30m]))',
        "drift": '-(sum(rate(ocsr_confidence_sum{{model="{m}",arm="{a}"}}[30m])) '
                 '/ sum(rate(ocsr_confidence_count{{model="{m}",arm="{a}"}}[30m])))',
        "degraded_ratio": 'sum(rate(ocsr_degraded_total{{model="{m}",arm="{a}"}}[30m])) '
                          '/ sum(rate(ocsr_requests_total{{model="{m}",arm="{a}"}}[30m]))',
    }

    def __init__(self, base_url: str) -> None:
        self.base = base_url.rstrip("/")
        self.client = httpx.Client(timeout=5)

    def sli(self, rule, model, arm):
        expr = self.QUERIES[rule].format(m=model, a=arm)
        r = self.client.get(f"{self.base}/api/v1/query", params={"query": expr})
        r.raise_for_status()
        result = r.json()["data"]["result"]
        if not result:
            return None
        v = float(result[0]["value"][1])
        return None if v != v else v   # NaN（0/0）= 无流量


class NoSli:
    """没有指标源（未配置 PROM_URL）：无法判断灰度好坏，`blind` 让控制器停在当前权重，只接受人工调整。"""

    blind = True

    def sli(self, rule, model, arm):
        return None


class StaticSli:
    """测试/演示用：手动设定 SLI。"""

    def __init__(self, values: dict[tuple[str, str], float] | None = None) -> None:
        self.values = values or {}

    def sli(self, rule, model, arm):
        return self.values.get((rule, arm))

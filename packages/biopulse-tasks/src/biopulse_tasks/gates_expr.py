"""门禁表达式（TaskSpec.metrics.gates），如 `inchikey_match >= 0.96`。

刻意不使用 eval：只支持 `<metric> <op> <number>`，未知指标一律判失败（缺数据不等于通过）。
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass

_OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq}
_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*(>=|<=|==|>|<)\s*(-?[0-9]*\.?[0-9]+(?:[eE]-?[0-9]+)?)\s*$")


@dataclass(frozen=True)
class GateExpr:
    metric: str
    op: str
    threshold: float
    raw: str

    def evaluate(self, metrics: dict) -> dict:
        value = metrics.get(self.metric)
        if value is None:
            return {"gate": self.raw, "metric": self.metric, "value": None, "passed": False,
                    "reason": "metric_missing"}
        passed = bool(_OPS[self.op](float(value), self.threshold))
        return {"gate": self.raw, "metric": self.metric, "value": float(value), "op": self.op,
                "threshold": self.threshold, "passed": passed}


def parse_gate(expr: str) -> GateExpr:
    m = _RE.match(expr)
    if not m:
        raise ValueError(f"invalid gate expression: {expr!r}")
    return GateExpr(m.group(1), m.group(2), float(m.group(3)), expr.strip())


def evaluate_gates(exprs: list[str], metrics: dict) -> dict:
    results = [parse_gate(e).evaluate(metrics) for e in exprs]
    return {"passed": all(r["passed"] for r in results), "results": results}

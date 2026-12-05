"""插件共享实现：表达式门禁套件、JSONL/CSV 导出、文件读取。"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from .gates_expr import evaluate_gates
from .protocols import Evaluator
from .spec import TaskSpec

# SPEC §9.4：所有任务都必须过的门禁层；任务可追加（如分类的 G5）
BASE_GATE_LAYERS = ["G1_export", "G2_runtime", "G3_perf", "G4_quality"]


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


class ExpressionGateSuite:
    """G4（质量 + TaskSpec 门禁表达式）由插件在独立 Job 中运行（FR-REL-14）。

    artifact 目录约定：
      eval/predictions.jsonl   —— 模型在 golden 上的预测（每行含 item_id）
      metrics/*.json, gates/metrics/*.json —— 其他来源的指标（如 G3 perf 的 p99_ms），合并参与表达式判定
    """

    def __init__(self, spec: TaskSpec, evaluator: Evaluator, extra_layers: list[str] | None = None) -> None:
        self.spec = spec
        self.evaluator = evaluator
        self.extra_layers = extra_layers or []

    def gates(self) -> list[str]:
        return [*BASE_GATE_LAYERS, *self.extra_layers]

    def run(self, artifact: str, golden: str) -> dict:
        root = Path(artifact)
        preds = read_jsonl(root / "eval" / "predictions.jsonl")
        labels = read_jsonl(golden)
        metrics = dict(self.evaluator.evaluate(preds, labels))
        extra_files = sorted((root / "metrics").glob("*.json")) + sorted((root / "gates" / "metrics").glob("*.json"))
        for p in extra_files:
            extra = json.loads(p.read_text(encoding="utf-8"))
            metrics.update({k: v for k, v in extra.items() if isinstance(v, (int, float))})
        result = evaluate_gates(self.spec.metrics.gates, metrics)
        return {"layer": "G4_quality", "task": self.spec.name, "metrics": metrics,
                "gates": result["results"], "passed": result["passed"] and len(preds) > 0,
                "n": len(preds)}


def rows_to_jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows).encode()


def rows_to_csv(rows: list[dict], columns: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: (json.dumps(r[c]) if isinstance(r.get(c), (list, dict)) else r.get(c)) for c in columns})
    return buf.getvalue().encode()

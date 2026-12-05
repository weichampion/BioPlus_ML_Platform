"""通用数据硬门禁（SPEC §7.6）+ 任务特定门禁挂载点。

- FR-DATA-13：硬门禁失败阻断数据集发布；软门禁告警 + 隔离，不阻断；
- FR-DATA-14：报告绑定 `manifest_sha256`，防止复用旧报告。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable

from .splits import leakage_report

DEFAULT_THRESHOLDS = {
    "min_per_split": 1000,
    "max_duplicate_rate": 0.01,
    "max_label_conflict_rate": 0.005,
}

REQUIRED_FIELDS = ("item_id", "split", "label")


def run_data_gates(records: list[dict], *, group_key: str, leakage_keys: list[str], manifest_sha256: str,
                   dedupe_key: str | None = None, thresholds: dict | None = None,
                   task_checks: list[Callable[[list[dict]], list[dict]]] | None = None) -> dict:
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    hard: list[dict] = []
    soft: list[dict] = []
    stats: dict = {}

    # Schema 完整 100%
    incomplete = sum(1 for r in records if any(r.get(f) in (None, "") for f in REQUIRED_FIELDS))
    stats["incomplete"] = incomplete
    if incomplete:
        hard.append({"rule": "schema_complete", "detail": f"{incomplete} records missing {REQUIRED_FIELDS}"})

    # item_id 唯一 100%
    ids = Counter(r.get("item_id") for r in records)
    dups = sum(c - 1 for c in ids.values() if c > 1)
    if dups:
        hard.append({"rule": "item_id_unique", "detail": f"{dups} duplicated item_id"})

    # 每 split 样本数
    counts = Counter(r.get("split") for r in records)
    stats["counts"] = dict(counts)
    for s in ("train", "val", "test"):
        if counts.get(s, 0) < th["min_per_split"]:
            hard.append({"rule": f"min_size:{s}", "detail": f"{counts.get(s, 0)} < {th['min_per_split']}"})

    # group 交集为 0 + 泄漏键零交集
    leak = leakage_report(records, [group_key, *leakage_keys])
    stats["leakage"] = leak["overlaps"]
    if not leak["passed"]:
        bad = {k: v for k, v in leak["overlaps"].items() if v}
        hard.append({"rule": "group_leakage", "detail": bad})

    # 重复率
    if dedupe_key:
        vals = [r.get(dedupe_key) for r in records if r.get(dedupe_key)]
        dup_rate = 1 - len(set(vals)) / max(len(vals), 1)
        stats["duplicate_rate"] = dup_rate
        if dup_rate > th["max_duplicate_rate"]:
            hard.append({"rule": "duplicate_rate", "detail": f"{dup_rate:.4f} > {th['max_duplicate_rate']}"})

    # 标签冲突率：同一 dedupe 值出现多个不同标签
    if dedupe_key:
        by_key: dict = defaultdict(set)
        for r in records:
            if r.get(dedupe_key):
                by_key[r[dedupe_key]].add(str(r.get("label")))
        conflicts = sum(1 for v in by_key.values() if len(v) > 1)
        rate = conflicts / max(len(by_key), 1)
        stats["label_conflict_rate"] = rate
        if rate > th["max_label_conflict_rate"]:
            hard.append({"rule": "label_conflict_rate", "detail": f"{rate:.4f} > {th['max_label_conflict_rate']}"})

    for check in task_checks or []:
        for finding in check(records):
            (hard if finding.get("severity", "hard") == "hard" else soft).append(finding)

    return {
        "manifest_sha256": manifest_sha256,
        "passed": not hard,
        "hard_failures": hard,
        "soft_warnings": soft,
        "stats": stats,
    }

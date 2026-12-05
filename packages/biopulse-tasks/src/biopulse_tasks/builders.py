"""通用 DataBuilder：读取快照记录 → 计算分组键 → 按组切分（SPEC §7.3 split 阶段）。

记录来源（Iceberg 快照读取）通过 `loader(snapshot) -> list[dict]` 注入，
插件只负责任务相关的分组键计算（如 OCSR 的 scaffold_hash）。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from .splits import group_split


def _not_configured(snapshot: int) -> list[dict]:
    raise NotImplementedError(
        "DataBuilder loader not configured: inject an Iceberg snapshot reader "
        "(pipelines/spark/jobs) or pass records explicitly")


class GroupSplitDataBuilder:
    def __init__(self, group_key: str, ratios: dict[str, float], *,
                 loader: Callable[[int], list[dict]] | None = None,
                 enrich: Callable[[dict], dict] | None = None) -> None:
        self.group_key = group_key
        self.ratios = ratios
        self.loader = loader or _not_configured
        self.enrich = enrich or (lambda r: r)

    def build(self, spec: dict, snapshot: int) -> tuple[list[dict], dict]:
        split_version = spec.get("split_version", "v1")
        records = [self.enrich(dict(r)) for r in self.loader(snapshot)]
        records = group_split(records, self.group_key, self.ratios, seed=split_version)
        stats = {"snapshot": snapshot, "split_version": split_version, "n": len(records),
                 "counts": dict(Counter(r["split"] for r in records)),
                 "groups": len({r.get(self.group_key) for r in records})}
        try:  # SPEC 协议返回 DataFrame；pandas 可选
            import pandas as pd  # noqa: PLC0415

            return pd.DataFrame.from_records(records), stats
        except ImportError:
            return records, stats

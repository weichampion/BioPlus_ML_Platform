"""按组切分与泄漏检查（FR-DATA-03 / SPEC §7.6）。

切分按 group 整组分配：group 的 split 由 `sha256(seed:group)` 决定，
与样本顺序无关、可复现，新样本加入不会让老 group 换 split（增量友好）。
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable


def _unit(seed: str, key: str) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def assign_split(group: str, ratios: dict[str, float], seed: str = "v1") -> str:
    total = sum(ratios.values())
    u = _unit(seed, group) * total
    acc = 0.0
    for name, r in ratios.items():
        acc += r
        if u < acc:
            return name
    return list(ratios)[-1]


def group_split(records: list[dict], group_key: str, ratios: dict[str, float], seed: str = "v1",
                missing: str = "item_id") -> list[dict]:
    """为每条记录写入 `split`；缺 group 的记录退化为按 `missing` 字段分组。"""
    out = []
    for r in records:
        g = r.get(group_key) or f"__solo__:{r.get(missing)}"
        out.append({**r, "split": assign_split(str(g), ratios, seed)})
    return out


def leakage_report(records: Iterable[dict], keys: list[str], splits=("train", "val", "test")) -> dict:
    """返回各 key 在 split 两两之间的交集数量；全部为 0 才算通过（三重零交集）。"""
    sets: dict[str, dict[str, set]] = {k: defaultdict(set) for k in keys}
    for r in records:
        s = r.get("split")
        for k in keys:
            v = r.get(k)
            if v not in (None, ""):
                sets[k][s].add(v)
    report: dict = {"passed": True, "overlaps": {}}
    for k in keys:
        for i, a in enumerate(splits):
            for b in splits[i + 1:]:
                n = len(sets[k][a] & sets[k][b])
                report["overlaps"][f"{k}:{a}/{b}"] = n
                if n:
                    report["passed"] = False
    return report


def component_split(records: list[dict], group_key: str, leakage_keys: list[str], ratios: dict[str, float],
                    seed: str = "v1") -> list[dict]:
    """按"连通分量"切分：共享 groupKey 或任一泄漏键（如 scaffold / inchikey / family_id）的样本并入同一分量，
    整个分量落在同一 split —— 由构造保证三重零交集（SPEC §7.6），而不是事后检测。

    写回字段：`group_key`（原分组值）、`split_group`（分量代表，取分量内最小键）、`split`。
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    keyed = []
    for r in records:
        g = r.get(group_key)
        node = f"g:{g}" if g not in (None, "") else f"i:{r['item_id']}"
        find(node)
        for k in leakage_keys:
            v = r.get(k)
            if v not in (None, ""):
                union(node, f"{k}:{v}")
        keyed.append((r, node))
    out = []
    for r, node in keyed:
        comp = find(node)
        out.append({**r, "group_key": str(r.get(group_key) or r["item_id"]), "split_group": comp,
                    "split": assign_split(comp, ratios, seed)})
    return out

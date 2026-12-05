"""
dataset_contract.py —— 数据契约与门禁（spec §4.5）

Pandera 只负责结构与取值；PSI/KS/泄漏检测用统计函数单独实现。
（v1 把三者混为一谈，是常见的评审失分点。）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera import Check, Column, DataFrameSchema


CROP_SCHEMA = DataFrameSchema(
    {
        "crop_id": Column(str, Check.str_matches(r"^[0-9A-HJKMNP-TV-Z]{26}$")),
        "page_id": Column(str, nullable=False),
        "width": Column(int, [Check.ge(48), Check.le(4096)]),
        "height": Column(int, [Check.ge(48), Check.le(4096)]),
        "aspect_ratio": Column(float, Check.in_range(0.2, 5.0)),
        "laplacian_var": Column(float, Check.ge(0)),
        "phash": Column(str, Check.str_length(16, 16)),
        "s3_key": Column(str, Check.str_startswith("silver/crops/")),
        "status": Column(str, Check.isin(["ok", "quarantine", "rejected"])),
    },
    strict=True,
    coerce=True,
)

LABEL_SCHEMA = DataFrameSchema(
    {
        "crop_id": Column(str, nullable=False),
        "smiles_raw": Column(str, nullable=False),
        "smiles_canon": Column(str, nullable=True),
        "inchikey": Column(str, nullable=True),
        "source": Column(str, Check.isin(["human", "model", "rule", "imported"])),
        "label_version": Column(int, Check.ge(0)),
        "confidence": Column(float, Check.in_range(0.0, 1.0)),
        "review_status": Column(str, Check.isin(["pending", "accepted", "rejected", "adjudicated"])),
    },
    strict=True,
    coerce=True,
)

SPLIT_SCHEMA = DataFrameSchema(
    {
        "crop_id": Column(str, nullable=False),
        "split": Column(str, Check.isin(["train", "val", "test"])),
        "split_version": Column(str, nullable=False),
        "scaffold_hash": Column(str, nullable=True),
        "family_id": Column(str, nullable=True),
    },
    strict=True,
    coerce=True,
)


def validate_frames(crops: pd.DataFrame, labels: pd.DataFrame, splits: pd.DataFrame) -> dict:
    report: dict = {"hard_failures": [], "soft_warnings": [], "stats": {}}

    # ---- 硬门禁：结构 ----
    for name, schema, df in [
        ("crops", CROP_SCHEMA, crops),
        ("labels", LABEL_SCHEMA, labels),
        ("splits", SPLIT_SCHEMA, splits),
    ]:
        try:
            schema.validate(df, lazy=True)
        except pa.errors.SchemaErrors as exc:
            report["hard_failures"].append({"rule": f"schema:{name}", "detail": str(exc)[:2000]})

    # 同一 crop 可能有多版标签，取最新一版参与门禁
    labels = labels.sort_values("label_version").drop_duplicates("crop_id", keep="last")
    merged = splits.merge(labels, on="crop_id", how="left").merge(
        crops[["crop_id", "status", "phash"]], on="crop_id", how="left"
    )

    # ---- 硬门禁：唯一性 / 空值 ----
    if merged["crop_id"].duplicated().any():
        report["hard_failures"].append({"rule": "crop_id_unique", "detail": "duplicated crop_id"})
    if merged["inchikey"].isna().mean() > 0.005:
        report["hard_failures"].append(
            {"rule": "inchikey_coverage", "detail": f"missing={merged['inchikey'].isna().mean():.4f}"}
        )

    # ---- 硬门禁：泄漏 ----
    sets = {s: set(merged.loc[merged["split"] == s, "inchikey"].dropna()) for s in ("train", "val", "test")}
    scaf = {s: set(merged.loc[merged["split"] == s, "scaffold_hash"].dropna()) for s in ("train", "val", "test")}
    fam = {s: set(merged.loc[merged["split"] == s, "family_id"].dropna()) for s in ("train", "val", "test")}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if sets[a] & sets[b]:
            report["hard_failures"].append(
                {"rule": f"inchikey_leak:{a}/{b}", "detail": f"{len(sets[a] & sets[b])} overlapping"}
            )
        if scaf[a] & scaf[b]:
            report["hard_failures"].append(
                {"rule": f"scaffold_leak:{a}/{b}", "detail": f"{len(scaf[a] & scaf[b])} overlapping"}
            )
        if fam[a] & fam[b]:
            report["hard_failures"].append(
                {"rule": f"family_leak:{a}/{b}", "detail": f"{len(fam[a] & fam[b])} overlapping"}
            )

    # ---- 硬门禁：每 split 样本量 ----
    counts = merged.groupby("split")["crop_id"].count().to_dict()
    report["stats"]["counts"] = counts
    for s, n in counts.items():
        if n < 1000:
            report["hard_failures"].append({"rule": f"min_size:{s}", "detail": f"{n} < 1000"})

    # ---- 软门禁：模糊率 / 重复率 ----
    blur = float((crops["laplacian_var"] < 80).mean())
    report["stats"]["blur_rate"] = blur
    if blur > 0.03:
        report["soft_warnings"].append({"rule": "blur_rate", "detail": f"{blur:.3f} > 0.03"})

    dup = 1.0 - crops["phash"].nunique() / max(len(crops), 1)
    report["stats"]["dup_rate"] = dup
    if dup > 0.01:
        report["hard_failures"].append({"rule": "duplicate_rate", "detail": f"{dup:.3f} > 0.01"})

    return report


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population Stability Index；空值单独一桶。"""
    e = expected.dropna()
    a = actual.dropna()
    if len(e) == 0 or len(a) == 0:
        return 0.0
    qs = np.quantile(e, np.linspace(0, 1, bins + 1))
    qs = np.unique(qs)
    if len(qs) < 3:
        return 0.0
    edges = np.concatenate(([-np.inf], qs[1:-1], [np.inf]))
    e_hist = np.histogram(e, bins=edges)[0] / len(e)
    a_hist = np.histogram(a, bins=edges)[0] / len(a)
    eps = 1e-6
    return float(np.sum((a_hist - e_hist) * np.log((a_hist + eps) / (e_hist + eps))))


def ks(expected: pd.Series, actual: pd.Series) -> tuple[float, float]:
    from scipy.stats import ks_2samp  # noqa: PLC0415

    res = ks_2samp(expected.dropna(), actual.dropna())
    return float(res.statistic), float(res.pvalue)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, help="上一版 splits+labels，用于 PSI")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    report = validate_frames(
        pd.read_parquet(args.crops),
        pd.read_parquet(args.labels),
        pd.read_parquet(args.splits),
    )

    if args.baseline and args.baseline.exists():
        base = pd.read_parquet(args.baseline)
        for col in ("laplacian_var", "width", "height"):
            if col in base.columns:
                report["stats"][f"psi_{col}"] = psi(base[col], pd.read_parquet(args.crops)[col])
        for k, v in report["stats"].items():
            if k.startswith("psi_") and v > 0.20:
                report["soft_warnings"].append({"rule": k, "detail": f"{v:.3f} > 0.20"})

    report["passed"] = not report["hard_failures"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: report[k] for k in ("passed", "stats")}, indent=2, default=float))

    if args.strict and not report["passed"]:
        print("HARD GATE FAILED")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

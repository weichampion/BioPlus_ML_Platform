#!/usr/bin/env python3
"""把 HuggingFace `uoft-cs/cifar10` 的 parquet 转成平台源清单（真实数据接入）。

CIFAR-10：60,000 张 32×32 真实图片，10 类。
- 输出：`{out}/images/<split>/<class>/<id>.png` + `{out}/sources.jsonl`
- source manifest 与 SPEC §7.3 完全一致：每行一个文档，annotations 给全图分类标签。
- 不做重采样/增强，图像保持原始 32×32；数据集门禁用 `--min-side-px 32`。

用法：
    python scripts/import_cifar10.py --train train.parquet --test test.parquet --out /data/biopulse/raw/cifar10
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def _image_bytes(value) -> bytes:
    if isinstance(value, dict):
        return value["bytes"]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise TypeError(f"unsupported image cell: {type(value)!r}")


def _label(value) -> tuple[int, str]:
    if isinstance(value, str):
        return CLASSES.index(value), value
    return int(value), CLASSES[int(value)]


def convert(parquet: Path, split: str, out: Path, limit_per_class: int = 0) -> list[dict]:
    table = pq.read_table(parquet)
    rows: list[dict] = []
    counts: dict[int, int] = {}
    for idx, row in enumerate(table.to_pylist()):
        label_id, label = _label(row["label"])
        if limit_per_class and counts.get(label_id, 0) >= limit_per_class:
            continue
        counts[label_id] = counts.get(label_id, 0) + 1
        data = _image_bytes(row["img"])
        img = Image.open(io.BytesIO(data)).convert("RGB")
        dst = out / "images" / split / label / f"{split}-{idx:06d}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, format="PNG", optimize=False)
        image_id = f"cifar10-{split}-{idx:06d}"
        rows.append({
            "source_uri": str(dst),
            "source": "cifar10",
            "license": "research-only (CIFAR-10)",
            "meta": {
                "slide_id": image_id,
                "patient_id": image_id,
                "cifar_split": split,
                "class_id": label_id,
                "original_label": label,
            },
            "annotations": [{"page_no": 0, "bbox": None, "label": {"label": label}}],
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sources", type=Path, default=None)
    ap.add_argument("--limit-per-class", type=int, default=0, help="调试用：每类最多 N 张；0 = 全部")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = convert(args.train, "train", args.out, args.limit_per_class)
    if args.test:
        rows += convert(args.test, "test", args.out, args.limit_per_class)
    sources = args.sources or (args.out / "sources.jsonl")
    with open(sources, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"sources": str(sources), "images": len(rows), "classes": CLASSES}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

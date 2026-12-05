"""合成源数据（测试 / 演示用）：生成图片或 PDF + 源清单 JSONL，格式与真实接入一致。"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OCSR_POOL = ["CCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "c1ccncc1", "C1CCCCC1N", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
             "O=C(O)c1ccccc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Nc1ccc(O)cc1", "c1ccc2ccccc2c1"]
COLORS = [(200, 40, 40), (40, 160, 40), (40, 40, 200), (200, 160, 30), (120, 40, 160)]


def _scribble(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], rng: random.Random, color=(0, 0, 0)) -> None:
    x1, y1, x2, y2 = box
    for _ in range(rng.randint(6, 12)):
        pts = [(rng.randint(x1, x2), rng.randint(y1, y2)) for _ in range(rng.randint(2, 4))]
        draw.line(pts, fill=color, width=rng.randint(1, 3))
    for _ in range(rng.randint(1, 3)):
        cx, cy, r = rng.randint(x1, x2), rng.randint(y1, y2), rng.randint(4, 14)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=2)


def classification_sources(out: Path, classes: list[str], per_class: int = 30, seed: int = 0,
                           size: int = 96) -> Path:
    rng = random.Random(seed)  # noqa: S311 - 非安全用途
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for ci, cls in enumerate(classes):
        for i in range(per_class):
            color = COLORS[ci % len(COLORS)]
            tint = tuple(int(0.75 * 235 + 0.25 * c) for c in color)      # 背景按类着色：可分的合成信号
            img = Image.new("RGB", (size, size), tint)
            d = ImageDraw.Draw(img)
            for _ in range(rng.randint(3, 7)):
                x, y = rng.randint(0, size - 20), rng.randint(0, size - 20)
                w, h = rng.randint(8, 30), rng.randint(8, 30)
                d.rectangle((x, y, x + w, y + h), fill=color if rng.random() < 0.7 else (90, 90, 90))
            _scribble(d, (0, 0, size - 1, size - 1), rng, (20, 20, 20))
            p = out / f"{cls}-{i:03d}.png"
            img.save(p)
            slide = f"slide-{ci}-{i // 3}"
            lines.append({"source_uri": str(p), "source": "synthetic", "license": "CC0",
                          "meta": {"slide_id": slide, "patient_id": f"pat-{ci}-{i // 6}",
                                   "scanner": "A" if i % 2 else "B", "magnification": "20x"},
                          "annotations": [{"page_no": 0, "bbox": None, "label": {"label": cls}}]})
    manifest = out / "sources.jsonl"
    manifest.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return manifest


def family_smiles(family: int, j: int) -> str:
    """每个专利家族一个独立 scaffold（环大小 = 3 + family），家族内取代基不同 → InChIKey 各不相同。"""
    ring = 3 + family
    return f"C1{'C' * (ring - 1)}1{'C' * (j + 1)}"


def ocsr_sources(out: Path, docs: int = 30, pages: int = 1, per_page: int = 2, seed: int = 0,
                 extras: bool = True) -> Path:
    """每份 PDF 一个 family_id；extras 额外放入：近重复图、模糊图、非法标签图（用于验证去重/隔离/拒绝）。"""
    import pymupdf  # noqa: PLC0415

    rng = random.Random(seed)  # noqa: S311 - 非安全用途
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for di in range(docs):
        pdf = pymupdf.open()
        anns = []
        for pn in range(pages):
            page_img = Image.new("RGB", (600, 800), "white")
            d = ImageDraw.Draw(page_img)
            for k in range(per_page):
                y = 40 + k * 250
                box = (60, y, 540, y + 200)
                _scribble(d, box, rng)
                anns.append({"page_no": pn, "bbox": [box[0] / 600, box[1] / 800, box[2] / 600, box[3] / 800],
                             "label": {"smiles": family_smiles(di, pn * per_page + k)}})
            buf = io.BytesIO()
            page_img.save(buf, format="PNG")
            page = pdf.new_page(width=600, height=800)
            page.insert_image(page.rect, stream=buf.getvalue())
        p = out / f"patent-{di:03d}.pdf"
        pdf.save(p)
        lines.append({"source_uri": str(p), "source": "patent", "license": "public",
                      "meta": {"family_id": f"fam-{di}"}, "annotations": anns})
    if extras:
        base = Image.new("RGB", (300, 220), "white")
        _scribble(ImageDraw.Draw(base), (10, 10, 290, 210), rng)
        base.save(out / "single.png")
        base.save(out / "single-dup.png", quality=95)          # 近重复（同图另存）
        base.filter(ImageFilter.GaussianBlur(8)).save(out / "blurred.png")
        for name, smiles in (("single.png", "CCN"), ("single-dup.png", "CCN"), ("blurred.png", "CCC"),
                             ("bad-label.png", "")):
            if name == "bad-label.png":
                base.rotate(90, expand=True).save(out / name)
            lines.append({"source_uri": str(out / name), "source": "paper", "license": "public",
                          "meta": {"family_id": f"fam-{name}"},
                          "annotations": [{"page_no": 0, "bbox": None, "label": {"smiles": smiles}}]})
    manifest = out / "sources.jsonl"
    manifest.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return manifest

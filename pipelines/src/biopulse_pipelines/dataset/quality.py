"""图像质量与近重复特征（SPEC §7.5 filters / §7.3 dedupe）：Laplacian 方差、pHash、汉明距离。纯 numpy。"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float64)


def laplacian_var(img: Image.Image) -> float:
    """3×3 Laplacian 响应的方差；越小越模糊（默认阈值 80）。"""
    g = _gray(img)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1])
    return float(lap.var())


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m


_D32 = _dct_matrix(32)


def phash(img: Image.Image) -> str:
    """经典 pHash：32×32 灰度 → 2D DCT → 左上 8×8（去 DC）与中位数比较 → 64 bit（16 位十六进制）。"""
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    dct = _D32 @ g @ _D32.T
    low = dct[:8, :8].flatten()
    med = np.median(low[1:])
    bits = 0
    for v in low:
        bits = (bits << 1) | int(v > med)
    return f"{bits:016x}"


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def phash_bands(h: str, bands: int = 4) -> list[str]:
    """LSH 分桶：64 bit 拆成 4 段 16 bit；汉明距离 ≤ 3 的两张图必有一段完全相同（鸽巢原理）。"""
    width = 16 // bands
    return [f"{i}:{h[i * width:(i + 1) * width]}" for i in range(bands)]


def image_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()

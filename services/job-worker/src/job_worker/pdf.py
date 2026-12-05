"""PDF/图像 → 页面 PNG（PyMuPDF）。渲染参数（dpi）进入幂等键 `(sha256, dpi, render_ver)`（SPEC §7.3）。"""

from __future__ import annotations

RENDER_VERSION = "r1"


def page_count(data: bytes, kind: str) -> int:
    if kind != "pdf":
        return 1
    import pymupdf as fitz  # noqa: PLC0415

    with fitz.open(stream=data, filetype="pdf") as doc:
        return doc.page_count


def render_page(data: bytes, kind: str, page_no: int, dpi: int = 200) -> bytes:
    if kind != "pdf":
        return data
    import pymupdf as fitz  # noqa: PLC0415

    with fitz.open(stream=data, filetype="pdf") as doc:
        page = doc.load_page(page_no)
        pix = page.get_pixmap(dpi=dpi, alpha=False, colorspace=fitz.csRGB)
        return pix.tobytes("png")

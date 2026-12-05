"""图像解码与预处理（SPEC §10.3 / §5.6）。

- 显式转 RGB，忽略 ICC profile（禁用自动色彩转换）；
- 缩放使用面积插值：PIL `Image.BOX` 在下采样时与 OpenCV `INTER_AREA` 等价；
- mean/std 来自 preprocess.yaml，写入 manifest。
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 40_000_000 + 1   # SPEC §5.6 ≤ 40MP；超出由 validate 给出明确错误码

_INTERP = {"INTER_AREA": Image.Resampling.BOX, "INTER_LINEAR": Image.Resampling.BILINEAR,
           "INTER_CUBIC": Image.Resampling.BICUBIC}


class ImageError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code   # invalid_image / image_too_small / payload_too_large


@dataclass(frozen=True)
class PreprocessConfig:
    size: tuple[int, int] = (384, 384)
    interpolation: str = "INTER_AREA"
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    color: str = "RGB"
    keep_aspect: bool = True
    pad_value: int = 255
    dtype: str = "float16"
    version: str = "v1"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, text: str) -> PreprocessConfig:
        d = yaml.safe_load(text) or {}
        if "size" in d:
            d["size"] = tuple(d["size"])
        for k in ("mean", "std"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_yaml(self) -> str:
        d = asdict(self)
        d["size"] = list(self.size)
        d["mean"], d["std"] = list(self.mean), list(self.std)
        return yaml.safe_dump(d, sort_keys=True)

    def sha256(self) -> str:
        """缓存 key 的 preprocess_hash（SPEC §10.4 L2）。"""
        d = asdict(self)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=list).encode()).hexdigest()


@dataclass(frozen=True)
class DecodedImage:
    image: Image.Image
    width: int
    height: int
    sha256: str


def decode_image(data: bytes, *, max_bytes: int = 20 * 1024 * 1024, max_pixels: int = 40_000_000,
                 min_side: int = 32) -> DecodedImage:
    if len(data) > max_bytes:
        raise ImageError("payload_too_large", f"image {len(data)} bytes > {max_bytes}")
    try:
        img = Image.open(io.BytesIO(data))
        w, h = img.size
        if w * h > max_pixels:
            raise ImageError("payload_too_large", f"image {w}x{h} exceeds {max_pixels} pixels")
        img.load()
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageError("invalid_image", f"cannot decode image: {exc.__class__.__name__}") from exc
    if min(w, h) < min_side:
        raise ImageError("image_too_small", f"image {w}x{h} smaller than {min_side}px")
    img.info.pop("icc_profile", None)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return DecodedImage(img, w, h, hashlib.sha256(data).hexdigest())


def crop_normalized(img: Image.Image, bbox: list[float], margin: float = 0.02) -> Image.Image:
    """bbox 为归一化 [x1,y1,x2,y2]；外扩 margin 后裁剪。"""
    w, h = img.size
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0.0, x1 - margin), max(0.0, y1 - margin)
    x2, y2 = min(1.0, x2 + margin), min(1.0, y2 + margin)
    box = (int(x1 * w), int(y1 * h), max(int(x2 * w), int(x1 * w) + 1), max(int(y2 * h), int(y1 * h) + 1))
    return img.crop(box)


def preprocess(img: Image.Image, cfg: PreprocessConfig) -> np.ndarray:
    """→ CHW float 张量（按 cfg.dtype）。训练与在线必须调用同一函数（FR-SERVE-06）。"""
    tw, th = cfg.size
    resample = _INTERP[cfg.interpolation]
    if cfg.keep_aspect:
        scale = min(tw / img.width, th / img.height)
        nw, nh = max(1, round(img.width * scale)), max(1, round(img.height * scale))
        resized = img.resize((nw, nh), resample=resample)
        canvas = Image.new("RGB", (tw, th), (cfg.pad_value,) * 3)
        canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
        img = canvas
    else:
        img = img.resize((tw, th), resample=resample)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(cfg.mean, dtype=np.float32)) / np.asarray(cfg.std, dtype=np.float32)
    return arr.transpose(2, 0, 1).astype(cfg.dtype)

"""数据集构建阶段（SPEC §7.3）。全部是"按分区处理行"的纯函数，Spark 与本地引擎共用。

| 阶段 | 幂等键 | 输出 |
| ingest | source_sha256 | bronze（内容寻址）+ 文档行 |
| render | (sha256, dpi, render_ver) | silver-pages |
| crop   | (page_id, bbox, margin) | silver-items（内容寻址）+ 样本行（含质量特征、pHash） |
| dedupe | phash（LSH 分桶） | 剔除近重复 |
| split  | split_version + groupKey ∪ leakageKeys 连通分量（驱动端） | train/val/test |
| pack   | (shard_id, content_hash) | gold-datasets WebDataset 分片 |

FR-DATA-05：前三个阶段写对象前先按确定性 key 检查是否已存在，命中即跳过（增量重跑）。

源清单（JSONL，每行一个文档）：
    {"source_uri": "s3://raw/patent-123.pdf" | "/abs/path.png", "source": "patent", "license": "CC-BY",
     "meta": {"family_id": "...", "patient_id": "..."},
     "annotations": [{"page_no": 0, "bbox": [x1,y1,x2,y2] | null, "label": {...}, "meta": {...}}]}
有标注的数据直接用标注框（"detect" 阶段即读取标注）；无标注的页面检测走 Ray Data + Triton（未实现，见 Detector）。
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from biopulse_chem_ops.image import crop_normalized
from biopulse_core.config import Settings
from biopulse_core.storage import content_key, make_object_store, parse_uri, sha256_bytes
from biopulse_tasks import TaskSpec, get_plugin
from biopulse_tasks.validation import validate
from PIL import Image

from .quality import hamming, image_bytes, laplacian_var, phash, phash_bands

log = logging.getLogger(__name__)
RENDER_VERSION = "r1"
HUMAN = "human"          # 源清单 meta.label_source：标签来自人工复核


@dataclass(frozen=True)
class Filters:
    """SPEC §7.5 filters。不达标的样本标记 quarantine（软门禁：隔离不阻断，FR-DATA-13）。"""
    min_laplacian_var: float = 80.0
    min_side_px: int = 48
    max_phash_hamming: int = 6


@dataclass(frozen=True)
class StageContext:
    """可 pickle：Spark executor 端据此重建对象存储客户端与 TaskSpec。"""
    settings: dict
    task_spec: dict
    split_version: str = "v1"
    dpi: int = 300
    margin: float = 0.02
    filters: Filters = field(default_factory=Filters)

    def store(self):
        return _store_cache(json.dumps(self.settings, sort_keys=True))

    def spec(self) -> TaskSpec:
        return _spec_cache(json.dumps(self.task_spec, sort_keys=True))


_stores: dict[str, object] = {}
_specs: dict[str, TaskSpec] = {}


def _store_cache(key: str):
    if key not in _stores:
        _stores[key] = make_object_store(Settings(**json.loads(key)))
    return _stores[key]


def _spec_cache(key: str) -> TaskSpec:
    if key not in _specs:
        _specs[key] = TaskSpec.model_validate(json.loads(key))
    return _specs[key]


def settings_dict(s: Settings) -> dict:
    keep = ("object_store", "object_store_root", "minio_endpoint", "minio_access_key", "minio_secret_key",
            "internal_token")
    return {k: v for k, v in asdict(s).items() if k in keep}


# ---------------------------------------------------------------------------
# 读取原始字节
# ---------------------------------------------------------------------------
def read_source(uri: str, store) -> bytes:
    if uri.startswith(("s3://", "local://")):
        bucket, key = parse_uri(uri)
        return store.get_bytes(bucket, key)
    return Path(uri).read_bytes()


def sniff(data: bytes) -> str:
    return "pdf" if data[:5] == b"%PDF-" else "image"


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------
def ingest_partition(rows: Iterable[dict], ctx: StageContext) -> Iterator[dict]:
    store = ctx.store()
    for doc in rows:
        try:
            data = read_source(doc["source_uri"], store)
        except (FileNotFoundError, OSError) as exc:
            yield {"_error": "source_missing", "source_uri": doc.get("source_uri"), "detail": str(exc)}
            continue
        sha = sha256_bytes(data)
        kind = sniff(data)
        key = content_key(sha, "pdf" if kind == "pdf" else "", "raw")
        if not store.exists("bronze", key):           # 幂等键 source_sha256
            store.put_bytes("bronze", key, data)
        yield {"doc_sha": sha, "source_uri": doc["source_uri"], "bronze_uri": store.uri("bronze", key),
               "kind": kind, "source": doc.get("source", "unknown"), "license": doc.get("license"),
               "meta": doc.get("meta") or {}, "annotations": doc.get("annotations") or []}


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------
def _render(data: bytes, page_no: int, dpi: int) -> bytes:
    import pymupdf  # noqa: PLC0415

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return doc.load_page(page_no).get_pixmap(dpi=dpi, alpha=False, colorspace=pymupdf.csRGB).tobytes("png")


def render_partition(rows: Iterable[dict], ctx: StageContext) -> Iterator[dict]:
    store = ctx.store()
    for doc in rows:
        if "_error" in doc:
            yield doc
            continue
        pages: dict[int, list[dict]] = {}
        for ann in doc["annotations"]:
            pages.setdefault(int(ann.get("page_no", 0)), []).append(ann)
        raw = None
        for page_no, anns in sorted(pages.items()):
            if doc["kind"] == "image":
                page_uri = doc["bronze_uri"]
            else:
                # 幂等键 (sha256, dpi, render_ver)
                key = f"{RENDER_VERSION}/{doc['doc_sha'][:2]}/{doc['doc_sha']}/dpi{ctx.dpi}/p{page_no:05d}.png"
                if not store.exists("silver-pages", key):
                    raw = raw if raw is not None else read_source(doc["bronze_uri"], store)
                    try:
                        store.put_bytes("silver-pages", key, _render(raw, page_no, ctx.dpi))
                    except (ValueError, IndexError, RuntimeError) as exc:
                        yield {"_error": "render_failed", "source_uri": doc["source_uri"], "page_no": page_no,
                               "detail": str(exc)}
                        continue
                page_uri = store.uri("silver-pages", key)
            yield {"page_id": f"{doc['doc_sha'][:20]}-p{page_no}", "page_no": page_no, "page_uri": page_uri,
                   "doc_sha": doc["doc_sha"], "source_uri": doc["source_uri"], "source": doc["source"],
                   "license": doc["license"], "doc_meta": doc["meta"], "annotations": anns}


# ---------------------------------------------------------------------------
# detect（可插拔）+ crop
# ---------------------------------------------------------------------------
class Detector(Protocol):
    """无标注页面的检测（生产：Ray Data + Triton ocsr_detector，FR-DATA-07）。"""

    def detect(self, page: Image.Image) -> list[list[float]]: ...


def item_id_for(page_id: str, bbox: list[float] | None, margin: float) -> str:
    raw = f"{page_id}|{[round(v, 4) for v in bbox] if bbox else 'full'}|{margin}"
    return "it" + hashlib.sha256(raw.encode()).hexdigest()[:24]


def crop_partition(rows: Iterable[dict], ctx: StageContext) -> Iterator[dict]:
    store = ctx.store()
    spec = ctx.spec()
    plugin = get_plugin(spec.task_type)
    schema = plugin.label_schema(spec)
    f = ctx.filters
    for page in rows:
        if "_error" in page:
            yield page
            continue
        img = Image.open(io.BytesIO(read_source(page["page_uri"], store))).convert("RGB")
        for ann in page["annotations"]:
            bbox = ann.get("bbox")
            crop = crop_normalized(img, bbox, ctx.margin) if bbox else img
            data = image_bytes(crop)
            sha = sha256_bytes(data)
            key = content_key(sha, "png", "crops")
            if not store.exists("silver-items", key):
                store.put_bytes("silver-items", key, data)
            payload = ann.get("label") or {}
            errors = validate(payload, schema)                       # FR-DATA-04
            w, h = crop.size
            lap = laplacian_var(crop)
            status = "ok"
            reasons = []
            if errors:
                status, reasons = "rejected", errors[:3]
            elif min(w, h) < f.min_side_px:
                status, reasons = "quarantine", [f"min_side {min(w, h)} < {f.min_side_px}"]
            elif lap < f.min_laplacian_var:
                status, reasons = "quarantine", [f"laplacian_var {lap:.1f} < {f.min_laplacian_var}"]
            rec = {
                "item_id": item_id_for(page["page_id"], bbox, ctx.margin), "page_id": page["page_id"],
                "doc_sha": page["doc_sha"], "source_uri": page["source_uri"], "source": page["source"],
                "license": page["license"], "page_no": page["page_no"], "bbox": bbox,
                "crop_uri": store.uri("silver-items", key), "crop_sha256": sha, "width": w, "height": h,
                "laplacian_var": round(lap, 3), "phash": phash(crop), "payload": payload,
                "status": status, "status_reasons": reasons,
                **page["doc_meta"], **(ann.get("meta") or {}),
            }
            rec = plugin.dataset_enrich(spec, rec)
            rec["label_key"] = plugin.label_key(spec, payload) if not errors else None
            yield rec


# ---------------------------------------------------------------------------
# dedupe（LSH 分桶 → 桶内两两比较）
# ---------------------------------------------------------------------------
def merge_same_item(copies: Iterable[dict]) -> dict:
    """同一 item_id（内容完全相同）的多条记录合并为一条，人工复核标签优先（FR-DATA-15）。

    保留原始来源的溯源与泄漏键（否则会跨 split 泄漏），只用人工记录覆盖标签及由标签派生的字段。
    """
    rows = sorted(copies, key=lambda r: (r["status"] != "ok", str(r["source_uri"]), str(r.get("label_key"))))
    human = sorted((r for r in rows if r.get("label_source") == HUMAN and r["status"] == "ok"),
                   key=lambda r: str(r.get("reviewed_at")))
    base = [r for r in rows if r.get("label_source") != HUMAN]
    if not human:
        return rows[0]
    if not base:
        return human[-1]
    keep = {k: base[0].get(k) for k in ("source_uri", "source", "license", "page_id", "doc_sha", "page_no", "bbox")}
    return {**base[0], **{k: v for k, v in human[-1].items() if v is not None}, **keep}


def band_keys(item: dict) -> Iterator[tuple[str, dict]]:
    if item.get("status") == "ok":
        slim = {"item_id": item["item_id"], "phash": item["phash"], "human": item.get("label_source") == HUMAN}
        for b in phash_bands(item["phash"]):
            yield b, slim


def duplicates_in_bucket(bucket: Iterable[dict], max_hamming: int) -> Iterator[str]:
    """桶内近重复：人工复核过的优先保留，其次 item_id 最小者，其余输出为待剔除。"""
    members = sorted(bucket, key=lambda r: (not r.get("human"), r["item_id"]))
    for i, a in enumerate(members):
        for b in members[:i]:
            if hamming(a["phash"], b["phash"]) <= max_hamming:
                yield a["item_id"]
                break


def metadata(r: dict) -> dict:
    """进入驱动端门禁 / 落库的轻量元数据（不含图像字节）。"""
    return {k: v for k, v in r.items() if k not in ("annotations",)}

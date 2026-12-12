"""数据集构建编排：ingest → render → crop → dedupe → split → validate → pack → publish（SPEC §7.3）。

- 硬门禁失败（FR-DATA-13）：不打包、不发布，门禁报告写到 silver-items/reports/ 供排查；
- 门禁报告绑定 manifest_sha256（FR-DATA-14）；
- manifest 与分片写入 gold-datasets/{task}/{version}/，同名不同内容拒绝（版本不可变，FR-DATA-02）；
- 发布 = datasets + items 同事务写入目录（FR-DATA-11/12 血缘的起点）。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
import logging
import math
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml
from biopulse_core.datasets import DatasetCatalog, item_set_sha256
from biopulse_core.storage import ObjectExistsError, parse_uri
from biopulse_core.webdataset import shard_sha256, write_shard
from biopulse_tasks import get_plugin
from biopulse_tasks.datagates import run_data_gates
from biopulse_tasks.splits import component_split

from .engine import Engine
from .stages import (
    Filters,
    StageContext,
    band_keys,
    crop_partition,
    duplicates_in_bucket,
    ingest_partition,
    merge_same_item,
    metadata,
    read_source,
    render_partition,
)

log = logging.getLogger(__name__)
HIST_FEATURES = ("laplacian_var", "width", "height")


@dataclass
class BuildRequest:
    task: str
    version: str
    source_manifest: str
    split_version: str = "v1"
    dpi: int = 300
    margin: float = 0.02
    filters: Filters = field(default_factory=Filters)
    thresholds: dict = field(default_factory=dict)        # 覆盖 SPEC §7.6 默认阈值（如 min_per_split）
    shard_size: int = 1000
    git_sha: str = ""
    image_digest: str = ""


@dataclass
class BuildResult:
    passed: bool
    task: str
    version: str
    gate_report: dict
    counts: dict
    manifest_uri: str | None = None
    manifest_sha256: str | None = None
    snapshot: int | None = None
    report_uri: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- 统计 / PSI
def histogram(values: list[float], bins: int = 10) -> dict:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"edges": [], "counts": []}
    edges = np.unique(np.quantile(arr, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        edges = np.array([arr.min(), arr.min() + 1.0])
    counts, _ = np.histogram(arr, bins=edges)
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def psi_against(prev_hist: dict, values: list[float]) -> float | None:
    """PSI：沿用上一版本的分箱边界（SPEC §7.6 分类 PSI ≤ 0.15 / §12.3 漂移 PSI > 0.2）。"""
    edges = prev_hist.get("edges") or []
    if len(edges) < 2 or not values:
        return None
    e = np.asarray(prev_hist["counts"], dtype=float)
    a, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=np.asarray(edges))
    e, a = e / max(e.sum(), 1), a / max(a.sum(), 1)
    eps = 1e-6
    return float(np.sum((a - e) * np.log((a + eps) / (e + eps))))


# ----------------------------------------------------------------------------- pack
def pack_partition(shards, ctx: StageContext):
    store = ctx.store()
    slice_keys = list(ctx.spec().metrics.slices)
    for sh in shards:
        samples = []
        for r in sh["items"]:
            bucket, key = parse_uri(r["crop_uri"])
            meta = {k: r.get(k) for k in ("item_id", "split", "group_key", "label_key", "source", "page_no",
                                          "bbox", "width", "height")}
            meta["label"] = r["payload"]
            meta.update({k: r.get(k) for k in slice_keys if r.get(k) is not None})   # 评估切片（FR-TRAIN-06）
            samples.append((r["item_id"], store.get_bytes(bucket, key), meta))
        data, n = write_shard(samples)
        sha = shard_sha256(data)
        key = f"{sh['prefix']}/{sh['split']}/shard-{sh['index']:05d}-{sha[:16]}.tar"
        if not store.exists("gold-datasets", key):
            store.put_bytes("gold-datasets", key, data)
        yield {"split": sh["split"], "index": sh["index"], "key": key, "sha256": sha, "count": n, "bytes": len(data)}


def _read_manifest_rows(req: BuildRequest, engine: Engine, ctx: StageContext):
    src = req.source_manifest
    if "," in src:                                   # 多份清单（原始数据 + 人工复核回流）
        texts = [read_source(s.strip(), ctx.store()).decode() for s in src.split(",") if s.strip()]
        return engine.parallelize([json.loads(x) for t in texts for x in t.splitlines() if x.strip()])
    if src.startswith(("s3://", "local://")) and engine.name == "local":
        tmp = Path(tempfile.mkdtemp()) / "sources.jsonl"
        tmp.write_bytes(read_source(src, ctx.store()))
        src = str(tmp)
    if engine.name == "spark" and src.startswith(("s3://", "local://")):
        # 清单由驱动端经对象存储客户端读取再分发：桶前缀、凭据与其它阶段一致，也不需要 hadoop-aws
        text = read_source(src, ctx.store()).decode()
        return engine.parallelize([json.loads(x) for x in text.splitlines() if x.strip()])
    return engine.read_jsonl(src)


def _task_checks(plugin, thresholds: dict) -> list:
    out = []
    for check in plugin.data_checks():
        params = inspect.signature(check).parameters
        kw = {k: thresholds[k] for k in params if k in thresholds}
        out.append((lambda c, k: (lambda recs: c(recs, **k)))(check, kw))  # noqa: B023
    return out


# ----------------------------------------------------------------------------- 主流程
def build_dataset(req: BuildRequest, *, engine: Engine, settings: dict, catalog: DatasetCatalog, specs) -> BuildResult:
    spec, spec_version = specs.get_versioned(req.task)
    plugin = get_plugin(spec.task_type)
    ctx = StageContext(settings=settings, task_spec=spec.to_spec_dict(), split_version=req.split_version,
                       dpi=req.dpi, margin=req.margin, filters=req.filters)
    store = ctx.store()
    prefix = f"{spec.task_type.value}/{req.version}"

    # ---- ingest → render → crop（分布式）
    rows = (_read_manifest_rows(req, engine, ctx)
            .map_partitions(ingest_partition, ctx)
            .map_partitions(render_partition, ctx)
            .map_partitions(crop_partition, ctx)
            .cache())
    errors = rows.filter(lambda r: "_error" in r).collect()
    items = (rows.filter(lambda r: "_error" not in r)
             .flat_map(lambda r: [(r["item_id"], r)]).group_by_key()
             .flat_map(lambda kv: [{**merge_same_item(kv[1]), "copies": len(kv[1])}])
             .cache())

    # ---- dedupe（LSH 分桶，桶内比较；剔除集合回收到驱动端再广播过滤）
    max_h = req.filters.max_phash_hamming
    dup_ids = set(items.flat_map(band_keys).group_by_key()
                  .flat_map(lambda kv: duplicates_in_bucket(kv[1], max_h)).collect())

    def mark_dup(r):
        if r["item_id"] in dup_ids and r["status"] == "ok":
            return {**r, "status": "duplicate", "status_reasons": ["near-duplicate phash"]}
        return r

    meta_rows = [metadata(r) for r in items.map(mark_dup).collect()]
    status_counts = Counter(r["status"] for r in meta_rows)
    merged = sum(r["copies"] - 1 for r in meta_rows)             # 内容完全相同、已合并掉的份数
    if merged:
        status_counts["duplicate"] += merged
    # ---- split（驱动端，只有元数据）：按 groupKey ∪ leakageKeys 的连通分量整体分配（FR-DATA-03）
    ok = component_split([r for r in meta_rows if r["status"] == "ok"], spec.data.group_key,
                         list(spec.data.leakage_keys), spec.data.ratios, req.split_version)

    # ---- validate（驱动端，只有元数据）
    gate = run_data_gates(ok, group_key="split_group", leakage_keys=list(spec.data.leakage_keys),
                          manifest_sha256="", dedupe_key="phash", thresholds=req.thresholds,
                          task_checks=_task_checks(plugin, req.thresholds))
    comp = Counter(r["split_group"] for r in ok)
    gate["stats"]["split_components"] = len(comp)
    gate["stats"]["largest_component_ratio"] = (max(comp.values()) / len(ok)) if ok else 0.0
    if ok and gate["stats"]["largest_component_ratio"] > 0.2:   # 分量过大：泄漏键把数据粘成一团
        gate["soft_warnings"].append({"rule": "largest_component_ratio",
                                      "detail": f"{gate['stats']['largest_component_ratio']:.3f} > 0.2"})
    total = max(len(meta_rows) + merged, 1)
    quarantine_rate = status_counts.get("quarantine", 0) / total
    if quarantine_rate > 0.03:
        gate["soft_warnings"].append({"rule": "quarantine_rate", "detail": f"{quarantine_rate:.3f} > 0.03"})
    if errors:
        gate["soft_warnings"].append({"rule": "source_errors", "detail": f"{len(errors)} documents/pages failed",
                                      "examples": errors[:5]})
    hists = {f: histogram([float(r[f]) for r in ok]) for f in HIST_FEATURES}
    prev = catalog.previous(spec.task_type.value, req.version)
    if prev:
        for f in HIST_FEATURES:
            v = psi_against((prev["stats_json"] or {}).get("hist", {}).get(f, {}), [float(r[f]) for r in ok])
            if v is not None:
                gate["stats"][f"psi_{f}"] = v
                if v > 0.2:
                    gate["soft_warnings"].append({"rule": f"psi_{f}", "detail": f"{v:.3f} > 0.2 vs {prev['version']}"})
    counts = {"items_total": len(meta_rows) + merged, **{f"status_{k}": v for k, v in status_counts.items()},
              **{s: n for s, n in Counter(r["split"] for r in ok).items()}, "source_errors": len(errors)}

    if not gate["passed"]:                                       # FR-DATA-13：硬门禁阻断发布
        key = f"reports/{prefix}/gate_report-{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%S}.json"
        store.put_bytes("silver-items", key, json.dumps(gate, indent=2, default=str).encode())
        return BuildResult(False, req.task, req.version, gate, counts, report_uri=store.uri("silver-items", key))

    # ---- pack
    shard_specs = []
    for split in ("train", "val", "test"):
        rs = sorted((r for r in ok if r["split"] == split), key=lambda r: r["item_id"])
        for i in range(math.ceil(len(rs) / req.shard_size)):
            shard_specs.append({"prefix": prefix, "split": split, "index": i,
                                "items": rs[i * req.shard_size:(i + 1) * req.shard_size]})
    shards = sorted(engine.parallelize(shard_specs, max(1, len(shard_specs))).map_partitions(pack_partition, ctx)
                    .collect(), key=lambda s: (s["split"], s["index"]))

    # ---- snapshot（Iceberg；本地引擎用 item 集合哈希派生）
    item_sha = item_set_sha256(r["item_id"] for r in ok)
    snapshot = engine.snapshot(ok, spec.task_type.value, req.version) or int(item_sha[:13], 16)
    label_map = hashlib.sha256(json.dumps(sorted((r["item_id"], r["label_key"]) for r in ok)).encode()).hexdigest()

    # ---- publish（SPEC §7.5 manifest）
    manifest = {
        "dataset_version": req.version,
        "task_type": spec.task_type.value,
        "task_spec": {"name": spec.name, "version": spec_version, "sha256": spec.sha256()},
        "iceberg_snapshot": snapshot,
        "split_version": req.split_version,
        "filters": asdict(req.filters) | {"dpi": req.dpi, "margin": req.margin},
        "counts": {s: sum(1 for r in ok if r["split"] == s) for s in ("train", "val", "test")},
        "hashes": {"item_set_sha256": item_sha, "label_map_sha256": label_map},
        "shards": [{k: s[k] for k in ("split", "key", "sha256", "count")} for s in shards],
        "pipeline": {"engine": engine.name, "git_sha": req.git_sha, "image_digest": req.image_digest},
        "source_manifest": req.source_manifest,
    }
    raw = yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True).encode()
    msha = hashlib.sha256(raw).hexdigest()
    try:
        store.put_bytes("gold-datasets", f"{prefix}/manifest.yaml", raw)
    except ObjectExistsError:
        from biopulse_core.datasets import DatasetExists  # noqa: PLC0415

        raise DatasetExists(f"{prefix} already exists with different content; bump the version") from None
    gate["manifest_sha256"] = msha                               # FR-DATA-14
    store.put_bytes("gold-datasets", f"{prefix}/gate_report.json",
                    json.dumps(gate, indent=2, sort_keys=True, default=str).encode())
    item_rows = ({"item_id": r["item_id"], "source_uri": r["source_uri"], "source_sha256": r["doc_sha"],
                  "group_key": r["group_key"], "split": r["split"], "status": r["status"],
                  "meta": {k: r.get(k) for k in ("crop_uri", "payload", "label_key", "phash", "bbox", "page_no",
                                                 "width", "height", "laplacian_var", "source", "license",
                                                 "label_source", "review_item_id", *spec.data.leakage_keys)}}
                 for r in ok)
    catalog.register(task_type=spec.task_type.value, task_spec=f"{spec.name}@{spec_version}", version=req.version,
                     snapshot=snapshot, split_version=req.split_version,
                     manifest_uri=store.uri("gold-datasets", f"{prefix}/manifest.yaml"), manifest_sha256=msha,
                     stats={"counts": counts, "hist": hists, **gate["stats"]}, gate_report=gate, item_rows=item_rows)
    return BuildResult(True, req.task, req.version, gate, counts, store.uri("gold-datasets", f"{prefix}/manifest.yaml"),
                       msha, snapshot)

"""读取已发布数据集（SPEC §7.5）：通过目录找到 manifest，校验 manifest/分片 hash 后按 split 迭代样本。"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass

import yaml
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.storage import parse_uri
from biopulse_core.webdataset import read_shard


class DatasetIntegrityError(RuntimeError):
    pass


@dataclass
class LoadedDataset:
    row: dict
    manifest: dict
    store: object

    @property
    def version(self) -> str:
        return self.row["version"]

    def samples(self, split: str) -> Iterator[tuple[str, bytes, dict]]:
        for sh in self.manifest["shards"]:
            if sh["split"] != split:
                continue
            data = self.store.get_bytes("gold-datasets", sh["key"])
            if hashlib.sha256(data).hexdigest() != sh["sha256"]:
                raise DatasetIntegrityError(f"shard hash mismatch: {sh['key']}")
            yield from read_shard(data)

    def golden(self, split: str = "test") -> list[dict]:
        """评估标签行：{item_id, ...label payload, ...切片字段}。"""
        rows = []
        for item_id, _, meta in self.samples(split):
            rows.append({"item_id": item_id, **meta.get("label", {}),
                         **{k: v for k, v in meta.items() if k not in ("label", "item_id")}})
        return rows


def open_dataset(catalog: DatasetCatalog, store, task_type: str, version: str) -> LoadedDataset:
    row = catalog.get(task_type, version)
    if row is None:
        raise KeyError(f"dataset {task_type}/{version} is not published")
    bucket, key = parse_uri(row["manifest_uri"])
    raw = store.get_bytes(bucket, key)
    if hashlib.sha256(raw).hexdigest() != row["manifest_sha256"]:
        raise DatasetIntegrityError("manifest hash does not match catalog (FR-DATA-14)")
    report = row.get("gate_report") or {}
    if not report.get("passed") or report.get("manifest_sha256") != row["manifest_sha256"]:
        raise DatasetIntegrityError("dataset gate report missing, failed or not bound to manifest")
    return LoadedDataset(row, yaml.safe_load(raw), store)

"""数据集目录（SPEC §7.2 / §7.5）：注册、查询、血缘。

- 数据集版本 = TaskSpec + 快照 + split_version + 过滤条件 + 代码/镜像，manifest 写在 `gold-datasets`；
- FR-DATA-11：model_version → dataset_version → 快照 → item_id → 来源文档；
- FR-DATA-12：dataset_version → 使用它的发布 / 训练。
"""

from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Iterable

from sqlalchemy import func, insert, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from .schema import datasets, items, releases, training_jobs


class DatasetExists(RuntimeError):
    pass


def dataset_id(task_type: str, version: str) -> str:
    return f"ds-{task_type}-{version}"


def _iso(row: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in row.items()}


class DatasetCatalog:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def register(self, *, task_type: str, task_spec: str, version: str, snapshot: int, split_version: str,
                 manifest_uri: str, manifest_sha256: str, stats: dict, gate_report: dict,
                 item_rows: Iterable[dict], batch: int = 2000) -> dict:
        """同一事务写 datasets + items。同版本同 manifest 幂等返回；不同 manifest 拒绝（版本不可变，FR-DATA-02）。"""
        did = dataset_id(task_type, version)
        existing = self.get(task_type, version)
        if existing:
            if existing["manifest_sha256"] != manifest_sha256:
                raise DatasetExists(f"{task_type}/{version} already published with a different manifest")
            return existing
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(datasets).values(
                    dataset_id=did, task_type=task_type, task_spec=task_spec, version=version,
                    iceberg_snapshot=snapshot, split_version=split_version, manifest_uri=manifest_uri,
                    manifest_sha256=manifest_sha256, stats_json=stats, gate_report=gate_report))
                buf: list[dict] = []
                for r in item_rows:
                    buf.append({**r, "dataset_id": did})
                    if len(buf) >= batch:
                        conn.execute(insert(items), buf)
                        buf = []
                if buf:
                    conn.execute(insert(items), buf)
        except IntegrityError as exc:   # 并发发布同一版本
            raise DatasetExists(f"{task_type}/{version} is being published concurrently") from exc
        return self.get(task_type, version)

    def get(self, task_type: str, version: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(datasets).where(datasets.c.task_type == task_type,
                                                      datasets.c.version == version)).mappings().first()
        return dict(row) if row else None

    def find(self, version: str) -> dict | None:
        """按版本名查找（版本名在 SPEC 中带任务前缀，如 ocsr-v1.3）。"""
        with self.engine.connect() as conn:
            row = conn.execute(select(datasets).where(datasets.c.version == version)
                               .order_by(datasets.c.created_at.desc())).mappings().first()
        return dict(row) if row else None

    def list(self, task_type: str | None = None, limit: int = 50) -> list[dict]:
        q = select(datasets).order_by(datasets.c.created_at.desc()).limit(limit)
        if task_type:
            q = q.where(datasets.c.task_type == task_type)
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(q).mappings()]

    def previous(self, task_type: str, before_version: str) -> dict | None:
        with self.engine.connect() as conn:
            # created_at only has second precision on some engines (SQLite), so add a
            # deterministic tie-breaker instead of relying on insertion order.
            row = conn.execute(select(datasets).where(datasets.c.task_type == task_type,
                                                      datasets.c.version != before_version)
                               .order_by(datasets.c.created_at.desc(), datasets.c.dataset_id.desc())
                               .limit(1)).mappings().first()
        return dict(row) if row else None

    def items(self, did: str, split: str | None = None, limit: int = 100, cursor: str | None = None) -> list[dict]:
        q = select(items).where(items.c.dataset_id == did).order_by(items.c.item_id).limit(limit)
        if split:
            q = q.where(items.c.split == split)
        if cursor:
            q = q.where(items.c.item_id > cursor)
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(q).mappings()]

    def counts(self, did: str) -> dict[str, int]:
        with self.engine.connect() as conn:
            return dict(conn.execute(select(items.c.split, func.count()).where(items.c.dataset_id == did)
                                     .group_by(items.c.split)).all())

    def lineage(self, version: str) -> dict:
        """FR-DATA-12：哪些训练 / 发布用了这个数据集版本。"""
        with self.engine.connect() as conn:
            rels = [_iso(dict(r)) for r in conn.execute(
                select(releases.c.release_id, releases.c.semantic_version, releases.c.state,
                       releases.c.training_run_id, releases.c.created_at)
                .where(releases.c.dataset_version == version)).mappings()]
            tjs = [_iso(dict(r)) for r in conn.execute(
                select(training_jobs.c.training_job_id, training_jobs.c.status, training_jobs.c.created_at)
                .where(training_jobs.c.dataset_version == version)).mappings()]
        return {"dataset_version": version, "releases": rels, "training_jobs": tjs}


def item_set_sha256(item_ids: Iterable[str]) -> str:
    h = hashlib.sha256()
    for i in sorted(item_ids):
        h.update(i.encode())
        h.update(b"\n")
    return h.hexdigest()

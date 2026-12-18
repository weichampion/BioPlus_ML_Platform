"""代码运行用的数据集（C-39）：API 和 Airflow 共用的存储约定与状态变更。

流程：页面分片上传原始文件到对象存储 uploads/run-datasets/<id>/raw/<路径>.partNNNNNN
（或指定 17 号机上的目录、HuggingFace 数据集）
→ ocsr-api 触发 Airflow `prepare_run_dataset`（dag_run_id = <id>）
→ plan：校验分片齐全，生成预签名下载地址
→ 17 号机上的处理 Pod（biopulse_pipelines.run_dataset）写出 /data/datasets/<id>/ 和 manifest
→ register：读 manifest，状态改为 ready，删掉原始分片。
"""

from __future__ import annotations

import json
import re

from sqlalchemy import select, update

from .db import utcnow
from .schema import run_datasets

BUCKET = "uploads"
PART_BYTES = 32 * 2**20                    # 页面每片 32 MB（nginx 单请求上限 210 MB）
URL_TTL = 7 * 24 * 3600                    # 预签名地址最长 7 天，大数据集下载也来得及
PART = re.compile(r"^(?P<path>.+)\.part(?P<n>\d{6})$")
ACTIVE = ("uploading", "processing", "deleting")


def raw_prefix(did: str) -> str:
    return f"run-datasets/{did}/raw/"


def part_key(did: str, path: str, n: int) -> str:
    return f"{raw_prefix(did)}{path}.part{n:06d}"


def manifest_key(did: str) -> str:
    return f"run-datasets/{did}/manifest.json"


def uploaded_parts(store, did: str) -> dict[str, list[int]]:
    """已经传上来的分片：{路径: [序号…]}"""
    out: dict[str, list[int]] = {}
    pre = raw_prefix(did)
    for k in store.list_prefix(BUCKET, pre):
        if m := PART.match(k[len(pre):]):
            out.setdefault(m["path"], []).append(int(m["n"]))
    return {p: sorted(v) for p, v in out.items()}


def _row(conn, did: str) -> dict:
    r = conn.execute(select(run_datasets).where(run_datasets.c.dataset_id == did)).mappings().first()
    if r is None:
        raise LookupError(f"dataset {did} not found")
    return dict(r)


def plan(db, store, did: str) -> dict:
    """Airflow 第一步：确认原始文件齐全，返回处理 Pod 的配置（RD_CONF）"""
    with db.begin() as conn:
        row = _row(conn, did)
        if row["deleted_at"] is not None:
            raise RuntimeError("数据集已删除")
        conn.execute(update(run_datasets).where(run_datasets.c.dataset_id == did).values(
            status="processing", started_at=utcnow(), reason=None))
    conf: dict = {"dataset_id": did, "options": row["options"] or {}}
    if row["source"] == "hf":                  # 处理 Pod 自己从 HuggingFace（镜像）下载
        o = row["options"] or {}
        conf["hf"] = {"repo": row["source_path"], "revision": o.get("revision") or "main",
                      "include": o.get("include") or []}
    elif row["source"] == "server":
        conf["source_path"] = row["source_path"]
    else:
        have = uploaded_parts(store, did)
        files = []
        for f in row["files"]:
            want = list(range(1, f["parts"] + 1))
            if have.get(f["path"]) != want:
                missing = sorted(set(want) - set(have.get(f["path"], [])))
                raise RuntimeError(f"{f['path']} 缺少分片 {missing[:10]}")
            files.append({"path": f["path"], "size": f["size"],
                          "urls": [store.presign_get(BUCKET, part_key(did, f["path"], n), expires=URL_TTL)
                                   for n in want]})
        conf["files"] = files
    conf["manifest_put"] = store.presign_put(BUCKET, manifest_key(did), expires=URL_TTL,
                                             content_type="application/json")["url"]
    return conf


def register(db, store, did: str) -> dict:
    """Airflow 最后一步：读处理结果，数据集可用；原始分片不再需要"""
    manifest = json.loads(store.get_bytes(BUCKET, manifest_key(did)))
    with db.begin() as conn:
        conn.execute(update(run_datasets).where(run_datasets.c.dataset_id == did).values(
            status="ready", reason=None, stats=manifest["stats"], finished_at=utcnow(),
            manifest={k: manifest.get(k) for k in ("layout", "files", "files_total", "samples", "seconds")}))
    store.delete_prefix(BUCKET, raw_prefix(did))
    return {"dataset_id": did, "rows_out": manifest["stats"]["rows_out"]}


def fail(db, did: str, reason: str) -> bool:
    with db.begin() as conn:
        n = conn.execute(update(run_datasets).where(
            run_datasets.c.dataset_id == did, run_datasets.c.status == "processing").values(
            status="failed", reason=reason[:2000], finished_at=utcnow())).rowcount
    return n == 1

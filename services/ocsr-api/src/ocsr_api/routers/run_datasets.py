"""代码运行用的数据集（SPEC §17.7 C-39）。

大数据集不走代码包：页面分片上传原始文件（或指定 17 号机 /data/models 下已有的目录、HuggingFace 数据集），
由 Airflow `prepare_run_dataset` 在 17 号机上下载、解压、清洗、去重、切分，写到 /data/datasets/<id>/；
提交运行时选一个数据集版本，只读挂载到 /data/datasets/<名称>，代码从环境变量 DATASET_DIR 读取。
API 只发起和查询，不在请求里等处理（SPEC §2.1）。
"""

from __future__ import annotations

import contextlib
import logging
import math
import re
import secrets
import urllib.parse

from biopulse_core import run_datasets as RD
from biopulse_core.audit import write_audit
from biopulse_core.db import utcnow
from biopulse_core.errors import ApiError
from biopulse_core.schema import code_runs, run_datasets
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, insert, select, update

from ..airflow import AirflowError
from ..auth import Principal, require
from ..deps import get_state, principal
from ..state import AppState

router = APIRouter(tags=["run-datasets"])
log = logging.getLogger("ocsr-api")
USERS = ("ml-engineer", "admin")
DAG, DELETE_DAG = "prepare_run_dataset", "delete_run_dataset"
NAME = r"^[A-Za-z0-9][\w.-]{0,59}$"                     # 也是挂载目录名 /data/datasets/<name>
MAX_FILES, MAX_TOTAL = 1000, 2 * 2**40
RUN_ACTIVE = ("queued", "running")
HF_REPO = r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*"
HF_URL = re.compile(rf"^https?://[^/]+/datasets/({HF_REPO})(?:/(?:tree|blob|resolve)/([^/?#]+)(?:/([^?#]*))?)?/?(?:[?#].*)?$")


class FileSpec(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    size: int = Field(gt=0, le=MAX_TOTAL)


class Options(BaseModel):
    dedupe: bool = True
    val_ratio: float = Field(default=0.0, ge=0, le=0.5, description="切出验证集的比例；0 = 不切分")
    to_jsonl: bool = Field(default=False, description="parquet 转成 jsonl（再清洗、去重、切分）")
    revision: str | None = Field(default=None, pattern=r"^[\w.\-/]{1,100}$", description="hf：分支 / 标签 / 提交")
    include: list[str] = Field(default_factory=list, max_length=50,
                               description="hf：只下载这些目录 / 文件 / 通配符（如 data/train-*.parquet）")


class DatasetBody(BaseModel):
    name: str = Field(pattern=NAME, description="同名再建一次就是新版本")
    description: str | None = Field(default=None, max_length=500)
    source: str = Field(default="upload", pattern="^(upload|server|hf)$")
    source_path: str | None = Field(default=None, max_length=500,
                                    description="server：17 号机 /data/models 下的相对路径；"
                                                "hf：组织/名称 或 数据集网址")
    files: list[FileSpec] = Field(default_factory=list, max_length=MAX_FILES, description="upload：要上传的文件")
    options: Options = Field(default_factory=Options)


def _rel(path: str) -> str:
    p = path.replace("\\", "/").strip("/")
    parts = p.split("/")
    if not p or any(x in ("", ".", "..") for x in parts) or re.search(r"[\x00-\x1f]", p):
        raise ApiError("validation_failed", f"invalid path {path!r}", details={"reason": f"文件路径不合法：{path}"})
    return p


def parse_hf(src: str, options: Options) -> str:
    """组织/名称，或 https://huggingface.co/datasets/组织/名称[/tree/分支[/子目录]]（镜像网址也行）"""
    s = src.strip()
    if m := HF_URL.match(s):
        if m[2] and not options.revision:
            options.revision = urllib.parse.unquote(m[2])
        if m[3] and m[3].strip("/") and not options.include:
            options.include = [urllib.parse.unquote(m[3].strip("/"))]
        return m[1]
    if re.fullmatch(HF_REPO, s):
        return s
    why = ("这是模型的网址，要填数据集（网址里有 /datasets/）" if s.startswith("http") and "/datasets/" not in s
           else "填 组织/名称（如 stanfordnlp/imdb）或数据集网址")
    raise ApiError("validation_failed", "invalid huggingface dataset", details={"reason": why})


def _parts(size: int) -> int:
    return max(1, math.ceil(size / RD.PART_BYTES))


def _row(st: AppState, did: str) -> dict:
    with st.engine.connect() as conn:
        r = conn.execute(select(run_datasets).where(run_datasets.c.dataset_id == did,
                                                    run_datasets.c.deleted_at.is_(None))).mappings().first()
    if r is None:
        raise ApiError("not_found", "dataset not found")
    return dict(r)


def _airflow(st: AppState):
    if st.airflow is None:
        raise ApiError("dependency_unavailable", "airflow is not configured",
                       details={"reason": "平台没有配置 Airflow，数据集无法处理"})
    return st.airflow


def _sync(st: AppState, row: dict) -> dict:
    """处理中：以 Airflow 为准补上状态（失败回调没写上的、Airflow 里被手动标记的）"""
    if row["status"] != "processing" or not row["dag_run_id"] or st.airflow is None:
        return row
    try:
        run = st.airflow.get_run(DAG, row["dag_run_id"])
    except AirflowError:
        return row
    if run and run.get("state") == "failed":
        RD.fail(st.engine, row["dataset_id"], "Airflow 处理失败，详情见 Airflow 日志")
        return _row(st, row["dataset_id"])
    return row


def _out(row: dict, st: AppState | None = None, *, detail: bool = False) -> dict:
    out = {k: row[k] for k in ("dataset_id", "name", "version", "description", "source", "source_path", "options",
                               "status", "reason", "stats", "created_by", "created_at", "started_at", "finished_at")}
    out["files"] = [{"path": f["path"], "size": f["size"]} for f in row["files"]]
    out["bytes"] = sum(f["size"] for f in row["files"])
    out["mount"] = f"/data/datasets/{row['name']}"
    if detail:
        out["manifest"] = row["manifest"]
        out["dag_run_id"] = row["dag_run_id"]
        if row["status"] == "uploading" and st is not None:
            out["uploaded"] = RD.uploaded_parts(st.store, row["dataset_id"])
        out["part_bytes"] = RD.PART_BYTES
    return out


@router.get("/v1/run-datasets")
def list_datasets(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """同一租户的人都能看到和使用；按名称、版本从新到旧。"""
    require(p, *USERS)
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(select(run_datasets).where(
            run_datasets.c.tenant == p.tenant, run_datasets.c.deleted_at.is_(None)).order_by(
            run_datasets.c.created_at.desc()).limit(500)).mappings()]
    return {"items": [_out(_sync(st, r)) for r in rows], "part_bytes": RD.PART_BYTES}


@router.post("/v1/run-datasets", status_code=201)
def create_dataset(body: DatasetBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS)
    for pat in body.options.include:
        if not pat.strip() or len(pat) > 300 or ".." in pat.split("/"):
            raise ApiError("validation_failed", "invalid include", details={"reason": f"筛选条件不合法：{pat}"})
    if body.source == "hf":
        if not body.source_path:
            raise ApiError("validation_failed", "source_path is required",
                           details={"reason": "请填写 HuggingFace 数据集名称或网址"})
        source_path, files = parse_hf(body.source_path, body.options), []
        _airflow(st)
    elif body.source == "server":
        if not body.source_path:
            raise ApiError("validation_failed", "source_path is required", details={"reason": "请填写服务器上的路径"})
        source_path, files = _rel(body.source_path.removeprefix("/data/models/")), []
        _airflow(st)
    else:
        if not body.files:
            raise ApiError("validation_failed", "files is required", details={"reason": "请选择要上传的文件"})
        paths = [_rel(f.path) for f in body.files]
        if len(set(paths)) != len(paths):
            raise ApiError("validation_failed", "duplicate paths", details={"reason": "有重名的文件"})
        if sum(f.size for f in body.files) > MAX_TOTAL:
            raise ApiError("validation_failed", "too large", details={"reason": "一次最多 2 TB"})
        source_path = None
        files = [{"path": pth, "size": f.size, "parts": _parts(f.size)}
                 for pth, f in zip(paths, body.files, strict=True)]
    did = f"rds-{secrets.token_hex(6)}"
    for _ in range(3):                                   # 同名同时创建：版本号撞了就再取一次
        with st.engine.begin() as conn:
            ver = (conn.execute(select(func.max(run_datasets.c.version)).where(
                run_datasets.c.tenant == p.tenant, run_datasets.c.name == body.name)).scalar() or 0) + 1
            try:
                with conn.begin_nested():
                    conn.execute(insert(run_datasets).values(
                        dataset_id=did, name=body.name, version=ver, tenant=p.tenant, description=body.description,
                        source=body.source, source_path=source_path, files=files,
                        options=body.options.model_dump(exclude_none=True), status="uploading", created_by=p.sub))
            except Exception as exc:                     # noqa: BLE001 - 唯一约束冲突
                log.info("dataset version clash %s v%s: %s", body.name, ver, exc.__class__.__name__)
                continue
            write_audit(conn, actor=p.sub, tenant=p.tenant, action="run_dataset.create", resource=did,
                        detail={"name": body.name, "version": ver, "source": body.source})
            break
    else:
        raise ApiError("conflict", "version clash, retry")
    if body.source != "upload":
        _trigger(st, _row(st, did))
    return _out(_row(st, did), st, detail=True)


@router.put("/v1/run-datasets/{dataset_id}/parts/{n}", openapi_extra={"requestBody": {"required": True, "content": {
    "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}})
async def upload_part(dataset_id: str, n: int, path: str, request: Request, p: Principal = Depends(principal),
                      st: AppState = Depends(get_state)):
    """分片上传：每片 part_bytes（最后一片是余数），可以重传、可以断点续传。"""
    require(p, *USERS)
    row = _row(st, dataset_id)
    if row["created_by"] != p.sub:
        raise ApiError("forbidden", "only the creator can upload")
    if row["status"] not in ("uploading", "failed") or row["source"] != "upload":
        raise ApiError("conflict", "not accepting uploads", details={"reason": "这个数据集已经提交处理"})
    f = next((x for x in row["files"] if x["path"] == path), None)
    if f is None or not 1 <= n <= f["parts"]:
        raise ApiError("validation_failed", "unknown file or part")
    want = RD.PART_BYTES if n < f["parts"] else f["size"] - RD.PART_BYTES * (f["parts"] - 1)
    data = await request.body()
    if len(data) != want:
        raise ApiError("validation_failed", f"part {n} should be {want} bytes, got {len(data)}")
    st.store.put_bytes(RD.BUCKET, RD.part_key(dataset_id, path, n), data, overwrite=True)
    return {"path": path, "part": n, "bytes": len(data)}


def _trigger(st: AppState, row: dict) -> None:
    af = _airflow(st)
    run_id, prev = row["dataset_id"], row["dag_run_id"]
    if prev:                                             # 再处理一次：DAG run ID 不能重复
        m = re.search(r"-r(\d+)$", prev)
        run_id = f"{run_id}-r{int(m[1]) + 1 if m else 2}"
    with st.engine.begin() as conn:
        conn.execute(update(run_datasets).where(run_datasets.c.dataset_id == row["dataset_id"]).values(
            status="processing", dag_run_id=run_id, reason=None, started_at=utcnow(), finished_at=None))
    try:
        af.trigger(DAG, run_id, {"dataset_id": row["dataset_id"]})
    except AirflowError as exc:
        RD.fail(st.engine, row["dataset_id"], f"提交到 Airflow 失败：{exc}")
        raise ApiError("dependency_unavailable", str(exc), details={"reason": f"提交到 Airflow 失败：{exc}"}) from exc


@router.post("/v1/run-datasets/{dataset_id}/process", status_code=202)
def process(dataset_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """文件传完后提交给 Airflow 处理；处理失败可以再提交一次（上传的原始文件还在）。"""
    require(p, *USERS)
    row = _row(st, dataset_id)
    if row["created_by"] != p.sub and "admin" not in p.roles:
        raise ApiError("forbidden", "only the creator or an admin can process")
    if row["status"] not in ("uploading", "failed"):
        raise ApiError("conflict", "already processing or done", details={"reason": "已经在处理或处理完了"})
    if row["source"] == "upload":
        have = RD.uploaded_parts(st.store, dataset_id)
        missing = [f["path"] for f in row["files"] if have.get(f["path"]) != list(range(1, f["parts"] + 1))]
        if missing:
            raise ApiError("validation_failed", "upload incomplete",
                           details={"reason": f"还有 {len(missing)} 个文件没传完：{', '.join(missing[:3])}"})
    _trigger(st, row)
    with st.engine.begin() as conn:
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="run_dataset.process", resource=dataset_id)
    return _out(_row(st, dataset_id), st, detail=True)


@router.get("/v1/run-datasets/{dataset_id}")
def get_dataset(dataset_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *USERS)
    row = _sync(st, _row(st, dataset_id))
    if row["tenant"] != p.tenant:
        raise ApiError("not_found", "dataset not found")
    return _out(row, st, detail=True)


@router.delete("/v1/run-datasets/{dataset_id}")
def delete_dataset(dataset_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """只有创建的人和管理员可以；正在被运行使用时不能删。17 号机上的文件由 Airflow 删除。"""
    require(p, *USERS)
    row = _row(st, dataset_id)
    if row["created_by"] != p.sub and "admin" not in p.roles:
        raise ApiError("forbidden", "only the creator or an admin can delete a dataset")
    if row["status"] == "processing":
        raise ApiError("conflict", "processing", details={"reason": "正在处理，等处理结束再删除"})
    with st.engine.connect() as conn:
        if conn.execute(select(func.count()).where(code_runs.c.dataset_id == dataset_id,
                                                   code_runs.c.deleted_at.is_(None),
                                                   code_runs.c.status.in_(RUN_ACTIVE))).scalar():
            raise ApiError("conflict", "in use", details={"reason": "有运行正在使用这个数据集"})
    with st.engine.begin() as conn:
        conn.execute(update(run_datasets).where(run_datasets.c.dataset_id == dataset_id).values(
            deleted_at=utcnow(), status="deleted"))
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="run_dataset.delete", resource=dataset_id)
    with contextlib.suppress(Exception):                 # 原始分片：没处理完的才有
        st.store.delete_prefix(RD.BUCKET, f"run-datasets/{dataset_id}/")
    if row["dag_run_id"] and st.airflow is not None:     # 处理过才可能在 17 号机上留下文件
        try:
            st.airflow.trigger(DELETE_DAG, f"del-{dataset_id}", {"dataset_id": dataset_id})
        except AirflowError as exc:
            log.warning("delete dataset %s files: %s", dataset_id, exc)
    return {"dataset_id": dataset_id}


def resolve(st: AppState, p: Principal, dataset_id: str | None, ref: str | None = None) -> dict | None:
    """提交运行时用：按 ID，或按 "名称" / "名称:v3"（biopulse.yaml 的 dataset）找到可用的版本"""
    if not dataset_id and not ref:
        return None
    q = select(run_datasets).where(run_datasets.c.tenant == p.tenant, run_datasets.c.deleted_at.is_(None))
    if dataset_id:
        q = q.where(run_datasets.c.dataset_id == dataset_id)
        label = dataset_id
    else:
        name, _, ver = ref.partition(":")
        q = q.where(run_datasets.c.name == name.strip(), run_datasets.c.status == "ready")
        if ver:
            q = q.where(run_datasets.c.version == int(ver.strip().lstrip("v") or 0))
        label = ref
    with st.engine.connect() as conn:
        row = conn.execute(q.order_by(run_datasets.c.version.desc())).mappings().first()
    if row is None or row["status"] != "ready":
        why = (f"数据集 {label} 不存在或还没处理完" if row is None
               else f"数据集 {row['name']} v{row['version']} 还没处理完")
        raise ApiError("validation_failed", "dataset not ready", details={"reason": why})
    return {"id": row["dataset_id"], "name": row["name"], "version": row["version"],
            "dir": f"/data/datasets/{row['name']}"}

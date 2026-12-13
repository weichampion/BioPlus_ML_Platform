"""ML/SRE/管理员端点（SPEC §5.2）：模型、TaskSpec、训练任务、发布（代理 release-controller）、用量。

FR-ARCH-01：发布动作只由 release-controller 执行；这里只做鉴权、审计并转发。
"""

from __future__ import annotations

import datetime as dt
import secrets

import httpx
from biopulse_core.audit import write_audit
from biopulse_core.db import utcnow
from biopulse_core.errors import ApiError
from biopulse_core.events import TOPIC_TRAINING
from biopulse_core.ids import new_id
from biopulse_core.schema import api_keys, jobs, quotas, releases, tenants, training_jobs, training_runs
from biopulse_tasks import get_plugin
from fastapi import APIRouter, Depends, Header, Query
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import func, insert, select, update
from sqlalchemy.exc import IntegrityError

from ..airflow import STATE_MAP, AirflowError
from ..auth import ROLES, Principal, hash_api_secret, issue_dev_token, require
from ..deps import get_state, principal
from ..state import AppState

router = APIRouter(tags=["platform"])
ML = ("ml-engineer", "admin")


def _ref_view(ref) -> dict | None:
    if ref is None:
        return None
    return {"release_id": ref.release_id, "semantic_version": ref.semantic_version, "runtime": ref.runtime,
            "models": [{"stage": m.stage, "name": m.name, "version": m.version} for m in ref.models]}


@router.get("/v1/models")
def models(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """当前模型与灰度权重（业务用户也可读：结果页显示模型版本）。"""
    out = []
    for spec, version in st.specs.list():
        cfg = st.routes.refresh(spec.model_key)        # 运维视图：直接读 Redis，不用请求路径的缓存
        out.append({"task": spec.name, "task_type": spec.task_type.value, "model": spec.model_key,
                    "task_spec_version": version, "runtime": spec.runtime.runtime_kind(),
                    "stable": _ref_view(cfg.stable) if cfg else None, "canary": _ref_view(cfg.canary) if cfg else None,
                    "external": st.orchestrator.external_engine(spec, cfg),
                    "canary_weight": cfg.canary_weight if cfg else 0, "generation": cfg.generation if cfg else None})
    return {"models": out}


# ----------------------------------------------------------------------------- TaskSpec
@router.get("/v1/tasks")
def list_tasks(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    items = []
    for spec, version in st.specs.list():
        plugin = get_plugin(spec.task_type)
        items.append({"name": spec.name, "version": version, "task_type": spec.task_type.value,
                      "spec": spec.to_spec_dict(), "ui": plugin.ui_renderer(spec).schema(),
                      "label_schema": plugin.label_schema(spec), "export_formats": plugin.export_formats()})
    return {"items": items}


@router.get("/v1/tasks/{name}")
def get_task(name: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    try:
        spec, version = st.specs.get_versioned(name)
    except KeyError as exc:
        raise ApiError("not_found", "task not found") from exc
    plugin = get_plugin(spec.task_type)
    return {"name": spec.name, "version": version, "task_type": spec.task_type.value, "spec": spec.to_spec_dict(),
            "ui": plugin.ui_renderer(spec).schema(), "label_schema": plugin.label_schema(spec),
            "export_formats": plugin.export_formats()}


@router.post("/v1/tasks", status_code=201)
def create_task(doc: dict, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ML)
    try:
        spec, version = st.specs.create(doc, actor=p.sub)
    except ValidationError as exc:
        raise ApiError("validation_failed", "invalid TaskSpec",
                       details={"errors": exc.errors(include_url=False, include_input=False)[:20]}) from exc
    except (KeyError, ValueError) as exc:
        raise ApiError("validation_failed", str(exc)) from exc
    with st.engine.begin() as conn:
        write_audit(conn, actor=p.sub, tenant=p.tenant, action="taskspec.create", resource=f"{spec.name}@{version}")
    return {"name": spec.name, "version": version, "sha256": spec.sha256()}


# ----------------------------------------------------------------------------- 训练任务（SPEC §8.1）
class TrainingJobBody(BaseModel):
    task: str
    dataset_version: str
    config_uri: str | None = Field(default=None, min_length=1,
                                   description="训练配置；与 template 二选一（C-23）")
    template: str | None = Field(default=None, description="TaskSpec.training.templates[].id")
    base_model: str | None = None
    priority: str = Field("training-full", pattern="^(training-full|training-hpo|batch)$")
    auto_release: bool = True
    semantic_version: str | None = Field(default=None, pattern=r"^\d+\.\d+\.\d+$",
                                         description="缺省：当前 stable 的 patch + 1")
    git_sha: str = "HEAD"


TRAIN_DAG = "train_to_serve"
TERMINAL_TJ = {"succeeded", "failed", "canceled"}


def _next_version(st: AppState, model: str) -> str:
    cfg = st.routes.refresh(model)
    if cfg is None or not cfg.stable.semantic_version[:1].isdigit():
        return "0.1.0"
    major, minor, patch = (int(x) for x in cfg.stable.semantic_version.split("-")[0].split(".")[:3])
    return f"{major}.{minor}.{patch + 1}"


def _tj_view(r: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in r.items()}


def _resolve_config(spec, body: TrainingJobBody) -> str:
    """模板 → 配置路径（C-23）。显式 config_uri 优先（高级模式）。"""
    if body.config_uri:
        return body.config_uri
    templates = spec.training.templates if spec.training else []
    if body.template:
        t = spec.training.template(body.template) if spec.training else None
        if t is None:
            raise ApiError("validation_failed", f"unknown training template {body.template}",
                           details={"templates": [x.id for x in templates]})
        return t.config_uri
    default = next((t for t in templates if t.default), None)
    if default is None:
        raise ApiError("validation_failed", "config_uri or template is required",
                       details={"templates": [x.id for x in templates]})
    return default.config_uri


@router.post("/v1/training-jobs", status_code=202)
def submit_training(body: TrainingJobBody, idempotency_key: str | None = Header(default=None),
                    p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ML)
    try:
        spec, version = st.specs.get_versioned(body.task)
    except KeyError as exc:
        raise ApiError("not_found", f"unknown task {body.task}") from exc
    config_uri = _resolve_config(spec, body)
    tj_id = new_id("tj")
    row = dict(training_job_id=tj_id, tenant=p.tenant, task_type=spec.task_type.value, task_name=spec.name,
               task_spec_version=version, dataset_version=body.dataset_version, config_uri=config_uri,
               base_model=body.base_model, priority=body.priority, auto_release=body.auto_release, status="queued",
               requested_by=p.sub, idempotency_key=idempotency_key)
    try:
        with st.engine.begin() as conn:
            conn.execute(insert(training_jobs).values(**row))
            write_audit(conn, actor=p.sub, tenant=p.tenant, action="training.submit", resource=tj_id)
    except IntegrityError:
        with st.engine.connect() as conn:
            existing = conn.execute(select(training_jobs).where(
                training_jobs.c.tenant == p.tenant, training_jobs.c.idempotency_key == idempotency_key)
            ).mappings().first()
        return _tj_view(dict(existing))
    st.publisher.publish_nowait(TOPIC_TRAINING, tj_id, {**row, "event": "submitted"})
    # 触发 Airflow `train_to_serve`（dag_run_id = training_job_id → 重复触发幂等）；
    # 训练容器内获取 GPU Lease（FR-TEN-09）
    conf = {"training_job_id": tj_id, "task": spec.name, "tenant": p.tenant,
            "namespace": spec.namespace or "bp-training-ocsr", "dataset_version": body.dataset_version,
            "config_uri": config_uri, "template": body.template,
            "semantic_version": body.semantic_version or _next_version(st, spec.model_key),
            "priority": body.priority, "auto_release": body.auto_release, "git_sha": body.git_sha}
    orchestrator = {"triggered": False}
    if st.airflow is not None:
        try:
            run = st.airflow.trigger(TRAIN_DAG, tj_id, conf)
            ref = f"airflow:{TRAIN_DAG}/{run.get('dag_run_id', tj_id)}"
            with st.engine.begin() as conn:
                conn.execute(update(training_jobs).where(training_jobs.c.training_job_id == tj_id)
                             .values(orchestrator_ref=ref))
            orchestrator = {"triggered": True, "ref": ref, "state": run.get("state")}
        except AirflowError as exc:      # 编排不可用：任务保持 queued，可稍后重试触发
            orchestrator = {"triggered": False, "error": str(exc)[:200]}
    return {"training_job_id": tj_id, "status": "queued", "task_spec_version": version, "conf": conf,
            "orchestrator": orchestrator}


@router.get("/v1/training-jobs")
def list_training(limit: int = Query(20, ge=1, le=100), p: Principal = Depends(principal),
                  st: AppState = Depends(get_state)):
    require(p, *ML, "sre")
    with st.engine.connect() as conn:
        rows = conn.execute(select(training_jobs).where(training_jobs.c.tenant == p.tenant)
                            .order_by(training_jobs.c.training_job_id.desc()).limit(limit)).mappings()
        return {"items": [_tj_view(dict(r)) for r in rows]}


@router.get("/v1/training-jobs/{tj_id}")
def get_training(tj_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ML, "sre")
    with st.engine.connect() as conn:
        row = conn.execute(select(training_jobs).where(training_jobs.c.training_job_id == tj_id,
                                                       training_jobs.c.tenant == p.tenant)).mappings().first()
    if row is None:
        raise ApiError("not_found", "training job not found")
    row = dict(row)
    # 状态同步：以 Airflow DAG run 为准（DAG 回调也会写库，这里是读时兜底）
    ref = row.get("orchestrator_ref") or ""
    if st.airflow is not None and ref.startswith("airflow:") and row["status"] not in TERMINAL_TJ:
        dag_id, _, run_id = ref[len("airflow:"):].partition("/")
        try:
            run = st.airflow.get_run(dag_id, run_id)
        except AirflowError:
            run = None
        state = STATE_MAP.get((run or {}).get("state", ""))
        if state and state != row["status"]:
            with st.engine.begin() as conn:
                conn.execute(update(training_jobs).where(training_jobs.c.training_job_id == tj_id).values(
                    status=state, **({"finished_at": utcnow()} if state in TERMINAL_TJ else {})))
            row["status"] = state
    out = _tj_view(row)
    out.update(_training_outputs(st, tj_id))
    out["template"] = _template_of(st, row)
    return out


def _template_of(st: AppState, row: dict) -> str | None:
    try:
        spec, _ = st.specs.get_versioned(row["task_name"])
    except KeyError:
        return None
    for t in (spec.training.templates if spec.training else []):
        if t.config_uri == row["config_uri"]:
            return t.id
    return None


def _training_outputs(st: AppState, tj_id: str) -> dict:
    """训练详情（C-23）：训练运行（指标 / 复现 manifest / MLflow）与由它产生的发布。"""
    with st.engine.connect() as conn:
        runs = [_tj_view(dict(r)) for r in conn.execute(
            select(training_runs).where(training_runs.c.training_job_id == tj_id)
            .order_by(training_runs.c.created_at)).mappings()]
        rel = []
        if runs:
            rel = [_tj_view(dict(r)) for r in conn.execute(
                select(releases.c.release_id, releases.c.semantic_version, releases.c.state,
                       releases.c.canary_weight, releases.c.created_at, releases.c.training_run_id)
                .where(releases.c.training_run_id.in_([r["training_run_id"] for r in runs]))).mappings()]
    return {"runs": runs, "releases": rel}


@router.get("/v1/models/{task}/versions")
def model_versions(task: str, limit: int = Query(30, ge=1, le=100), p: Principal = Depends(principal),
                   st: AppState = Depends(get_state)):
    """模型库（C-23）：某能力的全部版本 + 训练指标 + 当前路由（稳定 / 灰度）。"""
    try:
        spec, _ = st.specs.get_versioned(task)
    except KeyError as exc:
        raise ApiError("not_found", "task not found") from exc
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(
            select(releases.c.release_id, releases.c.semantic_version, releases.c.state, releases.c.canary_weight,
                   releases.c.dataset_version, releases.c.runtime, releases.c.created_at, releases.c.requested_by,
                   releases.c.training_run_id, training_runs.c.metrics, training_runs.c.training_job_id)
            .select_from(releases.outerjoin(training_runs,
                                            training_runs.c.training_run_id == releases.c.training_run_id))
            .where(releases.c.model == spec.model_key)
            .order_by(releases.c.created_at.desc()).limit(limit)).mappings()]
    cfg = st.routes.refresh(spec.model_key)
    stable = cfg.stable.release_id if cfg and cfg.stable else None
    canary = cfg.canary.release_id if cfg and cfg.canary else None
    for r in rows:
        r["route"] = "stable" if r["release_id"] == stable else "canary" if r["release_id"] == canary else None
    return {"task": spec.name, "task_type": spec.task_type.value, "primary_metric": spec.metrics.primary,
            "gates": spec.metrics.gates, "slo": spec.slo.model_dump(by_alias=True),
            "canary_weight": cfg.canary_weight if cfg else 0, "versions": [_tj_view(r) for r in rows]}


# ----------------------------------------------------------------------------- 发布（代理）
def _controller(st: AppState, method: str, path: str, p: Principal, json: dict | None = None,
                params: dict | None = None) -> dict:
    client = st.controller_client or httpx.Client(base_url=st.settings.release_controller_url, timeout=15)
    try:
        r = client.request(method, path, json=json, params=params,
                           headers={"X-Internal-Token": st.settings.internal_token, "X-Actor": p.sub})
    except httpx.HTTPError as exc:
        raise ApiError("dependency_unavailable", "release controller unreachable", retry_after=5) from exc
    if r.status_code == 404:
        raise ApiError("not_found", "release not found")
    if r.status_code == 409:
        raise ApiError("conflict", r.json().get("detail", "conflict"))
    if r.status_code in (400, 422):
        raise ApiError("validation_failed", "invalid release request", details={"upstream": r.json()})
    if r.status_code >= 400:
        raise ApiError("dependency_unavailable", f"release controller error {r.status_code}", retry_after=5)
    return r.json()


def _audit(st: AppState, p: Principal, action: str, resource: str, detail: dict | None = None) -> None:
    with st.engine.begin() as conn:
        write_audit(conn, actor=p.sub, tenant=p.tenant, action=action, resource=resource, detail=detail)


@router.post("/v1/releases", status_code=201)
def create_release(body: dict, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ML)
    out = _controller(st, "POST", "/v1/releases", p, json=body)
    _audit(st, p, "release.create", out.get("release_id", "?"), {"training_run_id": body.get("training_run_id")})
    return out


@router.get("/v1/releases")
def list_releases(model: str | None = None, state: str | None = None, limit: int = Query(20, ge=1, le=100),
                  cursor: str | None = None, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ML, "sre")
    params = {k: v for k, v in dict(model=model, state=state, limit=limit, cursor=cursor).items() if v is not None}
    return _controller(st, "GET", "/v1/releases", p, params=params)


@router.get("/v1/releases/{release_id}")
def get_release(release_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ML, "sre")
    return _controller(st, "GET", f"/v1/releases/{release_id}", p)


class WeightBody(BaseModel):
    weight: int = Field(ge=0, le=100)


@router.post("/v1/releases/{release_id}/weight")
def set_weight(release_id: str, body: WeightBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ML, "sre")
    out = _controller(st, "POST", f"/v1/releases/{release_id}/weight", p, json=body.model_dump())
    _audit(st, p, "release.weight", release_id, {"weight": body.weight})
    return out


@router.post("/v1/releases/{release_id}/promote")
def promote(release_id: str, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, *ML)
    out = _controller(st, "POST", f"/v1/releases/{release_id}/promote", p)
    _audit(st, p, "release.promote", release_id)
    return out


class RollbackBody(BaseModel):
    reason: str = Field("", max_length=500)


@router.post("/v1/releases/{release_id}/rollback")
def rollback(release_id: str, body: RollbackBody | None = None, p: Principal = Depends(principal),
             st: AppState = Depends(get_state)):
    require(p, *ML, "sre")
    reason = body.reason if body else ""
    out = _controller(st, "POST", f"/v1/releases/{release_id}/rollback", p, json={"reason": reason})
    _audit(st, p, "release.rollback", release_id, {"reason": reason})     # FR-WEB-06
    return out


# ----------------------------------------------------------------------------- 用量 / 配额（SPEC §11.5 / FR-PROD-07）
@router.get("/v1/usage")
def usage(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, "admin", "sre")
    now = utcnow()
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    gpu_hours = st.leases.gpu_hours(month_start, now)
    with st.engine.connect() as conn:
        tenant_ids = {r[0] for r in conn.execute(select(tenants.c.tenant_id))} | {p.tenant} | set(gpu_hours)
        job_stats = {(r[0], r[1]): r[2] for r in conn.execute(
            select(jobs.c.tenant, jobs.c.status, func.count()).group_by(jobs.c.tenant, jobs.c.status))}
    rate = float(st.settings.extra.get("gpu_hour_cny", 0.96))     # SPEC §15.2：GPU-H ≈ ¥0.96
    items = []
    for t in sorted(tenant_ids | {k[0] for k in job_stats}):
        q = st.quota.quota(t)
        used = st.quota.pages_used(t)
        gh = gpu_hours.get(t, 0.0)
        items.append({
            "tenant": t, "pages_today": used, "daily_pages": q.daily_pages,
            "quota_used_ratio": round(used / q.daily_pages, 4) if q.daily_pages else None,
            "interactive_rps": q.interactive_rps, "batch_rps": q.batch_rps,
            "gpu_hours_month": round(gh, 3), "cost_cny_month": round(gh * rate, 2),
            "jobs": {s: n for (tt, s), n in job_stats.items() if tt == t},
        })
    return {"as_of": now.isoformat(), "items": items, "leases": [
        {k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in lease.items() if k != "waiters"}
        | {"waiting": len(lease["waiters"])} for lease in st.leases.status()]}


# ----------------------------------------------------------------------------- 租户 / API Key
class TenantBody(BaseModel):
    tenant_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,40}$")
    name: str
    interactive_rps: int = 20
    interactive_burst: int = 40
    batch_rps: int = 5
    daily_pages: int = 20_000


@router.post("/v1/admin/tenants", status_code=201)
def create_tenant(body: TenantBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, "admin")
    try:
        with st.engine.begin() as conn:
            conn.execute(insert(tenants).values(tenant_id=body.tenant_id, name=body.name))
            conn.execute(insert(quotas).values(tenant_id=body.tenant_id, interactive_rps=body.interactive_rps,
                                               interactive_burst=body.interactive_burst, batch_rps=body.batch_rps,
                                               daily_pages=body.daily_pages))
            write_audit(conn, actor=p.sub, tenant=body.tenant_id, action="tenant.create", resource=body.tenant_id)
    except IntegrityError as exc:
        raise ApiError("conflict", "tenant exists") from exc
    return {"tenant_id": body.tenant_id}


QUOTA_FIELDS = ("interactive_rps", "interactive_burst", "batch_rps", "daily_pages", "gpu_hours_month",
                "max_concurrent_jobs", "max_queued_jobs")


@router.get("/v1/admin/tenants")
def list_tenants(p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    """租户与配额（C-23）：配额 + 本月 GPU·时 + 今日页数 + 当前运行 / 排队。"""
    require(p, "admin", "sre")
    now = utcnow()
    gpu_hours = st.leases.gpu_hours(now.replace(day=1, hour=0, minute=0, second=0, microsecond=0), now)
    snap = {t["tenant"]: t for t in st.scheduler.snapshot()["tenants"]}
    rate = float(st.settings.extra.get("gpu_hour_cny", 0.96))
    with st.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(
            select(tenants.c.tenant_id, tenants.c.name, *[quotas.c[f] for f in QUOTA_FIELDS])
            .select_from(tenants.outerjoin(quotas, quotas.c.tenant_id == tenants.c.tenant_id))
            .order_by(tenants.c.tenant_id)).mappings()]
    items = []
    for r in rows:
        t = r["tenant_id"]
        gh = round(gpu_hours.get(t, 0.0), 3)
        quota = {f: r[f] for f in QUOTA_FIELDS}
        items.append({"tenant_id": t, "name": r["name"], "quota": quota,
                      "usage": {"gpu_hours_month": gh, "cost_cny_month": round(gh * rate, 2),
                                "pages_today": st.quota.pages_used(t),
                                "running": snap.get(t, {}).get("running", 0),
                                "queued": snap.get(t, {}).get("queued", 0)}})
    return {"as_of": now.isoformat(), "items": items}


class QuotaPatch(BaseModel):
    interactive_rps: int | None = Field(default=None, ge=1, le=10_000)
    interactive_burst: int | None = Field(default=None, ge=1, le=20_000)
    batch_rps: int | None = Field(default=None, ge=1, le=10_000)
    daily_pages: int | None = Field(default=None, ge=0, le=10_000_000)
    gpu_hours_month: float | None = Field(default=None, ge=0, le=100_000)
    max_concurrent_jobs: int | None = Field(default=None, ge=0, le=1000)
    max_queued_jobs: int | None = Field(default=None, ge=0, le=100_000)


@router.patch("/v1/admin/tenants/{tenant_id}/quota")
def update_quota(tenant_id: str, body: QuotaPatch, p: Principal = Depends(principal),
                 st: AppState = Depends(get_state)):
    require(p, "admin")
    changes = body.model_dump(exclude_none=True)
    if not changes:
        raise ApiError("validation_failed", "no quota fields to update")
    with st.engine.begin() as conn:
        if conn.execute(select(tenants.c.tenant_id).where(tenants.c.tenant_id == tenant_id)).first() is None:
            raise ApiError("not_found", "tenant not found")
        before = conn.execute(select(quotas).where(quotas.c.tenant_id == tenant_id)).mappings().first()
        if before is None:
            conn.execute(insert(quotas).values(tenant_id=tenant_id, **changes))
        else:
            conn.execute(update(quotas).where(quotas.c.tenant_id == tenant_id).values(**changes))
        write_audit(conn, actor=p.sub, tenant=tenant_id, action="quota.update", resource=tenant_id,
                    detail={"changes": changes, "before": {k: before[k] for k in changes} if before else None})
        row = conn.execute(select(quotas).where(quotas.c.tenant_id == tenant_id)).mappings().first()
    st.quota.invalidate(tenant_id)
    return {"tenant_id": tenant_id, "quota": {f: row[f] for f in QUOTA_FIELDS}}


class ApiKeyBody(BaseModel):
    tenant_id: str
    roles: list[str] = Field(default_factory=lambda: ["service"])
    description: str = ""


@router.post("/v1/admin/api-keys", status_code=201)
def create_api_key(body: ApiKeyBody, p: Principal = Depends(principal), st: AppState = Depends(get_state)):
    require(p, "admin")
    bad = set(body.roles) - ROLES
    if bad:
        raise ApiError("validation_failed", f"unknown roles {sorted(bad)}")
    key_id = secrets.token_hex(6)
    secret = secrets.token_urlsafe(32)
    with st.engine.begin() as conn:
        conn.execute(insert(api_keys).values(key_id=key_id, tenant_id=body.tenant_id,
                                             secret_sha256=hash_api_secret(secret), roles=body.roles,
                                             description=body.description))
        write_audit(conn, actor=p.sub, tenant=body.tenant_id, action="apikey.create", resource=key_id)
    return {"key_id": key_id, "api_key": f"bp_{key_id}.{secret}", "note": "仅显示一次，请妥善保存"}


# ----------------------------------------------------------------------------- dev 登录
class DevTokenBody(BaseModel):
    sub: str = "dev-user"
    tenant: str = "acme"
    roles: list[str] = Field(default_factory=lambda: ["viewer", "annotator", "ml-engineer", "sre", "admin"])


@router.post("/v1/dev/token", include_in_schema=False)
def dev_token(body: DevTokenBody, st: AppState = Depends(get_state)):
    if st.settings.auth_mode != "dev":
        raise ApiError("not_found", "not available")
    return {"access_token": issue_dev_token(st.settings.auth_dev_secret, body.sub, body.tenant, body.roles),
            "token_type": "bearer"}

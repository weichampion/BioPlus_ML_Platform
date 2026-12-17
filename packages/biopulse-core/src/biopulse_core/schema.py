"""平台核心表（SPEC §7.2 / §17.3）。

用 SQLAlchemy Core 声明，生产跑 PostgreSQL（JSON → JSONB），本地/测试可跑 SQLite。
表按领域分组：租户与审计 / TaskSpec / 数据 / 在线任务与复核 / 训练 / 发布 / GPU Lease / outbox。
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()

JsonType = JSON().with_variant(JSONB(), "postgresql")


def _ts(name: str, nullable: bool = True, default_now: bool = False) -> Column:
    if default_now:
        return Column(name, DateTime(timezone=True), nullable=False, server_default=func.now())
    return Column(name, DateTime(timezone=True), nullable=nullable)


# ---------------------------------------------------------------------------
# 租户 / 配额 / API Key / 审计（SPEC §6.4 / §11 / §14.5）
# ---------------------------------------------------------------------------
tenants = Table(
    "tenants", metadata,
    Column("tenant_id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("plan", Text, nullable=False, server_default="standard"),
    _ts("created_at", default_now=True),
)

quotas = Table(
    "quotas", metadata,
    Column("tenant_id", Text, ForeignKey("tenants.tenant_id"), primary_key=True),
    Column("interactive_rps", Integer, nullable=False, server_default="20"),
    Column("interactive_burst", Integer, nullable=False, server_default="40"),
    Column("batch_rps", Integer, nullable=False, server_default="5"),
    Column("daily_pages", Integer, nullable=False, server_default="20000"),
    Column("gpu_hours_month", Float, nullable=False, server_default="200"),
    # 异步任务排队（SPEC §17.7 C-20）：同时运行上限 / 排队上限（超过即 429 背压）
    Column("max_concurrent_jobs", Integer, nullable=False, server_default="2"),
    Column("max_queued_jobs", Integer, nullable=False, server_default="50"),
)

api_keys = Table(
    "api_keys", metadata,
    Column("key_id", Text, primary_key=True),
    Column("tenant_id", Text, nullable=False),
    Column("secret_sha256", Text, nullable=False),
    Column("roles", JsonType, nullable=False),
    Column("description", Text),
    _ts("created_at", default_now=True),
    _ts("revoked_at"),
)

audit_logs = Table(
    "audit_logs", metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    _ts("ts", default_now=True),
    Column("actor", Text, nullable=False),
    Column("tenant", Text),
    Column("action", Text, nullable=False),
    Column("resource", Text, nullable=False),
    Column("detail", JsonType),
)

webhooks = Table(
    "webhooks", metadata,
    Column("webhook_id", Text, primary_key=True),
    Column("tenant", Text, nullable=False),
    Column("url", Text, nullable=False),
    Column("secret", Text, nullable=False),
    Column("events", JsonType, nullable=False),
    _ts("created_at", default_now=True),
    Column("active", Boolean, nullable=False, server_default="1"),
)

# ---------------------------------------------------------------------------
# TaskSpec（FR-TASK-04：存储在 K8s CRD 或 PG）
# ---------------------------------------------------------------------------
task_specs = Table(
    "task_specs", metadata,
    Column("name", Text, nullable=False),
    Column("version", Integer, nullable=False),
    Column("task_type", Text, nullable=False),
    Column("spec", JsonType, nullable=False),
    Column("spec_sha256", Text, nullable=False),
    Column("created_by", Text),
    _ts("created_at", default_now=True),
    PrimaryKeyConstraint("name", "version"),
)

# ---------------------------------------------------------------------------
# 数据（SPEC §7.2，任务无关）
# ---------------------------------------------------------------------------
datasets = Table(
    "datasets", metadata,
    Column("dataset_id", Text, primary_key=True),
    Column("task_type", Text, nullable=False),
    Column("task_spec", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("iceberg_snapshot", BigInteger, nullable=False),
    Column("split_version", Text, nullable=False),
    Column("manifest_uri", Text, nullable=False),
    Column("manifest_sha256", Text),
    Column("stats_json", JsonType, nullable=False),
    Column("gate_report", JsonType),
    _ts("created_at", default_now=True),
    UniqueConstraint("task_type", "version"),
)

# 同一样本会出现在多个数据集版本里：主键为 (dataset_id, item_id)（SPEC §17.7 C-14）
items = Table(
    "items", metadata,
    Column("dataset_id", Text, nullable=False),
    Column("item_id", Text, nullable=False),
    Column("source_uri", Text, nullable=False),
    Column("source_sha256", Text, nullable=False),
    Column("group_key", Text),
    Column("split", Text, nullable=False),
    Column("meta", JsonType, nullable=False),
    Column("status", Text, nullable=False, server_default="ok"),
    PrimaryKeyConstraint("dataset_id", "item_id"),
)
Index("idx_items_item", items.c.item_id)

labels = Table(
    "labels", metadata,
    Column("item_id", Text, nullable=False),
    Column("label_version", Integer, nullable=False),
    Column("task_type", Text, nullable=False),
    Column("tenant", Text),
    Column("payload", JsonType, nullable=False),
    Column("previous_payload", JsonType),
    Column("source", Text, nullable=False),            # human/model/rule/imported
    Column("confidence", Float),
    Column("review_status", Text, nullable=False),
    Column("annotator_id", Text),
    _ts("created_at", default_now=True),
    PrimaryKeyConstraint("item_id", "label_version"),
)

predictions = Table(
    "predictions", metadata,
    Column("prediction_id", Text, primary_key=True),
    Column("item_id", Text),
    Column("tenant", Text),
    Column("task_type", Text, nullable=False),
    Column("model_name", Text, nullable=False),
    Column("model_version", Text, nullable=False),
    Column("payload", JsonType, nullable=False),
    Column("confidence", Float),
    Column("latency_ms", Integer),
    Column("trace_id", Text),
    _ts("created_at", default_now=True),
)

# ---------------------------------------------------------------------------
# 在线异步任务（SPEC §5.4 / §6.2）与复核队列（SPEC §7.7）
# ---------------------------------------------------------------------------
jobs = Table(
    "jobs", metadata,
    Column("job_id", Text, primary_key=True),
    Column("tenant", Text, nullable=False),
    Column("task_type", Text, nullable=False),
    Column("task_name", Text, nullable=False),
    Column("status", Text, nullable=False),            # queued/running/succeeded/failed/canceled
    Column("partial", Boolean, nullable=False, server_default="0"),
    Column("idempotency_key", Text),
    Column("request_sha256", Text),
    Column("input_uri", Text, nullable=False),
    Column("input_sha256", Text, nullable=False),
    Column("input_kind", Text, nullable=False),        # pdf / image
    Column("options", JsonType, nullable=False),
    Column("pages_total", Integer),
    Column("pages_done", Integer, nullable=False, server_default="0"),
    Column("pages_failed", Integer, nullable=False, server_default="0"),
    Column("items_found", Integer, nullable=False, server_default="0"),
    Column("results_uri", Text),
    Column("error_code", Text),
    Column("error_message", Text),
    Column("webhook_url", Text),
    Column("cancel_requested", Boolean, nullable=False, server_default="0"),
    Column("attempt", Integer, nullable=False, server_default="0"),
    Column("locked_by", Text),
    _ts("locked_until"),
    Column("created_by", Text),
    _ts("created_at", default_now=True),
    _ts("started_at"),
    _ts("finished_at"),
    # 调度（C-20/C-21）：priority ∈ low/normal/high/urgent；urgent 只能经管理员审批的加急申请获得
    Column("priority", Text, nullable=False, server_default="normal"),
    Column("preempt_requested", Boolean, nullable=False, server_default="0"),
    Column("paused_count", Integer, nullable=False, server_default="0"),
    Column("pause_reason", Text),
    _ts("last_paused_at"),
    UniqueConstraint("tenant", "idempotency_key", name="uq_jobs_tenant_idem"),
)
Index("idx_jobs_status_created", jobs.c.status, jobs.c.created_at)
Index("idx_jobs_status_priority", jobs.c.status, jobs.c.priority)
Index("idx_jobs_tenant_created", jobs.c.tenant, jobs.c.created_at)
Index("idx_jobs_tenant_status", jobs.c.tenant, jobs.c.status)
Index("idx_jobs_running_lease", jobs.c.status, jobs.c.locked_until)

job_pages = Table(
    "job_pages", metadata,
    Column("job_id", Text, nullable=False),
    Column("page_no", Integer, nullable=False),
    Column("status", Text, nullable=False),            # done / failed
    Column("attempt", Integer, nullable=False, server_default="0"),
    Column("result", JsonType),
    Column("error", Text),
    _ts("updated_at", default_now=True),
    PrimaryKeyConstraint("job_id", "page_no"),
)

review_items = Table(
    "review_items", metadata,
    Column("item_id", Text, primary_key=True),
    Column("tenant", Text, nullable=False),
    Column("task_type", Text, nullable=False),
    Column("task_name", Text, nullable=False),
    Column("source", Text, nullable=False),            # low_confidence/invalid/corrected/drift/active/audit
    Column("status", Text, nullable=False),            # pending/claimed/accepted/corrected/rejected
    Column("prediction", JsonType, nullable=False),
    Column("model_version", Text),
    Column("confidence", Float),
    Column("image_uri", Text),
    Column("job_id", Text),
    Column("page_no", Integer),
    Column("priority_score", Float, nullable=False, server_default="0"),
    Column("claimed_by", Text),
    _ts("claimed_at"),
    _ts("created_at", default_now=True),
    _ts("updated_at", default_now=True),
)
Index("idx_review_tenant_status", review_items.c.tenant, review_items.c.status, review_items.c.created_at)

# ---------------------------------------------------------------------------
# 训练（SPEC §8.1）
# ---------------------------------------------------------------------------
training_jobs = Table(
    "training_jobs", metadata,
    Column("training_job_id", Text, primary_key=True),
    Column("tenant", Text, nullable=False),
    Column("task_type", Text, nullable=False),
    Column("task_name", Text, nullable=False),
    Column("task_spec_version", Integer),
    Column("dataset_version", Text, nullable=False),
    Column("config_uri", Text, nullable=False),
    Column("base_model", Text),
    Column("priority", Text, nullable=False),
    Column("auto_release", Boolean, nullable=False, server_default="0"),
    Column("status", Text, nullable=False),            # queued/running/succeeded/failed/canceled
    Column("requested_by", Text, nullable=False),
    Column("idempotency_key", Text),
    Column("orchestrator_ref", Text),                  # Airflow dag_run_id / K8s Job 名
    _ts("created_at", default_now=True),
    _ts("finished_at"),
    UniqueConstraint("tenant", "idempotency_key", name="uq_training_jobs_idem"),
)

training_runs = Table(
    "training_runs", metadata,
    Column("training_run_id", Text, primary_key=True),
    Column("training_job_id", Text),
    Column("task_type", Text, nullable=False),
    Column("mlflow_run_id", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("metrics", JsonType),
    Column("repro_manifest", JsonType),
    Column("progress", JsonType),                      # 实时进度与曲线（C-26），见 biopulse_ml.progress
    Column("artifact_uri", Text),
    _ts("created_at", default_now=True),
    _ts("finished_at"),
)

# ---------------------------------------------------------------------------
# 发布（SPEC §9）
# ---------------------------------------------------------------------------
releases = Table(
    "releases", metadata,
    Column("release_id", Text, primary_key=True),
    Column("task_name", Text, nullable=False),
    Column("task_type", Text, nullable=False),
    Column("model", Text, nullable=False),             # 路由键（通常 = task_name）
    Column("semantic_version", Text, nullable=False),
    Column("training_run_id", Text, nullable=False, unique=True),   # FR-REL-12 幂等键
    Column("mlflow_run_id", Text, nullable=False),
    Column("dataset_version", Text, nullable=False),
    Column("git_sha", Text, nullable=False),
    Column("image_digest", Text, nullable=False, server_default=""),
    Column("source_uri", Text, nullable=False),
    Column("runtime", Text, nullable=False, server_default="onnx"),  # FR-REL-19 onnx|trt
    Column("models", JsonType, nullable=False),        # [{stage, triton_name, triton_version}]
    Column("artifact_uri", Text),
    Column("manifest_sha256", Text),
    Column("state", Text, nullable=False),
    _ts("state_entered_at", default_now=True),
    Column("canary_weight", Integer, nullable=False, server_default="0"),
    Column("canary_step", Integer, nullable=False, server_default="0"),
    _ts("canary_step_started_at"),
    Column("guardrail_streak", Integer, nullable=False, server_default="0"),
    Column("auto_promote", Boolean, nullable=False, server_default="0"),
    Column("dry_run", Boolean, nullable=False, server_default="0"),
    Column("previous_release_id", Text),
    Column("error_code", Text),
    Column("error_detail", Text),
    Column("attempt", Integer, nullable=False, server_default="0"),
    Column("locked_by", Text),
    _ts("locked_until"),
    Column("requested_by", Text),
    _ts("created_at", default_now=True),
    _ts("updated_at", default_now=True),
)
Index("idx_releases_state_created", releases.c.state, releases.c.created_at)

release_steps = Table(
    "release_steps", metadata,
    Column("release_id", Text, nullable=False),
    Column("step", Text, nullable=False),
    Column("status", Text, nullable=False),            # RUNNING | SUCCEEDED | FAILED
    Column("attempt", Integer, nullable=False, server_default="0"),
    Column("output", JsonType),
    Column("error", Text),
    _ts("started_at"),
    _ts("finished_at"),
    PrimaryKeyConstraint("release_id", "step"),
)

release_events = Table(
    "release_events", metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("release_id", Text, nullable=False),
    Column("event", Text, nullable=False),
    Column("actor", Text, nullable=False, server_default="controller"),
    Column("payload", JsonType),
    _ts("created_at", default_now=True),
)
Index("idx_release_events_release", release_events.c.release_id, release_events.c.id)

model_routes = Table(
    "model_routes", metadata,
    Column("model", Text, primary_key=True),
    Column("generation", BigInteger, nullable=False),
    Column("config", JsonType, nullable=False),
    _ts("updated_at", default_now=True),
)

triton_versions = Table(
    "triton_versions", metadata,
    Column("triton_name", Text, primary_key=True),
    Column("last_version", BigInteger, nullable=False),
)

# ---------------------------------------------------------------------------
# GPU Lease（SPEC §11.4）
# ---------------------------------------------------------------------------
gpu_leases = Table(
    "gpu_leases", metadata,
    Column("gpu_id", Text, primary_key=True),
    Column("tenant", Text, nullable=False),
    Column("job_id", Text, nullable=False),
    Column("priority", Integer, nullable=False),
    Column("state", Text, nullable=False),             # held | preempting
    Column("preemptible", Boolean, nullable=False),
    Column("ttl_seconds", Integer, nullable=False),
    _ts("acquired_at", default_now=True),
    _ts("heartbeat_at", default_now=True),
    Column("preempted_by", Text),
    _ts("preempt_deadline"),
)

gpu_lease_history = Table(
    "gpu_lease_history", metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("gpu_id", Text, nullable=False),
    Column("tenant", Text, nullable=False),
    Column("job_id", Text, nullable=False),
    Column("priority", Integer, nullable=False),
    _ts("acquired_at", default_now=True),
    _ts("released_at"),
    Column("end_reason", Text),                        # released / preempted / expired
    Column("preempted", Boolean, nullable=False, server_default="0"),
)
Index("idx_lease_history_tenant_time", gpu_lease_history.c.tenant, gpu_lease_history.c.acquired_at)

gpu_lease_waiters = Table(
    "gpu_lease_waiters", metadata,
    Column("gpu_id", Text, nullable=False),
    Column("job_id", Text, nullable=False),
    Column("tenant", Text, nullable=False),
    Column("priority", Integer, nullable=False),
    _ts("enqueued_at", default_now=True),
    PrimaryKeyConstraint("gpu_id", "job_id"),
)

# ---------------------------------------------------------------------------
# 抢占审批（SPEC §17.7 C-21）：用户申请加急 → 管理员审批 → 资源不足时暂停低优任务
# ---------------------------------------------------------------------------
preemption_requests = Table(
    "preemption_requests", metadata,
    Column("request_id", Text, primary_key=True),
    Column("tenant", Text, nullable=False),
    Column("target_kind", Text, nullable=False),          # job | training_job
    Column("target_id", Text, nullable=False),
    Column("requested_priority", Text, nullable=False, server_default="urgent"),
    Column("reason", Text, nullable=False),
    Column("status", Text, nullable=False),               # pending/approved/executed/rejected/cancelled
    Column("requested_by", Text, nullable=False),
    Column("decided_by", Text),
    Column("decision_note", Text),
    Column("victims", JsonType),                          # 被暂停 / 被要求让出的任务
    Column("assessment", JsonType),                       # 审批时的资源快照
    _ts("created_at", default_now=True),
    _ts("decided_at"),
    _ts("executed_at"),
)
Index("idx_preempt_status_created", preemption_requests.c.status, preemption_requests.c.created_at)
Index("idx_preempt_target", preemption_requests.c.target_kind, preemption_requests.c.target_id)

# ---------------------------------------------------------------------------
# 开发环境（SPEC §17.7 C-32 / C-33）：管理员维护镜像、创建带 JupyterLab 的 Pod，所有模型训练者共用
# ---------------------------------------------------------------------------
workspace_images = Table(
    "workspace_images", metadata,
    Column("image_id", Text, primary_key=True),
    Column("name", Text, nullable=False, unique=True),
    Column("kind", Text, nullable=False),                 # python | java
    Column("image", Text, nullable=False),
    Column("description", Text, nullable=False, server_default=""),
    Column("components", JsonType),                       # 预装组件清单（目前仅展示）
    Column("enabled", Boolean, nullable=False, server_default="1"),
    Column("created_by", Text, nullable=False),
    _ts("created_at", default_now=True),
)
workspaces = Table(
    "workspaces", metadata,
    Column("workspace_id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("owner", Text),                                # 历史字段，C-33 起不再指定使用者
    Column("tenant", Text, nullable=False),
    Column("image_id", Text, ForeignKey("workspace_images.image_id"), nullable=False),
    Column("cpu", Integer, nullable=False),
    Column("memory_gb", Integer, nullable=False),
    Column("gpumem_mb", Integer, nullable=False),         # 0 = 仅 CPU
    Column("password_hash", Text),                        # 历史字段，C-33 起不再使用密码
    Column("access_key", Text),                           # 本次启动的访问令牌；只由“打开”接口返回
    Column("node_port", Integer),
    Column("created_by", Text, nullable=False),
    _ts("created_at", default_now=True),
    _ts("started_at"),
    _ts("deleted_at"),
)
Index("idx_workspaces_owner", workspaces.c.tenant, workspaces.c.owner)
code_runs = Table(                                        # 正式运行（C-35 / C-36）：代码快照在独立 Pod 里跑
    "code_runs", metadata,
    Column("run_id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("tenant", Text, nullable=False),
    Column("workspace_id", Text, ForeignKey("workspaces.workspace_id")),  # 空 = 本地上传的代码包
    Column("package_name", Text),                         # 上传的文件名
    Column("model_id", Text),                             # 用哪个训练好的模型（推理 / 继续训练）
    Column("model_name", Text),                           # 成功后存成这个名字的模型；空 = 不存
    Column("model_path", Text),                           # 模型在结果里的位置；空 = 自动识别
    Column("build", Text),                                # building = 正在构建镜像 | done | 空 = 不需要构建
    Column("from_run", Text),                             # 用哪次运行的快照重新运行；空 = 当时的代码目录
    Column("source_dir", Text, nullable=False),
    Column("image", Text, nullable=False),
    Column("command", Text, nullable=False),
    Column("smoke_command", Text),
    Column("cpu", Integer, nullable=False),
    Column("memory_gb", Integer, nullable=False),
    Column("gpumem_mb", Integer, nullable=False),         # 0 = 仅 CPU
    Column("max_hours", Integer, nullable=False),
    Column("code", JsonType, nullable=False),             # 快照：sha256、文件数、大小、跳过的内容
    Column("status", Text, nullable=False),               # queued | running | succeeded | failed | canceled
    Column("reason", Text),
    Column("metrics", JsonType),                          # 每个指标的最后一个值
    Column("dataset_id", Text),                           # 挂载的数据集版本（C-39）；空 = 不用
    Column("created_by", Text, nullable=False),
    _ts("created_at", default_now=True),
    _ts("started_at"),
    _ts("finished_at"),
    _ts("deleted_at"),
)
Index("idx_code_runs_created", code_runs.c.created_at)

# 代码运行用的数据集（C-39）：上传 → Airflow 处理 → 17 号机的 /data/datasets/<id>
run_datasets = Table(
    "run_datasets", metadata,
    Column("dataset_id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("version", Integer, nullable=False),
    Column("tenant", Text, nullable=False),
    Column("description", Text),
    Column("source", Text, nullable=False),               # upload | server
    Column("source_path", Text),                          # server：/data/models 下的相对路径
    Column("files", JsonType, nullable=False),            # upload：[{path, size, parts}]，提交处理时定下
    Column("options", JsonType, nullable=False),          # dedupe、val_ratio
    Column("status", Text, nullable=False),               # uploading | processing | ready | failed | deleting
    Column("reason", Text),
    Column("dag_run_id", Text),
    Column("stats", JsonType),                            # 处理结果统计
    Column("manifest", JsonType),                         # 文件清单与样例
    Column("created_by", Text, nullable=False),
    _ts("created_at", default_now=True),
    _ts("started_at"),
    _ts("finished_at"),
    _ts("deleted_at"),
    UniqueConstraint("tenant", "name", "version", name="uq_run_datasets_version"),
)

trained_models = Table(                                   # 正式运行产出的模型（C-37）；文件在 runs/trained/
    "trained_models", metadata,
    Column("model_id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("version", Integer, nullable=False),
    Column("tenant", Text, nullable=False),
    Column("run_id", Text, ForeignKey("code_runs.run_id"), nullable=False),
    Column("info", JsonType, nullable=False),             # source_path、files、bytes、sha256、main_file
    Column("metrics", JsonType),
    Column("created_by", Text, nullable=False),
    _ts("created_at", default_now=True),
    _ts("deleted_at"),
    UniqueConstraint("name", "version", name="uq_trained_models_name_version"),
)

model_services = Table(                                   # 训练产出的模型部署成的在线接口（C-38）
    "model_services", metadata,
    Column("service_id", Text, primary_key=True),
    Column("name", Text, nullable=False, unique=True),    # 调用地址 /v1/serve/<name>/；删除后改名，让出这个名字
    Column("tenant", Text, nullable=False),
    Column("model_id", Text, ForeignKey("trained_models.model_id"), nullable=False),
    Column("store_id", Text, nullable=False),             # 代码和依赖的副本在 runs/<store_id>/，每次启动沿用
    Column("command", Text, nullable=False),
    Column("port", Integer, nullable=False),
    Column("health", Text, nullable=False),               # 就绪检查的路径；空 = 端口能连上就算就绪
    Column("cpu", Integer, nullable=False),
    Column("memory_gb", Integer, nullable=False),
    Column("gpumem_mb", Integer, nullable=False),         # 0 = 仅 CPU
    Column("idle_minutes", Integer, nullable=False),      # 这么久没有请求就停掉 Pod，下次请求再启动
    Column("key_sha256", Text, nullable=False),           # 调用密钥，只存哈希
    Column("status", Text, nullable=False),               # on | off（手动停用） | failed（启动不了，等人处理）
    Column("reason", Text),
    _ts("started_at"),                                    # 空 = 现在没有 Pod
    _ts("ready_at"),
    _ts("last_used_at"),
    Column("created_by", Text, nullable=False),
    _ts("created_at", default_now=True),
    _ts("deleted_at"),
)

# ---------------------------------------------------------------------------
# Transactional outbox（SPEC §9.3 P1：训练与 metrics 同事务写，Controller 轮询）
# ---------------------------------------------------------------------------
outbox = Table(
    "outbox", metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("event_id", Text, nullable=False, unique=True),
    Column("topic", Text, nullable=False),
    Column("key", Text, nullable=False),
    Column("payload", JsonType, nullable=False),
    _ts("created_at", default_now=True),
    _ts("published_at"),
)
Index("idx_outbox_unpublished", outbox.c.published_at, outbox.c.id)

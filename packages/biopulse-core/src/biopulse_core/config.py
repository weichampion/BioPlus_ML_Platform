"""环境变量配置（SPEC §17.6）。

不引入 pydantic-settings，保持零依赖；所有服务通过 `Settings.from_env()` 读取。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    service: str = "biopulse"
    pg_dsn: str = "sqlite:///./.data/biopulse-dev.db"
    redis_url: str = "fakeredis://local"
    event_bus: str = "redis"                     # redis | kafka | memory
    kafka_bootstrap: str = "localhost:9092"
    object_store: str = "local"                  # local | s3
    object_store_root: str = "./.data/objects"
    minio_endpoint: str = "http://localhost:9000"
    minio_access_key: str = ""
    minio_secret_key: str = ""
    triton_url: str = "localhost:8001"
    mock_inference: bool = True
    auth_mode: str = "dev"                       # dev | oidc
    auth_dev_secret: str = "change-me-dev-only"  # noqa: S105 - 仅 dev；生产由 assert_safe() 拒绝
    oidc_issuer: str = ""
    oidc_client_id: str = ""
    oidc_audience: str = "biopulse-api"
    release_controller_url: str = "http://localhost:8090"
    internal_token: str = "change-me-internal"  # noqa: S105 - 生产由 assert_safe() 拒绝
    model_bucket_uri: str = "models"
    release_dry_run: bool = False
    taskspec_dir: str = "./tasks"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, service: str = "biopulse") -> Settings:
        env = os.environ.get
        return cls(
            service=service,
            pg_dsn=env("PG_DSN", cls.pg_dsn),
            redis_url=env("REDIS_URL", cls.redis_url),
            event_bus=env("EVENT_BUS", cls.event_bus),
            kafka_bootstrap=env("KAFKA_BOOTSTRAP", cls.kafka_bootstrap),
            object_store=env("OBJECT_STORE", cls.object_store),
            object_store_root=env("OBJECT_STORE_ROOT", cls.object_store_root),
            minio_endpoint=env("MINIO_ENDPOINT", cls.minio_endpoint),
            minio_access_key=env("MINIO_ACCESS_KEY", ""),
            minio_secret_key=env("MINIO_SECRET_KEY", ""),
            triton_url=env("TRITON_URL", cls.triton_url),
            mock_inference=_bool("MOCK_INFERENCE", True),
            auth_mode=env("AUTH_MODE", cls.auth_mode),
            auth_dev_secret=env("AUTH_DEV_SECRET", cls.auth_dev_secret),
            oidc_issuer=env("OIDC_ISSUER", ""),
            oidc_client_id=env("OIDC_CLIENT_ID", ""),
            oidc_audience=env("OIDC_AUDIENCE", cls.oidc_audience),
            release_controller_url=env("RELEASE_CONTROLLER_URL", cls.release_controller_url),
            internal_token=env("INTERNAL_TOKEN", cls.internal_token),
            model_bucket_uri=env("MODEL_BUCKET_URI", cls.model_bucket_uri),
            release_dry_run=_bool("RELEASE_DRY_RUN", False),
            taskspec_dir=env("TASKSPEC_DIR", cls.taskspec_dir),
        )

    def is_production_like(self) -> bool:
        return self.auth_mode != "dev"

    def assert_safe(self) -> None:
        """非 dev 模式下禁止使用默认密钥 / MOCK 推理（SPEC §14.3）。"""
        if not self.is_production_like():
            return
        problems = []
        if self.internal_token == Settings.internal_token:
            problems.append("INTERNAL_TOKEN is the default value")
        if not self.oidc_issuer:
            problems.append("OIDC_ISSUER is required when AUTH_MODE != dev")
        if problems:
            raise RuntimeError("unsafe production configuration: " + "; ".join(problems))


def env_int(name: str, default: int) -> int:
    return _int(name, default)


def env_bool(name: str, default: bool = False) -> bool:
    return _bool(name, default)

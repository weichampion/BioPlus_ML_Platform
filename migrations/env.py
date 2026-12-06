"""Alembic 环境（P0-5）：target_metadata = biopulse_core.schema.metadata。

- 本地/CI：`PG_DSN=sqlite:///... alembic upgrade head`
- 真机：`PG_DSN=postgresql://... alembic upgrade head`（先对已有库 `alembic stamp head`）
"""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from biopulse_core.db import normalize_dsn
from biopulse_core.schema import metadata

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# 环境变量优先，避免把生产 DSN 写进 alembic.ini。
if os.environ.get("PG_DSN"):
    config.set_main_option("sqlalchemy.url", normalize_dsn(os.environ["PG_DSN"]))

target_metadata = metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True,
                      dialect_opts={"paramstyle": "named"}, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.", poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

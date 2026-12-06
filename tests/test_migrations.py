"""P0-5：Alembic 基线与 schema 一致，且能在空库上升级 / 降级。"""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from biopulse_core.schema import metadata
from sqlalchemy import create_engine, inspect

ROOT = Path(__file__).resolve().parents[1]


def _config(dsn: str) -> Config:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", dsn)
    return cfg


def test_baseline_upgrade_matches_metadata(tmp_path, monkeypatch):
    dsn = f"sqlite:///{tmp_path}/migrate.db"
    monkeypatch.setenv("PG_DSN", dsn)
    cfg = _config(dsn)
    command.upgrade(cfg, "head")

    engine = create_engine(dsn)
    tables = set(inspect(engine).get_table_names()) - {"alembic_version"}
    assert tables == set(metadata.tables)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), metadata)
    assert diff == []

    command.downgrade(cfg, "base")
    assert set(inspect(engine).get_table_names()) == {"alembic_version"}

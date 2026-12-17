"""datasets for code runs, prepared by Airflow (SPEC §17.7 C-39)

Revision ID: c9d4e7a1f203
Revises: b3f7d2a90c15
Create Date: 2026-12-17 16:00:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'c9d4e7a1f203'
down_revision: str | None = 'b3f7d2a90c15'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None
TS = sa.DateTime(timezone=True)
JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    op.create_table(
        'run_datasets',
        sa.Column('dataset_id', sa.Text(), primary_key=True),
        sa.Column('name', sa.Text(), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False),
        sa.Column('tenant', sa.Text(), nullable=False),
        sa.Column('description', sa.Text()),
        sa.Column('source', sa.Text(), nullable=False),
        sa.Column('source_path', sa.Text()),
        sa.Column('files', JSON, nullable=False),
        sa.Column('options', JSON, nullable=False),
        sa.Column('status', sa.Text(), nullable=False),
        sa.Column('reason', sa.Text()),
        sa.Column('dag_run_id', sa.Text()),
        sa.Column('stats', JSON),
        sa.Column('manifest', JSON),
        sa.Column('created_by', sa.Text(), nullable=False),
        sa.Column('created_at', TS, nullable=False, server_default=sa.func.now()),
        sa.Column('started_at', TS),
        sa.Column('finished_at', TS),
        sa.Column('deleted_at', TS),
        sa.UniqueConstraint('tenant', 'name', 'version', name='uq_run_datasets_version'))
    with op.batch_alter_table('code_runs') as t:
        t.add_column(sa.Column('dataset_id', sa.Text()))


def downgrade() -> None:
    with op.batch_alter_table('code_runs') as t:
        t.drop_column('dataset_id')
    op.drop_table('run_datasets')

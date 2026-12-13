"""code runs: official training runs of a workspace's code (SPEC §17.7 C-35)

Revision ID: e7a94d20b6c8
Revises: d81b6c3fa524
Create Date: 2026-12-13 17:30:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'e7a94d20b6c8'
down_revision: str | None = 'd81b6c3fa524'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None
JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')
TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        'code_runs',
        sa.Column('run_id', sa.Text(), primary_key=True),
        sa.Column('name', sa.Text(), nullable=False),
        sa.Column('tenant', sa.Text(), nullable=False),
        sa.Column('workspace_id', sa.Text(), sa.ForeignKey('workspaces.workspace_id'), nullable=False),
        sa.Column('from_run', sa.Text()),
        sa.Column('source_dir', sa.Text(), nullable=False),
        sa.Column('image', sa.Text(), nullable=False),
        sa.Column('command', sa.Text(), nullable=False),
        sa.Column('smoke_command', sa.Text()),
        sa.Column('cpu', sa.Integer(), nullable=False),
        sa.Column('memory_gb', sa.Integer(), nullable=False),
        sa.Column('gpumem_mb', sa.Integer(), nullable=False),
        sa.Column('max_hours', sa.Integer(), nullable=False),
        sa.Column('code', JSON, nullable=False),
        sa.Column('status', sa.Text(), nullable=False),
        sa.Column('reason', sa.Text()),
        sa.Column('metrics', JSON),
        sa.Column('created_by', sa.Text(), nullable=False),
        sa.Column('created_at', TS, nullable=False, server_default=sa.func.now()),
        sa.Column('started_at', TS),
        sa.Column('finished_at', TS),
        sa.Column('deleted_at', TS))
    op.create_index('idx_code_runs_created', 'code_runs', ['created_at'])


def downgrade() -> None:
    op.drop_table('code_runs')

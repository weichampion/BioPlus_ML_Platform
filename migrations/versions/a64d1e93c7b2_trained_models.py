"""models produced by code runs, reusable for inference (SPEC §17.7 C-37)

Revision ID: a64d1e93c7b2
Revises: f2c81a7b5d30
Create Date: 2026-12-14 10:00:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'a64d1e93c7b2'
down_revision: str | None = 'f2c81a7b5d30'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None
JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')
TS = sa.DateTime(timezone=True)
COLUMNS = ('model_id', 'model_name', 'model_path')


def upgrade() -> None:
    with op.batch_alter_table('code_runs') as t:
        for c in COLUMNS:
            t.add_column(sa.Column(c, sa.Text()))
    op.create_table(
        'trained_models',
        sa.Column('model_id', sa.Text(), primary_key=True),
        sa.Column('name', sa.Text(), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False),
        sa.Column('tenant', sa.Text(), nullable=False),
        sa.Column('run_id', sa.Text(), sa.ForeignKey('code_runs.run_id'), nullable=False),
        sa.Column('info', JSON, nullable=False),
        sa.Column('metrics', JSON),
        sa.Column('created_by', sa.Text(), nullable=False),
        sa.Column('created_at', TS, nullable=False, server_default=sa.func.now()),
        sa.Column('deleted_at', TS),
        sa.UniqueConstraint('name', 'version', name='uq_trained_models_name_version'))


def downgrade() -> None:
    op.drop_table('trained_models')
    with op.batch_alter_table('code_runs') as t:
        for c in COLUMNS:
            t.drop_column(c)

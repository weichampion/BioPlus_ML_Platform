"""online endpoints for trained models (SPEC §17.7 C-38)

Revision ID: b3f7d2a90c15
Revises: a64d1e93c7b2
Create Date: 2026-12-14 16:30:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = 'b3f7d2a90c15'
down_revision: str | None = 'a64d1e93c7b2'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None
TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        'model_services',
        sa.Column('service_id', sa.Text(), primary_key=True),
        sa.Column('name', sa.Text(), nullable=False, unique=True),
        sa.Column('tenant', sa.Text(), nullable=False),
        sa.Column('model_id', sa.Text(), sa.ForeignKey('trained_models.model_id'), nullable=False),
        sa.Column('store_id', sa.Text(), nullable=False),
        sa.Column('command', sa.Text(), nullable=False),
        sa.Column('port', sa.Integer(), nullable=False),
        sa.Column('health', sa.Text(), nullable=False),
        sa.Column('cpu', sa.Integer(), nullable=False),
        sa.Column('memory_gb', sa.Integer(), nullable=False),
        sa.Column('gpumem_mb', sa.Integer(), nullable=False),
        sa.Column('idle_minutes', sa.Integer(), nullable=False),
        sa.Column('key_sha256', sa.Text(), nullable=False),
        sa.Column('status', sa.Text(), nullable=False),
        sa.Column('reason', sa.Text()),
        sa.Column('started_at', TS),
        sa.Column('ready_at', TS),
        sa.Column('last_used_at', TS),
        sa.Column('created_by', sa.Text(), nullable=False),
        sa.Column('created_at', TS, nullable=False, server_default=sa.func.now()),
        sa.Column('deleted_at', TS))


def downgrade() -> None:
    op.drop_table('model_services')

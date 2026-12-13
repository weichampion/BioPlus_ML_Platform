"""development workspaces (SPEC §17.7 C-32)

- workspace_images：管理员维护的开发环境镜像（python / java）
- workspaces：分配给模型训练者的开发环境

Revision ID: c5e2f8a91d07
Revises: a3d7c05b1f42
Create Date: 2026-12-13 12:00:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'c5e2f8a91d07'
down_revision: str | None = 'a3d7c05b1f42'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        'workspace_images',
        sa.Column('image_id', sa.Text(), primary_key=True),
        sa.Column('name', sa.Text(), nullable=False, unique=True),
        sa.Column('kind', sa.Text(), nullable=False),
        sa.Column('image', sa.Text(), nullable=False),
        sa.Column('description', sa.Text(), nullable=False, server_default=''),
        sa.Column('components', sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')),
        sa.Column('enabled', sa.Boolean(), nullable=False, server_default='1'),
        sa.Column('created_by', sa.Text(), nullable=False),
        sa.Column('created_at', _TS, nullable=False, server_default=sa.func.now()))
    op.create_table(
        'workspaces',
        sa.Column('workspace_id', sa.Text(), primary_key=True),
        sa.Column('name', sa.Text(), nullable=False),
        sa.Column('owner', sa.Text(), nullable=False),
        sa.Column('tenant', sa.Text(), nullable=False),
        sa.Column('image_id', sa.Text(), sa.ForeignKey('workspace_images.image_id'), nullable=False),
        sa.Column('cpu', sa.Integer(), nullable=False),
        sa.Column('memory_gb', sa.Integer(), nullable=False),
        sa.Column('gpumem_mb', sa.Integer(), nullable=False),
        sa.Column('password_hash', sa.Text(), nullable=False),
        sa.Column('node_port', sa.Integer()),
        sa.Column('created_by', sa.Text(), nullable=False),
        sa.Column('created_at', _TS, nullable=False, server_default=sa.func.now()),
        sa.Column('started_at', _TS),
        sa.Column('deleted_at', _TS))
    op.create_index('idx_workspaces_owner', 'workspaces', ['tenant', 'owner'])


def downgrade() -> None:
    op.drop_table('workspaces')
    op.drop_table('workspace_images')

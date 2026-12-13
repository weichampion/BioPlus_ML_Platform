"""workspaces are shared by all trainers (SPEC §17.7 C-33)

- workspaces.access_key：每次启动新生成的访问令牌，平台打开环境时使用
- owner / password_hash 不再写入，保留历史数据，改为可空

Revision ID: d81b6c3fa524
Revises: c5e2f8a91d07
Create Date: 2026-12-13 14:00:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = 'd81b6c3fa524'
down_revision: str | None = 'c5e2f8a91d07'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table('workspaces') as t:
        t.add_column(sa.Column('access_key', sa.Text(), nullable=True))
        t.alter_column('owner', existing_type=sa.Text(), nullable=True)
        t.alter_column('password_hash', existing_type=sa.Text(), nullable=True)


def downgrade() -> None:
    op.execute("UPDATE workspaces SET owner = COALESCE(owner, created_by), password_hash = COALESCE(password_hash, '')")
    with op.batch_alter_table('workspaces') as t:
        t.alter_column('password_hash', existing_type=sa.Text(), nullable=False)
        t.alter_column('owner', existing_type=sa.Text(), nullable=False)
        t.drop_column('access_key')

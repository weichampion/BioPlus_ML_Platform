"""training run live progress (SPEC §17.7 C-26)

- training_runs.progress：模型名、步数、剩余时间、损失 / 验证曲线、续训记录

Revision ID: a3d7c05b1f42
Revises: 8c4f1d2e9a10
Create Date: 2026-12-12 16:00:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'a3d7c05b1f42'
down_revision: str | None = '8c4f1d2e9a10'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('training_runs', sa.Column(
        'progress', sa.JSON().with_variant(postgresql.JSONB(), 'postgresql'), nullable=True))


def downgrade() -> None:
    op.drop_column('training_runs', 'progress')

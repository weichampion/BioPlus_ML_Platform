"""code runs from packages uploaded from a local machine (SPEC §17.7 C-36)

Revision ID: f2c81a7b5d30
Revises: e7a94d20b6c8
Create Date: 2026-12-14 09:00:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = 'f2c81a7b5d30'
down_revision: str | None = 'e7a94d20b6c8'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table('code_runs') as t:
        t.alter_column('workspace_id', existing_type=sa.Text(), nullable=True)
        t.add_column(sa.Column('package_name', sa.Text()))
        t.add_column(sa.Column('build', sa.Text()))


def downgrade() -> None:
    op.execute('DELETE FROM code_runs WHERE workspace_id IS NULL')
    with op.batch_alter_table('code_runs') as t:
        t.drop_column('build')
        t.drop_column('package_name')
        t.alter_column('workspace_id', existing_type=sa.Text(), nullable=False)

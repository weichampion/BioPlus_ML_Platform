"""high concurrency scheduling indexes (SPEC §17.7 C-24)

- jobs: idx_jobs_tenant_status, idx_jobs_running_lease

Revision ID: 8c4f1d2e9a10
Revises: 29731b668760
Create Date: 2026-12-07 06:35:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = '8c4f1d2e9a10'
down_revision: str | None = '29731b668760'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index('idx_jobs_tenant_status', 'jobs', ['tenant', 'status'], unique=False)
    op.create_index('idx_jobs_running_lease', 'jobs', ['status', 'locked_until'], unique=False)


def downgrade() -> None:
    op.drop_index('idx_jobs_running_lease', table_name='jobs')
    op.drop_index('idx_jobs_tenant_status', table_name='jobs')

"""scheduling and preemption approval（SPEC §17.7 C-20 / C-21）

- jobs：priority / preempt_requested / paused_count / pause_reason / last_paused_at
- quotas：max_concurrent_jobs / max_queued_jobs
- preemption_requests：加急（抢占）申请与审批

Revision ID: 29731b668760
Revises: 0061c1191034
Create Date: 2026-12-05 22:15:43.730148
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '29731b668760'
down_revision: str | None = '0061c1191034'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql')


def upgrade() -> None:
    op.create_table(
        'preemption_requests',
        sa.Column('request_id', sa.Text(), nullable=False),
        sa.Column('tenant', sa.Text(), nullable=False),
        sa.Column('target_kind', sa.Text(), nullable=False),
        sa.Column('target_id', sa.Text(), nullable=False),
        sa.Column('requested_priority', sa.Text(), server_default='urgent', nullable=False),
        sa.Column('reason', sa.Text(), nullable=False),
        sa.Column('status', sa.Text(), nullable=False),
        sa.Column('requested_by', sa.Text(), nullable=False),
        sa.Column('decided_by', sa.Text(), nullable=True),
        sa.Column('decision_note', sa.Text(), nullable=True),
        sa.Column('victims', JSON, nullable=True),
        sa.Column('assessment', JSON, nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'),
                  nullable=False),
        sa.Column('decided_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('executed_at', sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint('request_id'),
    )
    op.create_index('idx_preempt_status_created', 'preemption_requests', ['status', 'created_at'], unique=False)
    op.create_index('idx_preempt_target', 'preemption_requests', ['target_kind', 'target_id'], unique=False)
    with op.batch_alter_table('jobs') as batch:
        batch.add_column(sa.Column('priority', sa.Text(), server_default='normal', nullable=False))
        batch.add_column(sa.Column('preempt_requested', sa.Boolean(), server_default='0', nullable=False))
        batch.add_column(sa.Column('paused_count', sa.Integer(), server_default='0', nullable=False))
        batch.add_column(sa.Column('pause_reason', sa.Text(), nullable=True))
        batch.add_column(sa.Column('last_paused_at', sa.DateTime(timezone=True), nullable=True))
    op.create_index('idx_jobs_status_priority', 'jobs', ['status', 'priority'], unique=False)
    with op.batch_alter_table('quotas') as batch:
        batch.add_column(sa.Column('max_concurrent_jobs', sa.Integer(), server_default='2', nullable=False))
        batch.add_column(sa.Column('max_queued_jobs', sa.Integer(), server_default='50', nullable=False))


def downgrade() -> None:
    with op.batch_alter_table('quotas') as batch:
        batch.drop_column('max_queued_jobs')
        batch.drop_column('max_concurrent_jobs')
    op.drop_index('idx_jobs_status_priority', table_name='jobs')
    with op.batch_alter_table('jobs') as batch:
        batch.drop_column('last_paused_at')
        batch.drop_column('pause_reason')
        batch.drop_column('paused_count')
        batch.drop_column('preempt_requested')
        batch.drop_column('priority')
    op.drop_index('idx_preempt_target', table_name='preemption_requests')
    op.drop_index('idx_preempt_status_created', table_name='preemption_requests')
    op.drop_table('preemption_requests')

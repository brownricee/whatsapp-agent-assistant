"""pending_actions

Proposed changes waiting for the user's yes or no (#29). A partial unique index allows at most one
``open`` row per user.

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "pending_actions",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "user_id", sa.UUID(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("action_type", sa.String(), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("status", sa.String(), server_default="open", nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_by_message_id",
            sa.UUID(),
            sa.ForeignKey("messages.id", ondelete="SET NULL"),
        ),
        sa.Column("executed_at", sa.DateTime(timezone=True)),
        sa.Column("result", postgresql.JSONB()),
    )
    op.create_index(
        "ix_pending_actions_user_id_created_at", "pending_actions", ["user_id", "created_at"]
    )
    op.create_index(
        "uq_pending_actions_one_open_per_user",
        "pending_actions",
        ["user_id"],
        unique=True,
        postgresql_where=sa.text("status = 'open'"),
    )


def downgrade() -> None:
    op.drop_table("pending_actions")

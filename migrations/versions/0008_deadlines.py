"""deadlines (Deadlines from a Syllabus, #49)

Revision ID: 0008
Revises: 0006

``down_revision`` is 0006 on this branch; 0007 (the Course-match question, #48) is re-chained
before it when the two branches merge.
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "deadlines",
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
        sa.Column(
            "course_id", sa.UUID(), sa.ForeignKey("courses.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("document_id", sa.UUID(), sa.ForeignKey("documents.id", ondelete="SET NULL")),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("type", sa.String(), nullable=False),
        sa.Column("due_at", sa.DateTime(timezone=True)),
        sa.Column("time_assumed", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("week_number", sa.Integer()),
        sa.Column("weekday", sa.Integer()),
        sa.Column("date_text", sa.Text(), nullable=False),
        sa.Column("source_text", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("needs_check", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("calendar_event_id", sa.String()),
    )
    op.create_index("ix_deadlines_user_id_due_at", "deadlines", ["user_id", "due_at"])
    op.create_index("ix_deadlines_course_id", "deadlines", ["course_id"])


def downgrade() -> None:
    op.drop_table("deadlines")

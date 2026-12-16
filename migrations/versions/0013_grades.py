"""grades: the Grades the owner reports (#57)

A Grade belongs to a Grading Component and goes with it. ``label`` names it within its component
("Quiz 3"), unique there, so reporting the same label again corrects the Grade.

Revision ID: 0013
Revises: 0012
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "grades",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "user_id",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "course_id",
            UUID(as_uuid=True),
            sa.ForeignKey("courses.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "component_id",
            UUID(as_uuid=True),
            sa.ForeignKey("grading_components.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("label", sa.String, nullable=False),
        sa.Column("score", sa.Float, nullable=False),
        sa.Column("max_score", sa.Float, nullable=False),
        sa.UniqueConstraint("component_id", "label", name="uq_grades_component_id_label"),
    )
    op.create_index("ix_grades_user_id_course_id", "grades", ["user_id", "course_id"])


def downgrade() -> None:
    op.drop_table("grades")

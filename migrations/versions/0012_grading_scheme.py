"""A Course's grading scheme: grading_components, grading_rules and grading_scale (#56)

One scheme per Course. ``position`` keeps components and rules in the order the Syllabus (or the
owner) lists them. A rule's ``params`` are its primitive's own fields (see ``app.grading.scheme``);
``source_text`` is the sentence it came from, the whole rule for an ``uncomputed`` one. Component
names and scale letters are unique per Course.

Revision ID: 0012
Revises: 0011
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def _common() -> list[sa.Column[object]]:
    return [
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
    ]


def upgrade() -> None:
    op.create_table(
        "grading_components",
        *_common(),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("name", sa.String, nullable=False),
        sa.Column("weight", sa.Float, nullable=False),
        sa.UniqueConstraint("course_id", "name", name="uq_grading_components_course_id_name"),
    )
    op.create_index(
        "ix_grading_components_user_id_course_id", "grading_components", ["user_id", "course_id"]
    )
    op.create_table(
        "grading_rules",
        *_common(),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("kind", sa.String, nullable=False),
        sa.Column("params", JSONB, server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("source_text", sa.Text),
    )
    op.create_index("ix_grading_rules_user_id_course_id", "grading_rules", ["user_id", "course_id"])
    op.create_table(
        "grading_scale",
        *_common(),
        sa.Column("letter", sa.String, nullable=False),
        sa.Column("min_percent", sa.Float, nullable=False),
        sa.UniqueConstraint("course_id", "letter", name="uq_grading_scale_course_id_letter"),
    )
    op.create_index("ix_grading_scale_user_id_course_id", "grading_scale", ["user_id", "course_id"])


def downgrade() -> None:
    op.drop_table("grading_scale")
    op.drop_table("grading_rules")
    op.drop_table("grading_components")

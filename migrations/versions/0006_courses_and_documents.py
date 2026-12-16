"""courses, documents, agent_runs.kind and messages.filename (syllabus intake, #47)

Revision ID: 0006
Revises: 0005
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def _common() -> list[sa.Column[object]]:
    return [
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    ]


def upgrade() -> None:
    op.add_column("messages", sa.Column("filename", sa.String()))
    op.add_column(
        "agent_runs",
        sa.Column("kind", sa.String(), server_default="agent", nullable=False),
    )
    op.create_table(
        "courses",
        *_common(),
        sa.Column(
            "user_id", sa.UUID(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("code", sa.String(), nullable=False),
        sa.Column("name", sa.String()),
        sa.Column("term", sa.String()),
        sa.Column("instructor", sa.String()),
    )
    op.create_index("ix_courses_user_id_code", "courses", ["user_id", "code"])
    op.create_table(
        "documents",
        *_common(),
        sa.Column(
            "user_id", sa.UUID(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("course_id", sa.UUID(), sa.ForeignKey("courses.id", ondelete="CASCADE")),
        sa.Column("filename", sa.String()),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("detected_course", postgresql.JSONB(), nullable=False),
        sa.UniqueConstraint("user_id", "sha256", name="uq_documents_user_id_sha256"),
    )


def downgrade() -> None:
    op.drop_table("documents")
    op.drop_table("courses")
    op.drop_column("agent_runs", "kind")
    op.drop_column("messages", "filename")

"""term dates on courses and their source, and the stated time of a waiting Deadline (#50)

Revision ID: 0008
Revises: 0007
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("courses", sa.Column("term_start_date", sa.Date()))
    op.add_column("courses", sa.Column("term_end_date", sa.Date()))
    op.add_column("courses", sa.Column("term_source", sa.String()))
    op.add_column("deadlines", sa.Column("due_time", sa.Time()))


def downgrade() -> None:
    op.drop_column("deadlines", "due_time")
    op.drop_column("courses", "term_source")
    op.drop_column("courses", "term_end_date")
    op.drop_column("courses", "term_start_date")

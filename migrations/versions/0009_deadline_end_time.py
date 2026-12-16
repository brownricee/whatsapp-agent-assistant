"""the stated end time of a Deadline (an exam's span), for its calendar event (#51)

Revision ID: 0009
Revises: 0008
"""

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("deadlines", sa.Column("due_end_time", sa.Time()))


def downgrade() -> None:
    op.drop_column("deadlines", "due_end_time")

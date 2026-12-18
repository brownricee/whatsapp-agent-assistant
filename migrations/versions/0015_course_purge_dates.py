"""courses: purge_after and purge_warned_on, for the Purge (#67) and its warning

``purge_after`` is the day a Course is Purged when the owner said "keep"; null means Term end
+ 14 days. ``purge_warned_on`` is the last day (User Timezone) a reply carried its Purge
warning. Both null for every existing Course.

Revision ID: 0015
Revises: 0014
"""

import sqlalchemy as sa
from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("courses", sa.Column("purge_after", sa.Date(), nullable=True))
    op.add_column("courses", sa.Column("purge_warned_on", sa.Date(), nullable=True))


def downgrade() -> None:
    op.drop_column("courses", "purge_warned_on")
    op.drop_column("courses", "purge_after")

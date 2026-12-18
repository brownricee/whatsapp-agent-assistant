"""agent_runs: the prompt-cache share of each run's input tokens (#59)

``input_tokens`` stays the total the model read; ``cache_read_tokens`` and
``cache_write_tokens`` say how much of it came from or went to the prompt cache. Earlier runs
never used the cache, so 0 is right for them.

Revision ID: 0014
Revises: 0013
"""

import sqlalchemy as sa
from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for column in ("cache_read_tokens", "cache_write_tokens"):
        op.add_column(
            "agent_runs",
            sa.Column(column, sa.Integer(), server_default="0", nullable=False),
        )


def downgrade() -> None:
    op.drop_column("agent_runs", "cache_write_tokens")
    op.drop_column("agent_runs", "cache_read_tokens")

"""one reply per inbound message

The worker commits an outbound row (status ``sending``) before each WhatsApp send (#14). This
partial unique index makes "at most one reply or send intent per inbound message" a database
guarantee rather than only a worker convention. ``messages.status`` is a plain string column, so
the new ``sending`` / ``sent`` values need no change of their own.

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "uq_messages_reply_to_message_id",
        "messages",
        ["reply_to_message_id"],
        unique=True,
        postgresql_where=sa.text("reply_to_message_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_messages_reply_to_message_id", table_name="messages")

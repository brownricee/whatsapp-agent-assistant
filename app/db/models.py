"""ORM models. The schema itself is created only by Alembic migrations (``migrations/``).

Every table has a UUID ``id`` and ``created_at`` / ``updated_at``. Every user-owned table has a
``user_id`` foreign key, and every query against one filters by it.
"""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Direction(StrEnum):
    IN = "in"
    OUT = "out"


class MessageStatus(StrEnum):
    """Stored as these plain strings.

    Inbound: received -> processing -> replied (or failed).
    Outbound reply: sending (intent, committed before the WhatsApp send) -> sent.
    Outbound notice (not a reply, e.g. "Calendar connected."): queued -> sending -> sent, or
    queued -> failed when Graph refused it.
    """

    RECEIVED = "received"
    PROCESSING = "processing"
    REPLIED = "replied"
    FAILED = "failed"
    SENDING = "sending"
    SENT = "sent"
    QUEUED = "queued"


class _Common:
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class User(_Common, Base):
    __tablename__ = "users"

    wa_phone: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    timezone: Mapped[str] = mapped_column(String, server_default="America/Chicago", nullable=False)
    last_inbound_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class GoogleCredential(_Common, Base):
    """Encrypted Google tokens (Fernet, ``TOKEN_ENCRYPTION_KEY``); one row per linked user."""

    __tablename__ = "google_credentials"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    refresh_token_enc: Mapped[str] = mapped_column(Text, nullable=False)
    access_token_enc: Mapped[str | None] = mapped_column(Text)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    scopes: Mapped[str] = mapped_column(Text, nullable=False)


class Message(_Common, Base):
    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_messages_user_id_created_at", "user_id", "created_at"),
        # At most one reply (or send intent) per inbound message (migration 0003).
        Index(
            "uq_messages_reply_to_message_id",
            "reply_to_message_id",
            unique=True,
            postgresql_where=text("reply_to_message_id IS NOT NULL"),
        ),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    # Unique (dedupe backstop); NULL for outbound messages.
    wa_message_id: Mapped[str | None] = mapped_column(String, unique=True)
    direction: Mapped[str] = mapped_column(String, nullable=False)  # Direction
    # "text" | "document" | "template" | any other raw WhatsApp type for unsupported inbound.
    type: Mapped[str] = mapped_column(String, nullable=False)
    body: Mapped[str | None] = mapped_column(Text)
    media_id: Mapped[str | None] = mapped_column(String)
    # A MessageStatus value; a plain string column, so no migration.
    status: Mapped[str] = mapped_column(
        String, server_default=MessageStatus.RECEIVED.value, nullable=False
    )
    reply_to_message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id", ondelete="SET NULL")
    )


class AgentRun(_Common, Base):
    """One agent run for one inbound message: success, fallback or failure.

    ``tool_calls`` is a list of ``{name, input, ok, result, latency_ms}`` (``result`` shortened).
    It holds user content, so it lives in the database only and is never logged.
    """

    __tablename__ = "agent_runs"
    __table_args__ = (
        Index("ix_agent_runs_user_id_created_at", "user_id", "created_at"),
        Index("ix_agent_runs_message_id", "message_id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id", ondelete="CASCADE"), nullable=False
    )
    model: Mapped[str] = mapped_column(String, nullable=False)
    iterations: Mapped[int] = mapped_column(Integer, nullable=False)
    tool_calls: Mapped[list[dict[str, object]]] = mapped_column(
        JSONB, server_default=text("'[]'::jsonb"), nullable=False
    )
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    error: Mapped[str | None] = mapped_column(String)

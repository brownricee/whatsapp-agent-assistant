"""ORM models. The schema itself is created only by Alembic migrations (``migrations/``).

Every table has a UUID ``id`` and ``created_at`` / ``updated_at``. Every user-owned table has a
``user_id`` foreign key, and every query against one filters by it.
"""

import uuid
from datetime import date, datetime, time
from enum import StrEnum

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    ColumnElement,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Time,
    UniqueConstraint,
    and_,
    false,
    func,
    or_,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.core.dates import RelativeDay, Term

# The size of the ``chunks.embedding`` vector column (migration 0011); ``EMBEDDING_DIM`` must
# equal it (the settings check this at startup), and a new size needs a migration.
EMBEDDING_COLUMN_DIM = 1024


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
    filename: Mapped[str | None] = mapped_column(String)  # a document's file name
    # A MessageStatus value; a plain string column, so no migration.
    status: Mapped[str] = mapped_column(
        String, server_default=MessageStatus.RECEIVED.value, nullable=False
    )
    reply_to_message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id", ondelete="SET NULL")
    )


class AgentRun(_Common, Base):
    """One agent run for one inbound message: success, fallback or failure.

    ``tool_calls`` is a list of ``{name, input, ok, result, result_chars, latency_ms}``: ``result``
    is shortened and ``result_chars`` is the full result's length (absent in older rows).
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
    # AgentRunKind: an agent run, or one LLM call of syllabus ingestion.
    kind: Mapped[str] = mapped_column(String, server_default="agent", nullable=False)
    model: Mapped[str] = mapped_column(String, nullable=False)
    iterations: Mapped[int] = mapped_column(Integer, nullable=False)
    tool_calls: Mapped[list[dict[str, object]]] = mapped_column(
        JSONB, server_default=text("'[]'::jsonb"), nullable=False
    )
    # Every input token the model read, cached or not; the cache share is in the next two.
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, server_default="0", nullable=False)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, server_default="0", nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    error: Mapped[str | None] = mapped_column(String)


class AgentRunKind(StrEnum):
    """Stored as these plain strings."""

    AGENT = "agent"
    INGESTION = "ingestion"


class PendingActionStatus(StrEnum):
    """Stored as these plain strings. ``open`` -> ``executed`` | ``failed`` | ``cancelled`` |
    ``expired`` | ``superseded``; every other status is settled for good."""

    OPEN = "open"
    EXECUTED = "executed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    SUPERSEDED = "superseded"


class PendingAction(_Common, Base):
    """A proposed change waiting for the user's yes or no (a Pending Action).

    At most one is ``open`` per user (a partial unique index, migration 0005). ``payload`` is the
    action type's own data, validated when proposed; ``result`` is what executing it gave.
    """

    __tablename__ = "pending_actions"
    __table_args__ = (
        Index("ix_pending_actions_user_id_created_at", "user_id", "created_at"),
        Index(
            "uq_pending_actions_one_open_per_user",
            "user_id",
            unique=True,
            postgresql_where=text("status = 'open'"),
        ),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    action_type: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    # A PendingActionStatus value; a plain string column, so no migration.
    status: Mapped[str] = mapped_column(
        String, server_default=PendingActionStatus.OPEN.value, nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_by_message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id", ondelete="SET NULL")
    )
    executed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    result: Mapped[dict[str, object] | None] = mapped_column(JSONB)


class TermSource(StrEnum):
    """Where a Course's term dates came from, stored as these plain strings. A later source
    replaces the dates only when it ranks higher or equal: owner > syllabus > table."""

    TABLE = "table"
    SYLLABUS = "syllabus"
    OWNER = "owner"


class Course(_Common, Base):
    """One class taken in one term (a Course). Everything stored for it is Purged after the term
    (ADR 0001, ``app/purge.py``).

    ``term_start_date`` (first day of classes) and ``term_end_date`` (last day of finals) come
    from the Syllabus if it states them, else the UT term table, else the owner
    (``set_term_start``); null while unknown. ``term_source`` (a ``TermSource``) says where they
    came from: the owner's answer outranks a Syllabus, and a Syllabus outranks the table.
    """

    __tablename__ = "courses"
    __table_args__ = (Index("ix_courses_user_id_code", "user_id", "code"),)

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    code: Mapped[str] = mapped_column(String, nullable=False)  # e.g. "CS 429"
    name: Mapped[str | None] = mapped_column(String)
    term: Mapped[str | None] = mapped_column(String)  # e.g. "Fall 2026"
    instructor: Mapped[str | None] = mapped_column(String)
    term_start_date: Mapped[date | None] = mapped_column(Date)
    term_end_date: Mapped[date | None] = mapped_column(Date)
    term_source: Mapped[str | None] = mapped_column(String)  # a TermSource value
    # The day of its Purge once the owner said "keep"; null: Term end + 14 days (app/purge.py).
    purge_after: Mapped[date | None] = mapped_column(Date)
    # The last day (User Timezone) a reply carried this Course's Purge warning.
    purge_warned_on: Mapped[date | None] = mapped_column(Date)

    @property
    def term_dates(self) -> Term | None:
        """The Course's term dates, once its start is known."""
        if self.term_start_date is None:
            return None
        return Term(self.term_start_date, self.term_end_date)

    @classmethod
    def code_is(cls, code: str) -> ColumnElement[bool]:
        """The Courses whose code is ``code`` however it is spaced or cased: "CS429", "cs 429"
        and "CS 429" are one Course code."""
        spelled = "".join(code.split()).upper()
        return cls._code_spelled() == spelled

    @classmethod
    def code_named(cls, code: str) -> ColumnElement[bool]:
        """The Courses a person means by ``code``: ``code_is``, or the stored code without a
        section suffix after its number, since nobody types one. "M 340L" finds "M340L-CS" (and
        "M340L-ENG": the caller asks which when there are several); "CS" never finds "CS-429",
        whose hyphen comes before any number. Ingestion matches with ``code_is``, so two
        differently suffixed syllabi stay two Courses."""
        spelled = "".join(code.split()).upper()
        unsuffixed = func.regexp_replace(cls._code_spelled(), r"^(.*[0-9][A-Z]*)-[A-Z0-9]+$", r"\1")
        return or_(cls._code_spelled() == spelled, unsuffixed == spelled)

    @classmethod
    def _code_spelled(cls) -> ColumnElement[str]:
        """The stored code with no whitespace, in capitals."""
        return func.upper(func.regexp_replace(cls.code, r"\s", "", "g"))


class Document(_Common, Base):
    """One uploaded Syllabus. ``sha256`` is unique per user, so the same file is stored once."""

    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("user_id", "sha256", name="uq_documents_user_id_sha256"),)

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    course_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("courses.id", ondelete="CASCADE")
    )
    filename: Mapped[str | None] = mapped_column(String)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    detected_course: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)


class Chunk(_Common, Base):
    """A piece of a Syllabus for search: one section, or part of a long one (see
    ``app.ingestion.chunk``). ``course_id`` is its Syllabus's Course, null while the Syllabus
    waits for the answer to which Course it is for (so it is not searched yet). ``tsv`` is
    generated by Postgres from the section and content (``english`` configuration, GIN index);
    ``embedding`` is its Voyage vector (HNSW index), null when it could not be embedded."""

    __tablename__ = "chunks"
    __table_args__ = (
        Index("ix_chunks_user_id_course_id", "user_id", "course_id"),
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    course_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("courses.id", ondelete="CASCADE")
    )
    section: Mapped[str | None] = mapped_column(Text)  # the heading; null under no heading
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', coalesce(section, '') || ' ' || content)", persisted=True),
        nullable=False,
    )
    # The Voyage vector of "<course code> — <section>: <content>" (HNSW index, cosine); null
    # when embedding failed or no Voyage key is set, so the chunk is found by keyword only.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_COLUMN_DIM))


class DeadlineType(StrEnum):
    """Stored as these plain strings."""

    EXAM = "exam"
    ASSIGNMENT = "assignment"
    QUIZ = "quiz"
    PROJECT = "project"
    OTHER = "other"


class Deadline(_Common, Base):
    """A dated obligation for a Course (a Deadline), from a Syllabus or entered by the owner.

    ``due_at`` is null only while a relative date waits for the term start (``week_number`` and
    ``weekday``, 0 = Monday, kept until then, with any stated time in ``due_time``).
    ``due_end_time``: the stated end of an exam's span (its calendar event runs to it).
    ``time_assumed``: no time was stated, so it is
    11:59 PM in the User Timezone. ``needs_check`` Deadlines are listed under "Please check
    these" and left out of the calendar bulk-add.
    """

    __tablename__ = "deadlines"
    __table_args__ = (
        Index("ix_deadlines_user_id_due_at", "user_id", "due_at"),
        Index("ix_deadlines_course_id", "course_id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    course_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="SET NULL")
    )
    title: Mapped[str] = mapped_column(String, nullable=False)
    type: Mapped[str] = mapped_column(String, nullable=False)  # a DeadlineType value
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    time_assumed: Mapped[bool] = mapped_column(Boolean, server_default=false(), nullable=False)
    due_time: Mapped[time | None] = mapped_column(Time)
    due_end_time: Mapped[time | None] = mapped_column(Time)  # an exam's stated end, same day
    week_number: Mapped[int | None] = mapped_column(Integer)
    weekday: Mapped[int | None] = mapped_column(Integer)
    date_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_text: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    needs_check: Mapped[bool] = mapped_column(Boolean, server_default=false(), nullable=False)
    calendar_event_id: Mapped[str | None] = mapped_column(String)

    @property
    def relative_day(self) -> RelativeDay | None:
        """The week and weekday a Deadline given by week is due on; None for one given a date."""
        if self.week_number is None or self.weekday is None:
            return None
        return RelativeDay(self.week_number, self.weekday)

    @classmethod
    def awaiting_term_start(cls) -> ColumnElement[bool]:
        """The Deadlines given by week still undated, waiting for their Course's term start."""
        return and_(cls.due_at.is_(None), cls.week_number.is_not(None))


class GradingComponent(_Common, Base):
    """A weighted part of a Course's grade (a Grading Component). A Course's components, with
    its Grading Rules, are its one grading scheme, listed in ``position`` order. ``weight`` is a
    fraction (0.3 is 30%); the weights should sum to 1 and are flagged when they do not."""

    __tablename__ = "grading_components"
    __table_args__ = (
        UniqueConstraint("course_id", "name", name="uq_grading_components_course_id_name"),
        Index("ix_grading_components_user_id_course_id", "user_id", "course_id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    course_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    weight: Mapped[float] = mapped_column(Float, nullable=False)


class GradingRuleRow(_Common, Base):
    """A Grading Rule of a Course, in ``position`` order: ``kind`` is a primitive with its
    ``params`` (validated as ``app.grading.scheme.GradingRule``), or ``uncomputed`` with the
    verbatim sentence in ``source_text``."""

    __tablename__ = "grading_rules"
    __table_args__ = (Index("ix_grading_rules_user_id_course_id", "user_id", "course_id"),)

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    course_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    params: Mapped[dict[str, object]] = mapped_column(
        JSONB, server_default=text("'{}'::jsonb"), nullable=False
    )
    source_text: Mapped[str | None] = mapped_column(Text)


class GradingScaleLetter(_Common, Base):
    """One letter of a Course's Grading Scale, as the Syllabus writes it ("A-"), and the minimum
    percent for it."""

    __tablename__ = "grading_scale"
    __table_args__ = (
        UniqueConstraint("course_id", "letter", name="uq_grading_scale_course_id_letter"),
        Index("ix_grading_scale_user_id_course_id", "user_id", "course_id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    course_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False
    )
    letter: Mapped[str] = mapped_column(String, nullable=False)
    min_percent: Mapped[float] = mapped_column(Float, nullable=False)


class GradeRow(_Common, Base):
    """A Grade the owner reported for a Grading Component: ``score`` out of ``max_score``,
    named by ``label`` ("Quiz 3"). Reporting the same label again corrects it. A Grade goes
    with its component."""

    __tablename__ = "grades"
    __table_args__ = (
        UniqueConstraint("component_id", "label", name="uq_grades_component_id_label"),
        Index("ix_grades_user_id_course_id", "user_id", "course_id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    course_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False
    )
    component_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("grading_components.id", ondelete="CASCADE"), nullable=False
    )
    label: Mapped[str] = mapped_column(String, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    max_score: Mapped[float] = mapped_column(Float, nullable=False)

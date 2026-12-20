"""Syllabus intake: the owner's PDF to a Course and a Syllabus, and the reply to send.

A deterministic pipeline, not an agent run. It runs inside the message job (under the per-user
lock) and writes its own reply: download, size and page caps, duplicate check, read and clean the
text and split it into chunks for search (``chunk_syllabus``), one course-detection call, the
chunks' embeddings (``embed_chunks``; on failure they are stored for keyword search only), then the
Deadlines and grading-scheme extraction and one transaction that stores the Course, the Syllabus
with its chunks, its Deadlines and its grading scheme (see ``finish_ingestion``). The reply ends
with one yes-or-no question: an ``add_deadlines_to_calendar`` Pending Action for the confident
Deadlines. Anything unreadable, a repeat or a non-syllabus gets a short reply and stores
nothing. Every query is scoped by ``user_id``.
"""

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime

import anthropic
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.pending_actions import propose_new_deadlines
from app.db.models import Chunk, Course, Deadline, Document, GoogleCredential
from app.grading.store import adopt_syllabus_scheme
from app.ingestion.chunk import ChunkText, chunk_syllabus
from app.ingestion.deadlines import (
    adopt_syllabus_term,
    read_deadlines,
    redate_deadlines,
    store_deadlines,
    user_timezone,
)
from app.ingestion.detect import DetectedCourse, DetectionFailed, detect_course
from app.ingestion.embed import embed_chunks
from app.ingestion.forced_call import IngestionLLM
from app.ingestion.pdf import MAX_PAGES, Unreadable, UnreadablePdf, read_syllabus
from app.integrations.voyage import VoyageClient
from app.integrations.whatsapp_client import MediaDownloadError, WhatsAppClient

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 10 * 1024 * 1024

ALREADY_HAVE_REPLY = "Already have this one."
NOT_A_SYLLABUS_REPLY = "This doesn't look like a syllabus."
DOWNLOAD_FAILED_REPLY = "I couldn't download that file. Please send it again."
TRY_AGAIN_REPLY = "I couldn't read that file just now. Please try again in a minute."
UNREADABLE_REPLIES = {
    Unreadable.NOT_A_PDF: "That file isn't a PDF I can read. Please send the syllabus as a PDF.",
    Unreadable.ENCRYPTED: (
        "That PDF is password-protected, so I can't read it. Please send an unlocked copy."
    ),
    Unreadable.TOO_LONG: f"That PDF is too long (the limit is {MAX_PAGES} pages).",
    Unreadable.NO_TEXT: (
        "That PDF has no readable text (it looks scanned). Please send a text version."
    ),
}
TOO_LARGE_REPLY = f"That PDF is too large (the limit is {MAX_PDF_BYTES // (1024 * 1024)} MB)."

# A chunk to store, with its embedding (None when it could not be embedded).
type StoredChunk = tuple[ChunkText, list[float] | None]


async def ingest_syllabus(
    *,
    sessions: async_sessionmaker[AsyncSession],
    whatsapp: WhatsAppClient,
    llm: anthropic.AsyncAnthropic,
    voyage: VoyageClient | None,
    model: str,
    user_id: uuid.UUID,
    inbound_message_id: uuid.UUID,
    media_id: str | None,
    filename: str | None,
    now: datetime,
) -> str:
    """Ingest the PDF the owner sent at ``now`` (aware); the reply to send."""
    if media_id is None:
        return DOWNLOAD_FAILED_REPLY
    try:
        data = await whatsapp.download_media(media_id, max_bytes=MAX_PDF_BYTES)
    except MediaDownloadError as exc:
        logger.error("syllabus download failed", extra={"error": str(exc)})
        return DOWNLOAD_FAILED_REPLY
    if data is None:
        return TOO_LARGE_REPLY

    sha256 = hashlib.sha256(data).hexdigest()
    if await _already_have(sessions, user_id, sha256):
        return ALREADY_HAVE_REPLY

    try:
        # Parsing is CPU work: keep it off the loop so the lock keeps being renewed.
        pages = await asyncio.to_thread(read_syllabus, data)
    except UnreadablePdf as exc:
        return UNREADABLE_REPLIES[exc.reason]

    raw_text = "\f".join(page.text for page in pages)
    chunks = chunk_syllabus(pages)
    ingestion = IngestionLLM(
        client=llm, model=model, sessions=sessions, message_id=inbound_message_id
    )
    try:
        detected = await detect_course(llm=ingestion, user_id=user_id, text=raw_text)
    except DetectionFailed:
        return TRY_AGAIN_REPLY
    if detected.code is None:
        return NOT_A_SYLLABUS_REPLY
    # Embedded here, with no transaction open: this covers a Syllabus waiting for its Course too
    # (its code is the matched Course's).
    embeddings = await embed_chunks(voyage, user_id, detected.code, chunks)
    stored_chunks = list(zip(chunks, embeddings, strict=True))

    document = Document(
        user_id=user_id,
        filename=filename,
        sha256=sha256,
        page_count=len(pages),
        raw_text=raw_text,
        detected_course=detected.model_dump(),
    )
    try:
        return await _store(ingestion, user_id, detected, document, stored_chunks, now)
    except IntegrityError:
        return ALREADY_HAVE_REPLY  # the same file was stored since the check above


async def new_course(session: AsyncSession, user_id: uuid.UUID, detected: DetectedCourse) -> Course:
    """A new Course for what was detected in a Syllabus, added and flushed (so it has its id)."""
    if detected.code is None:
        raise ValueError("a Course needs a code")
    course = Course(
        user_id=user_id,
        code=detected.code,
        name=detected.name,
        term=detected.term,
        instructor=detected.instructor,
    )
    session.add(course)
    await session.flush()
    return course


def course_label(course: Course) -> str:
    """A Course as the owner sees it: "CS 429 (Fall 2026)", or just the code with no term."""
    return f"{course.code} ({course.term})" if course.term else course.code


type Attach = Callable[[AsyncSession], Awaitable[tuple[Document, Course]]]


@dataclass(frozen=True)
class Ingested:
    """A Syllabus ingested with its Course: the reply that reports it, and the ids of the
    Deadlines it added (not those the Course already had), for the calendar proposal."""

    reply: str
    new_deadline_ids: list[uuid.UUID]


async def finish_ingestion(
    *,
    llm: IngestionLLM,
    user_id: uuid.UUID,
    raw_text: str,
    attach: Attach,
    now: datetime,
    term_dating: bool = True,
) -> Ingested:
    """Finish ingesting a Syllabus as it gets its Course; the reply that reports it and the
    Deadlines it added.

    The one place ingestion continues once a Syllabus has its Course, whether the Course is
    created with it or the owner picked it with ``assign_syllabus_course``. The Deadlines are
    read first, with no transaction open (the model call is slow); then one transaction runs
    ``attach`` (which stores or attaches the Syllabus and its Course and returns them) and
    stores the Deadlines and the grading scheme (``adopt_syllabus_scheme``: only if the Course
    has none), so all of it is stored together or not at all. The reply reads the scheme back
    in plain English after the Deadlines' count. Last, if the owner has
    linked Google, the confident new Deadlines are proposed for the calendar
    (``propose_new_deadlines``, as proposed by the message ``llm`` answers), and the reply ends
    with that question.
    """
    extraction = await read_deadlines(llm, user_id, raw_text, term_dating=term_dating)
    async with llm.sessions() as session, session.begin():
        document, course = await attach(session)
        await session.execute(
            update(Chunk)
            .where(Chunk.user_id == user_id, Chunk.document_id == document.id)
            .values(course_id=course.id)
        )
        if term_dating and adopt_syllabus_term(course, extraction):
            await redate_deadlines(session, user_id, course)
        stored = await store_deadlines(
            session, extraction, user_id=user_id, course=course, document=document
        )
        grading = (
            await adopt_syllabus_scheme(
                session,
                user_id,
                course.id,
                extraction.grading_components,
                extraction.grading_rules,
                extraction.grading_scale,
            )
            if extraction is not None
            else []
        )
        label = course_label(course)
        new_deadline_ids = [d.id for d in stored.new]
    # The count first, then the grading scheme, then what to check and any question.
    summary = "\n".join([*stored.lines[:1], *grading, *stored.lines[1:]])
    reply = f"Got the {label} syllabus. {summary}"
    question = await _propose_calendar(llm, user_id, stored.new, now)
    if question is not None:
        reply = f"{reply}\n\n{question}"
    logger.info(
        "syllabus stored",
        extra={
            "user_id": str(user_id),
            "course_id": str(course.id),
            "document_id": str(document.id),
            "pages": document.page_count,
        },
    )
    return Ingested(reply, new_deadline_ids)


async def _propose_calendar(
    llm: IngestionLLM, user_id: uuid.UUID, deadlines: list[Deadline], now: datetime
) -> str | None:
    """Propose the confident ones of ``deadlines`` for the calendar; the question, or None (none
    to propose, or no Google Calendar linked to put them on)."""
    async with llm.sessions() as session:
        linked = (
            await session.execute(
                select(GoogleCredential.id).where(GoogleCredential.user_id == user_id)
            )
        ).first() is not None
        if not linked:
            return None
        return await propose_new_deadlines(
            session,
            user_id=user_id,
            tz=await user_timezone(session, user_id),
            now=now,
            message_id=llm.message_id,
            deadlines=deadlines,
        )


async def _already_have(
    sessions: async_sessionmaker[AsyncSession], user_id: uuid.UUID, sha256: str
) -> bool:
    async with sessions() as session:
        return (
            await session.execute(
                select(Document.id).where(Document.user_id == user_id, Document.sha256 == sha256)
            )
        ).first() is not None


async def _store(
    llm: IngestionLLM,
    user_id: uuid.UUID,
    detected: DetectedCourse,
    document: Document,
    chunks: list[StoredChunk],
    now: datetime,
) -> str:
    """Store the Syllabus with its chunks, and its Course when it is a new one; the reply to
    send.

    A Syllabus whose code and term match a Course the owner already has is stored with no Course,
    and the reply asks which it is for; ``assign_syllabus_course`` finishes it once they answer.
    Anything else creates its Course without asking, through ``finish_ingestion``. The match is
    checked before the write: the per-user lock keeps another message from adding a Course
    in between.
    """
    async with llm.sessions() as session:
        matches = await matching_courses(session, user_id, detected)
    if matches:
        async with llm.sessions() as session, session.begin():
            await _add_with_chunks(session, document, chunks)
        logger.info(
            "syllabus awaiting its course",
            extra={"user_id": str(user_id), "document_id": str(document.id)},
        )
        return f"Is this for {course_label(matches[0])}, or a new course?"

    async def attach(session: AsyncSession) -> tuple[Document, Course]:
        course = await new_course(session, user_id, detected)
        document.course_id = course.id
        await _add_with_chunks(session, document, chunks)
        return document, course

    ingested = await finish_ingestion(
        llm=llm, user_id=user_id, raw_text=document.raw_text, attach=attach, now=now
    )
    return ingested.reply


async def _add_with_chunks(
    session: AsyncSession, document: Document, chunks: list[StoredChunk]
) -> None:
    """Add the Syllabus and its chunks (with no Course yet; ``finish_ingestion`` gives them the
    Syllabus's), flushed."""
    session.add(document)
    await session.flush()
    session.add_all(
        Chunk(
            user_id=document.user_id,
            document_id=document.id,
            section=c.section,
            page_start=c.page_start,
            content=c.content,
            embedding=embedding,
        )
        for c, embedding in chunks
    )
    await session.flush()


async def matching_courses(
    session: AsyncSession, user_id: uuid.UUID, detected: DetectedCourse
) -> list[Course]:
    """The owner's Courses with the detected code (however spaced or cased) and term, oldest
    first."""
    if detected.code is None:
        return []
    term = (
        func.lower(Course.term) == detected.term.lower() if detected.term else Course.term.is_(None)
    )
    return list(
        (
            await session.execute(
                select(Course)
                .where(Course.user_id == user_id, Course.code_is(detected.code), term)
                .order_by(Course.created_at)
            )
        ).scalars()
    )

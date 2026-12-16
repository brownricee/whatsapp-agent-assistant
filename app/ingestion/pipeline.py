"""Syllabus intake: the owner's PDF to a Course and a Syllabus, and the reply to send.

A deterministic pipeline, not an agent run. It runs inside the message job (under the per-user
lock) and writes its own reply: download, size and page caps, duplicate check, read and clean the
text, one course-detection call, then store the Course and the Syllabus in one transaction.
Anything unreadable, a repeat or a non-syllabus gets a short reply and stores nothing. Every query
is scoped by ``user_id``.
"""

import asyncio
import hashlib
import logging
import uuid

import anthropic
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Course, Document
from app.ingestion.deadlines import extract_deadlines
from app.ingestion.detect import DetectedCourse, DetectionFailed, detect_course
from app.ingestion.forced_call import IngestionLLM
from app.ingestion.pdf import MAX_PAGES, Page, Unreadable, UnreadablePdf, read_syllabus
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


async def ingest_syllabus(
    *,
    sessions: async_sessionmaker[AsyncSession],
    whatsapp: WhatsAppClient,
    llm: anthropic.AsyncAnthropic,
    model: str,
    user_id: uuid.UUID,
    inbound_message_id: uuid.UUID,
    media_id: str | None,
    filename: str | None,
) -> str:
    """Ingest the PDF the owner sent; the reply to send."""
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
    try:
        detected = await detect_course(
            llm=llm,
            model=model,
            sessions=sessions,
            user_id=user_id,
            message_id=inbound_message_id,
            text=raw_text,
        )
    except DetectionFailed:
        return TRY_AGAIN_REPLY
    if detected.code is None:
        return NOT_A_SYLLABUS_REPLY

    try:
        return await _store(
            sessions,
            user_id,
            detected,
            filename,
            sha256,
            pages,
            raw_text,
            IngestionLLM(client=llm, model=model, sessions=sessions, message_id=inbound_message_id),
        )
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


async def finish_ingestion(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    document: Document,
    course: Course,
    llm: IngestionLLM,
) -> str:
    """Finish ingesting a Syllabus now attached to ``course``; the reply that reports it.

    The one place ingestion continues once a Syllabus has its Course, whether the Course was
    created with it or the owner picked it with ``assign_syllabus_course``. It runs inside the
    caller's transaction; the caller commits.
    """
    logger.info(
        "syllabus stored",
        extra={
            "user_id": str(user_id),
            "course_id": str(course.id),
            "document_id": str(document.id),
            "pages": document.page_count,
        },
    )
    found = await extract_deadlines(
        session, llm=llm, user_id=user_id, course=course, document=document
    )
    return f"Got the {course_label(course)} syllabus. {found}"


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
    sessions: async_sessionmaker[AsyncSession],
    user_id: uuid.UUID,
    detected: DetectedCourse,
    filename: str | None,
    sha256: str,
    pages: list[Page],
    raw_text: str,
    llm: IngestionLLM,
) -> str:
    """Store the Syllabus, and its Course when it is a new one; the reply to send.

    A Syllabus whose code and term match a Course the owner already has is stored with no Course,
    and the reply asks which it is for; ``assign_syllabus_course`` finishes it once they answer.
    Anything else creates its Course without asking. All of it is stored together or not at all.
    """
    async with sessions() as session, session.begin():
        document = Document(
            user_id=user_id,
            filename=filename,
            sha256=sha256,
            page_count=len(pages),
            raw_text=raw_text,
            detected_course=detected.model_dump(),
        )
        session.add(document)
        matches = await matching_courses(session, user_id, detected)
        if matches:
            await session.flush()
            logger.info(
                "syllabus awaiting its course",
                extra={"user_id": str(user_id), "document_id": str(document.id)},
            )
            return f"Is this for {course_label(matches[0])}, or a new course?"
        course = await new_course(session, user_id, detected)
        document.course_id = course.id
        await session.flush()
        return await finish_ingestion(
            session, user_id=user_id, document=document, course=course, llm=llm
        )


async def matching_courses(
    session: AsyncSession, user_id: uuid.UUID, detected: DetectedCourse
) -> list[Course]:
    """The owner's Courses with the detected code and term, oldest first."""
    term = (
        func.lower(Course.term) == detected.term.lower() if detected.term else Course.term.is_(None)
    )
    return list(
        (
            await session.execute(
                select(Course)
                .where(Course.user_id == user_id, Course.code == detected.code, term)
                .order_by(Course.created_at)
            )
        ).scalars()
    )

"""The Purge (ADR 0001): deleting everything stored for a Course once its term is over.

A Course is due for Purge on its ``purge_after`` date when set (the owner said "keep"), else on
its Term end + ``PURGE_GRACE``. A missing Term end falls back to the UT term table's end for the
Course's term; a Course with no Term end from either source is never due. "Today" is the day in
the owner's User Timezone.

A Purge deletes the ``courses`` row; the database's ``ON DELETE CASCADE`` removes its Syllabi,
chunks, Deadlines, Grading Components, Grading Rules, Grading Scale and Grades. No calendar call
is made: the owner's Calendar Events stay.

``purge_due_courses`` runs from the worker's daily cron. It scans every user's Courses (a
maintenance scan, like the stranded sweep) and, for each user with due Courses, takes that
user's per-user lock so a Purge never races a Syllabus being written into the Course. A held
lock skips the user for the day; the next run catches up. Inside the lock the user's Courses are
read again, so a "keep" that got in first is respected, and every delete is scoped to that user.

The Purge warning: while a Course is in its warning window (after its Term end, on or before its
Purge date), the owner's agent replies carry ``warning_line`` for it, at most once a day (User
Timezone, tracked by ``purge_warned_on``). It is best effort: the Purge never waits for it.
"""

import logging
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from arq.connections import ArqRedis
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.event_text import day_label
from app.core.ut_terms import ut_term
from app.db.models import Course, User
from app.ingestion.pipeline import course_label
from app.user_calendar import zone_or_default
from app.user_lock import UserLock

logger = logging.getLogger(__name__)

PURGE_GRACE = timedelta(days=14)
KEEP_FOR = timedelta(days=30)  # how far past the day of a "keep" its Purge date moves


def term_end(course: Course) -> date | None:
    """The Course's Term end: its stored one, else the UT term table's for its term."""
    if course.term_end_date is not None:
        return course.term_end_date
    table = ut_term(course.term)
    return table.end if table is not None else None


def purge_date(course: Course) -> date | None:
    """The day the Course is Purged on, or None when it never is (no Term end anywhere)."""
    if course.purge_after is not None:
        return course.purge_after
    end = term_end(course)
    return end + PURGE_GRACE if end is not None else None


def is_due(course: Course, today: date) -> bool:
    """Whether the Course is Purged on a run on ``today`` (its date has come)."""
    when = purge_date(course)
    return when is not None and when <= today


def has_ended(course: Course, today: date) -> bool:
    """Whether the Course has ended by ``today``: its Term end has passed (the Term end day itself
    is still running). A Course with no Term end anywhere never ends."""
    end = term_end(course)
    return end is not None and end < today


def in_warning_window(course: Course, today: date) -> bool:
    """Whether a reply on ``today`` warns about the Course: it has ended, and ``today`` is on or
    before its Purge date."""
    purge_on = purge_date(course)
    return has_ended(course, today) and purge_on is not None and today <= purge_on


def warning_line(course: Course, purge_on: date) -> str:
    """The fixed line a reply carries for a Course in its warning window, Purged on
    ``purge_on``."""
    return (
        f"{course_label(course)} will be deleted on {day_label(purge_on)}. "
        f"Say 'keep {course.code}' to keep it {KEEP_FOR.days} more days."
    )


@dataclass(frozen=True)
class PurgeWarnings:
    """The warning lines for one reply, and what to record once it is sent."""

    user_id: uuid.UUID
    today: date  # in the User Timezone
    course_ids: list[uuid.UUID] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


async def purge_warnings(
    sessions: async_sessionmaker[AsyncSession], user_id: uuid.UUID, now: datetime
) -> PurgeWarnings:
    """The user's Courses in their warning window on today (User Timezone) not yet warned about
    today, ordered by Purge date then label."""
    async with sessions() as session:
        timezone = (
            await session.execute(select(User.timezone).where(User.id == user_id))
        ).scalar_one()
        today = now.astimezone(zone_or_default(timezone)).date()
        courses = (await session.execute(select(Course).where(Course.user_id == user_id))).scalars()
        in_window = sorted(
            (
                (purge_on, course)
                for course in courses
                if in_warning_window(course, today)
                and course.purge_warned_on != today
                and (purge_on := purge_date(course)) is not None
            ),
            key=lambda pair: (pair[0], course_label(pair[1])),
        )
    return PurgeWarnings(
        user_id,
        today,
        [course.id for _, course in in_window],
        [warning_line(course, purge_on) for purge_on, course in in_window],
    )


async def mark_warned(session: AsyncSession, warnings: PurgeWarnings | None) -> None:
    """Record that a reply carried these warnings today, so no other reply today repeats them.
    ``None`` (a reply with no warning check, such as a fixed reply) records nothing."""
    if warnings is not None and warnings.course_ids:
        await session.execute(
            update(Course)
            .where(Course.user_id == warnings.user_id, Course.id.in_(warnings.course_ids))
            .values(purge_warned_on=warnings.today)
        )


@dataclass
class PurgeRun:
    purged: int = 0  # Courses deleted
    skipped_users: list[uuid.UUID] = field(default_factory=list)  # their lock was held


async def purge_due_courses(
    sessions: async_sessionmaker[AsyncSession],
    redis: ArqRedis,
    now: datetime,
    lock_ttl_seconds: float,
) -> PurgeRun:
    """Purge every due Course of every user, one user at a time under their per-user lock."""
    run = PurgeRun()
    async with sessions() as session:
        rows = (
            await session.execute(
                select(Course, User.timezone).join(User, User.id == Course.user_id)
            )
        ).all()
    due_users: dict[uuid.UUID, ZoneInfo] = {}
    for course, timezone in rows:
        tz = zone_or_default(timezone)
        if is_due(course, now.astimezone(tz).date()):
            due_users[course.user_id] = tz
    for user_id, tz in due_users.items():
        lock = UserLock(redis, user_id, ttl_seconds=lock_ttl_seconds)
        if not await lock.acquire():
            logger.info("purge skipped: user is busy", extra={"user_id": str(user_id)})
            run.skipped_users.append(user_id)
            continue
        try:
            run.purged += await _purge_user(sessions, user_id, now.astimezone(tz).date())
        finally:
            await lock.release()
    if run.purged or run.skipped_users:
        logger.info(
            "purged due courses",
            extra={"count": run.purged, "skipped_users": len(run.skipped_users)},
        )
    return run


async def _purge_user(
    sessions: async_sessionmaker[AsyncSession], user_id: uuid.UUID, today: date
) -> int:
    """Delete the user's Courses due on ``today``, read afresh; how many were deleted."""
    async with sessions() as session:
        courses = (await session.execute(select(Course).where(Course.user_id == user_id))).scalars()
        due = [course.id for course in courses if is_due(course, today)]
        if due:
            await session.execute(
                delete(Course).where(Course.user_id == user_id, Course.id.in_(due))
            )
            await session.commit()
    return len(due)

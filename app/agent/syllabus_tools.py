"""Answers to the questions syllabus ingestion asks: which Course a Syllabus is for, and when
its term starts.

A Syllabus whose code and term match a Course the owner already has is stored with no Course,
and ingestion asks "Is this for CS 429 (Fall 2026), or a new course?". The system prompt lists
every such Syllabus with the Courses it could belong to; ``assign_syllabus_course`` takes the
owner's answer, attaches the Syllabus and finishes its ingestion.

A Course with no known term start keeps its Deadlines given by week undated, and ingestion asks
"When does the term start for CS 429?". The system prompt lists those Courses;
``set_term_start`` takes the answer and dates them.
"""

import uuid
from datetime import date
from typing import Any

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.event_text import day_label
from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import Course, Deadline, Document, TermSource
from app.ingestion.deadlines import due_label, redate_deadlines
from app.ingestion.detect import DetectedCourse
from app.ingestion.pipeline import (
    course_label,
    finish_ingestion,
    matching_courses,
    new_course,
)


async def awaiting_syllabi(session: AsyncSession, user_id: uuid.UUID) -> list[dict[str, Any]]:
    """The owner's Syllabi waiting for the Course question's answer, oldest first, each with the
    Courses whose code and term match it, as the system prompt shows them."""
    documents = (
        await session.execute(
            select(Document)
            .where(Document.user_id == user_id, Document.course_id.is_(None))
            .order_by(Document.created_at)
        )
    ).scalars()
    waiting = []
    for document in documents:
        detected = DetectedCourse.model_validate(document.detected_course)
        matches = await matching_courses(session, user_id, detected)
        waiting.append(
            {
                "document_id": str(document.id),
                "filename": document.filename,
                "courses": [{"id": str(c.id), "label": course_label(c)} for c in matches],
            }
        )
    return waiting


class AssignSyllabusCourseInput(BaseModel):
    document_id: str = Field(description="The id of the Syllabus waiting for the answer.")
    course_id: str | None = Field(
        default=None,
        description="The id of the existing Course it is for. Leave out for a new Course.",
    )
    new_course: bool = Field(
        default=False,
        description="True when the user says it is a new course; then leave out course_id.",
    )

    @model_validator(mode="after")
    def _one_answer(self) -> "AssignSyllabusCourseInput":
        if (self.course_id is None) == (not self.new_course):
            raise ValueError("give either course_id or new_course true, not both or neither")
        return self


def _uuid(value: str, what: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError:
        raise ToolError(f"That is not a {what} id. Use one from the system prompt.") from None


async def _course_id(ctx: ToolContext, course_id: uuid.UUID) -> uuid.UUID | None:
    return (
        await ctx.session.execute(
            select(Course.id).where(Course.id == course_id, Course.user_id == ctx.user_id)
        )
    ).scalar_one_or_none()


async def assign_syllabus_course(
    ctx: ToolContext, args: AssignSyllabusCourseInput
) -> dict[str, Any]:
    document = (
        await ctx.session.execute(
            select(Document).where(
                Document.id == _uuid(args.document_id, "syllabus"),
                Document.user_id == ctx.user_id,
            )
        )
    ).scalar_one_or_none()
    if document is None:
        raise ToolError("There is no such syllabus. Nothing was changed.")
    if ctx.ingestion is None:
        raise ToolError("Syllabus reading is unavailable right now. Nothing was changed.")
    if document.course_id is not None:
        raise ToolError(
            "That syllabus already belongs to a course; it is not waiting for an answer. "
            "Nothing was changed."
        )
    course_id = None
    if args.course_id is not None:
        course_id = await _course_id(ctx, _uuid(args.course_id, "course"))
        if course_id is None:
            raise ToolError("There is no such course. Nothing was changed.")
    # End the run's open transaction, so none is held while the model reads the Syllabus.
    await ctx.session.commit()
    chosen: list[Course] = []

    async def attach(session: AsyncSession) -> tuple[Document, Course]:
        waiting = await session.get_one(Document, document.id)
        if course_id is None:
            detected = DetectedCourse.model_validate(waiting.detected_course)
            course = await new_course(session, ctx.user_id, detected)
        else:
            course = await session.get_one(Course, course_id)
        waiting.course_id = course.id
        await session.flush()
        chosen.append(course)
        return waiting, course

    ingested = await finish_ingestion(
        llm=ctx.ingestion,
        user_id=ctx.user_id,
        raw_text=document.raw_text,
        attach=attach,
        now=ctx.now,
    )
    return {
        "assigned": True,
        "course": course_label(chosen[0]),
        "new_course": args.new_course,
        "outcome": ingested.reply,
        # Only the Deadlines this Syllabus added; those the Course already had are left out.
        "new_deadline_ids": [str(i) for i in ingested.new_deadline_ids],
    }


ASSIGN_SYLLABUS_COURSE = Tool(
    name="assign_syllabus_course",
    description=(
        "Attach a Syllabus waiting for the user's answer to \"Is this for <course>, or a new "
        'course?" and finish reading it. Pass course_id for "same course" (an existing '
        'Course from the system prompt), or new_course true for "a new one". Tell the user '
        "the outcome."
    ),
    input_model=AssignSyllabusCourseInput,
    handler=assign_syllabus_course,
    changes_state=True,
)


async def awaiting_term_start(session: AsyncSession, user_id: uuid.UUID) -> list[dict[str, Any]]:
    """The owner's Courses with Deadlines given by week still waiting for the term start, oldest
    first, as the system prompt shows them."""
    rows = (
        await session.execute(
            select(Course, func.count(Deadline.id))
            .join(Deadline, Deadline.course_id == Course.id)
            .where(
                Course.user_id == user_id,
                Deadline.user_id == user_id,
                Deadline.awaiting_term_start(),
            )
            .group_by(Course.id)
            .order_by(Course.created_at)
        )
    ).all()
    return [{"course": course_label(course), "undated": count} for course, count in rows]


class SetTermStartInput(BaseModel):
    course_code: str = Field(description="The course code, e.g. 'CS 429'.")
    term: str | None = Field(
        default=None,
        description="The course's term, e.g. 'Fall 2026', to say which course when the user "
        "has several with that code.",
    )
    term_start_date: date = Field(
        description="The term's first day of classes as the user gave it, YYYY-MM-DD."
    )
    term_end_date: date | None = Field(
        default=None,
        description="The term's last day (of finals), YYYY-MM-DD, only if the user gave it.",
    )

    @model_validator(mode="after")
    def _end_after_start(self) -> "SetTermStartInput":
        if self.term_end_date is not None and self.term_end_date < self.term_start_date:
            raise ValueError("term_end_date must not be before term_start_date")
        return self


async def _course_for_term_start(ctx: ToolContext, code: str, term: str | None) -> Course:
    """The owner's one Course with ``code`` (and ``term``, if given) that is waiting for its term
    start, else their one Course with them; several is a question for the owner."""
    waiting = (
        select(Deadline.id)
        .where(Deadline.course_id == Course.id, Deadline.awaiting_term_start())
        .exists()
    )
    rows = (
        await ctx.session.execute(
            select(Course, waiting)
            .where(Course.user_id == ctx.user_id, Course.code_named(code))
            .order_by(Course.created_at)
        )
    ).all()
    if term is not None:
        rows = [row for row in rows if _same_term(row[0].term, term)]
    if not rows:
        named = f"{code} ({term})" if term else code
        raise ToolError(f"There is no course {named}. Nothing was changed.")
    candidates = [course for course, is_waiting in rows if is_waiting] or [c for c, _ in rows]
    if len(candidates) > 1:
        labels = ", ".join(course_label(c) for c in candidates)
        raise ToolError(
            f"The user has several {code} courses: {labels}. Ask which one they mean and pass "
            "its term. Nothing was changed."
        )
    return candidates[0]


def _same_term(stored: str | None, given: str) -> bool:
    return stored is not None and stored.lower().split() == given.lower().split()


async def set_term_start(ctx: ToolContext, args: SetTermStartInput) -> dict[str, Any]:
    course = await _course_for_term_start(ctx, args.course_code, args.term)
    end = args.term_end_date or course.term_end_date
    if end is not None and args.term_start_date > end:
        raise ToolError(
            f"That start is after the term ends ({day_label(end)}) for {course_label(course)}. "
            "Check the date with the user, or pass the term's new last day too. "
            "Nothing was changed."
        )
    course.term_start_date = args.term_start_date
    course.term_source = TermSource.OWNER
    if args.term_end_date is not None:
        course.term_end_date = args.term_end_date
    deadlines = await redate_deadlines(ctx.session, ctx.user_id, course)
    return {
        "course": course_label(course),
        "term_start": day_label(args.term_start_date),
        "term_end": day_label(course.term_end_date) if course.term_end_date else None,
        "count": len(deadlines),
        "deadlines": [
            {
                "id": str(d.id),
                "title": d.title,
                "due": due_label(d, ctx.tz),
                "time_assumed": d.time_assumed,
                "needs_check": d.needs_check,
            }
            for d in deadlines
        ],
    }


SET_TERM_START = Tool(
    name="set_term_start",
    description=(
        'Answer "When does the term start for <course>?": store the Course\'s first day of '
        "classes (and last day, if the user gave it) and date its Deadlines given by week "
        '("Week 6, Thursday"). Give the dates as YYYY-MM-DD, taking the year from the Course\'s '
        "term, and the term too when the user has several courses with that code. Tell the "
        "user the dated Deadlines, marking those that need checking."
    ),
    input_model=SetTermStartInput,
    handler=set_term_start,
    changes_state=True,
)

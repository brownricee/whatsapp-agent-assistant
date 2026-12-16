"""Answers to the questions syllabus ingestion asks: which Course a Syllabus is for.

A Syllabus whose code and term match a Course the owner already has is stored with no Course,
and ingestion asks "Is this for CS 429 (Fall 2026), or a new course?". The system prompt lists
every such Syllabus with the Courses it could belong to; ``assign_syllabus_course`` takes the
owner's answer, attaches the Syllabus and finishes its ingestion.
"""

import uuid
from typing import Any

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import Course, Document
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
        llm=ctx.ingestion, user_id=ctx.user_id, raw_text=document.raw_text, attach=attach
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
)

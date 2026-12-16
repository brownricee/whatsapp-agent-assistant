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
    if args.course_id is not None:
        course = (
            await ctx.session.execute(
                select(Course).where(
                    Course.id == _uuid(args.course_id, "course"), Course.user_id == ctx.user_id
                )
            )
        ).scalar_one_or_none()
        if course is None:
            raise ToolError("There is no such course. Nothing was changed.")
    else:
        detected = DetectedCourse.model_validate(document.detected_course)
        course = await new_course(ctx.session, ctx.user_id, detected)
    document.course_id = course.id
    await ctx.session.flush()
    outcome = await finish_ingestion(
        ctx.session, user_id=ctx.user_id, document=document, course=course, llm=ctx.ingestion
    )
    await ctx.session.commit()
    return {
        "assigned": True,
        "course": course_label(course),
        "new_course": args.new_course,
        "outcome": outcome,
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

"""Keeping a Course past its Purge date (ADR 0001, as amended).

``keep_course`` answers "keep CS 429": every Course with that code whose Term end has passed is
given a Purge date 30 days from today in the User Timezone. Saying it again later moves the date
again, from that day.
"""

from typing import Any

from pydantic import BaseModel, Field

from app.agent.deadline_tools import courses_with_code
from app.agent.event_text import day_label
from app.agent.tools import Tool, ToolContext
from app.ingestion.pipeline import course_label
from app.purge import KEEP_FOR, has_ended, term_end


class KeepCourseInput(BaseModel):
    course_code: str = Field(description="The course code, e.g. 'CS 429'.")


async def keep_course(ctx: ToolContext, args: KeepCourseInput) -> dict[str, Any]:
    today = ctx.now.date()
    with_code = await courses_with_code(ctx, args.course_code)
    courses = [c for c in with_code if has_ended(c, today)]
    if not courses:
        if any(term_end(c) is not None for c in with_code):
            reason = "its term hasn't ended"
        else:
            reason = "it has no term end date, so it is never deleted"
        return {
            "kept": [],
            "message": f"{with_code[0].code} isn't due for deletion: {reason}. "
            "Nothing was changed.",
        }
    deleted_on = today + KEEP_FOR
    for course in courses:
        course.purge_after = deleted_on
    await ctx.session.commit()
    return {
        "kept": [
            {"course": course_label(course), "deleted_on": day_label(deleted_on)}
            for course in courses
        ]
    }


KEEP_COURSE = Tool(
    name="keep_course",
    description=(
        'When the user says to keep a course ("keep CS 429"), delays its deletion: every course '
        f"with that code whose term has ended is kept {KEEP_FOR.days} more days from today. Tell "
        "the user each new deletion date as it reads."
    ),
    input_model=KeepCourseInput,
    handler=keep_course,
    changes_state=True,
)

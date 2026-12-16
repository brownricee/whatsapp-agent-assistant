"""``get_deadlines``: "what's due this week?" answered from the stored Deadlines."""

from datetime import timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.agent.calendar_tools import resolve_span
from app.agent.event_text import clock_label, day_label, describe_range
from app.agent.tools import Tool, ToolContext
from app.core.dates import DateRange, add_duration
from app.db.models import Course, Deadline

DEFAULT_DAYS = 90
NOTHING_DUE = "Nothing due in this range."


class GetDeadlinesInput(BaseModel):
    course_code: str | None = Field(
        default=None,
        description="Optional course code to filter by, e.g. 'CS 429'. Leave out for all courses.",
    )
    start: str | None = Field(
        default=None,
        description=(
            "Optional day or span to look at, in the user's own words, resolved by the server "
            "in the user's timezone: 'this week', 'today', 'next week', 'Nov 30'. Leave out to "
            "look from now through the next 90 days. Pass the user's words; do not work out "
            "dates yourself."
        ),
    )
    end: str | None = Field(
        default=None,
        description="Optional last day of a longer span, same format as 'start' (included).",
    )
    type: Literal["exam", "assignment", "quiz", "project", "other"] | None = Field(
        default=None, description="Optional Deadline type to filter by."
    )


def _span(ctx: ToolContext, args: GetDeadlinesInput) -> DateRange:
    if args.start is not None:
        return resolve_span(ctx, args.start, args.end)
    if args.end is not None:
        return DateRange(ctx.now, resolve_span(ctx, args.end, None).end)
    return DateRange(ctx.now, add_duration(ctx.now, timedelta(days=DEFAULT_DAYS)))


def _same_code(code: str) -> str:
    return "".join(code.split()).upper()


async def get_deadlines(ctx: ToolContext, args: GetDeadlinesInput) -> dict[str, Any]:
    span = _span(ctx, args)
    query = (
        select(Deadline, Course.code)
        .join(Course, Course.id == Deadline.course_id)
        .where(
            Deadline.user_id == ctx.user_id,
            Course.user_id == ctx.user_id,
            Deadline.due_at >= span.start,
            Deadline.due_at < span.end,
        )
        .order_by(Deadline.due_at, Course.code, Deadline.title)
    )
    if args.course_code:
        query = query.where(
            func.upper(func.replace(Course.code, " ", "")) == _same_code(args.course_code)
        )
    if args.type:
        query = query.where(Deadline.type == args.type)
    rows = (await ctx.session.execute(query)).all()
    found = [_describe(ctx, deadline, code) for deadline, code in rows]
    result: dict[str, Any] = {
        "range": describe_range(span),
        "count": len(found),
        "deadlines": found,
    }
    if not found:
        result["message"] = NOTHING_DUE
    return result


def _describe(ctx: ToolContext, deadline: Deadline, code: str) -> dict[str, Any]:
    if deadline.due_at is None:
        raise ValueError("only Deadlines with a due date are listed")
    local = deadline.due_at.astimezone(ctx.tz)
    return {
        "id": str(deadline.id),
        "course": code,
        "title": deadline.title,
        "type": deadline.type,
        "due": f"{day_label(local.date())}, {clock_label(local)}",
        "due_at": local.isoformat(),
        "time_assumed": deadline.time_assumed,
        "needs_check": deadline.needs_check,
    }


GET_DEADLINES = Tool(
    name="get_deadlines",
    description=(
        "List the user's stored Deadlines (exams, assignments, quizzes, projects from their "
        'syllabi) due in a span, in due order: "what\'s due this week?", "CS 429 exams this '
        'month". Optional course, range and type filters. time_assumed means the syllabus gave '
        "no time, so 11:59 PM was assumed; needs_check means the date is uncertain. An empty "
        "list means nothing is due."
    ),
    input_model=GetDeadlinesInput,
    handler=get_deadlines,
)

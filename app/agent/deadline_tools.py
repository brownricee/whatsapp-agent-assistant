"""The owner's Deadlines by text.

``get_deadlines`` answers "what's due this week?" from the stored Deadlines. ``add_deadline``
stores one the owner gives ("HW5 for CS 429 due Friday"), with no Syllabus, dated by the same date
resolution as events (a day alone is due at 11:59 PM, time assumed). ``update_deadline`` fixes
its title, due date or type and ``remove_deadline`` deletes it.
"""

import uuid
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from sqlalchemy import select

from app.agent.calendar_tools import resolve_span
from app.agent.deadline_events import insert_projected, project_deadline
from app.agent.event_text import describe_event, describe_range, moment_label
from app.agent.tools import MAX_LISTED, Tool, ToolContext, ToolError
from app.core.dates import (
    DateRange,
    DateResolutionError,
    Moment,
    add_duration,
    localize,
    resolve_moment,
)
from app.db.models import Course, Deadline, DeadlineType
from app.ingestion.deadlines import ASSUMED_TIME, check_deadline, due_label
from app.ingestion.pipeline import course_label
from app.integrations.google_calendar import CalendarError

DEFAULT_DAYS = 90
NOTHING_DUE = "Nothing due in this range."
DEADLINES_TRUNCATED_NOTE = (
    f"Only the first {MAX_LISTED} Deadlines are listed; there are more. Do not present this as "
    "everything: say the list is cut short, or narrow it (a course, a type or a shorter range). "
    "To put Deadlines on the calendar, get every id first: ask again with narrower ranges until "
    "truncated is false."
)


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
    type: DeadlineType | None = Field(
        default=None, description="Optional Deadline type to filter by."
    )


def _span(ctx: ToolContext, args: GetDeadlinesInput) -> DateRange:
    if args.start is not None:
        return resolve_span(ctx, args.start, args.end)
    if args.end is not None:
        return DateRange(ctx.now, resolve_span(ctx, args.end, None).end)
    return DateRange(ctx.now, add_duration(ctx.now, timedelta(days=DEFAULT_DAYS)))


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
        .limit(MAX_LISTED + 1)  # one more than is listed, to tell whether there are more
    )
    if args.course_code:
        query = query.where(Course.code_named(args.course_code))
    if args.type:
        query = query.where(Deadline.type == args.type)
    rows = (await ctx.session.execute(query)).all()
    found = [_describe(ctx, deadline, code) for deadline, code in rows[:MAX_LISTED]]
    truncated = len(rows) > MAX_LISTED
    result: dict[str, Any] = {
        "range": describe_range(span),
        "count": len(found),
        "truncated": truncated,
        "deadlines": found,
    }
    if not found:
        result["message"] = NOTHING_DUE
    if truncated:
        result["note"] = DEADLINES_TRUNCATED_NOTE
    return result


def _describe(ctx: ToolContext, deadline: Deadline, code: str) -> dict[str, Any]:
    if deadline.due_at is None:
        raise ValueError("only Deadlines with a date are listed")
    local = deadline.due_at.astimezone(ctx.tz)
    return {
        "id": str(deadline.id),
        "course": code,
        "title": deadline.title,
        "type": deadline.type,
        "due": moment_label(local),
        "due_at": local.isoformat(),
        "time_assumed": deadline.time_assumed,
        "needs_check": deadline.needs_check,
        "on_calendar": deadline.calendar_event_id is not None,
    }


GET_DEADLINES = Tool(
    name="get_deadlines",
    description=(
        "List the user's stored Deadlines (exams, assignments, quizzes, projects from their "
        'syllabi) due in a span, in due order: "what\'s due this week?", "CS 429 exams this '
        'month". Optional course, range and type filters. time_assumed means the syllabus gave '
        "no time, so 11:59 PM was assumed; needs_check means the date is uncertain; on_calendar "
        "means it was already put on the calendar. Ids are what add_deadlines_to_calendar, "
        "update_deadline and remove_deadline take. An empty list means nothing is due."
    ),
    input_model=GetDeadlinesInput,
    handler=get_deadlines,
    changes_state=False,
)


MANUAL = "Added by the owner."  # the source_text of a Deadline the owner gave by text


def _resolve(ctx: ToolContext, words: str) -> Moment:
    try:
        return resolve_moment(words, now=ctx.now, tz=ctx.tz)
    except DateResolutionError as exc:
        raise ToolError(f"{exc}. Ask the user when it is due; do not guess.") from None


def _set_due(deadline: Deadline, due: Moment, tz: ZoneInfo) -> None:
    """Date ``deadline`` from ``due``. A day alone keeps the time of day it had (and whether
    that time was assumed); a new Deadline is then due at 11:59 PM, time assumed. A date given
    by the owner replaces one given by week."""
    if due.day_only:
        if deadline.due_at is not None:
            clock = deadline.due_at.astimezone(tz).time()
        elif deadline.due_time is not None:
            clock = deadline.due_time
        else:
            clock, deadline.time_assumed = ASSUMED_TIME, True
    else:
        clock = due.at.timetz().replace(tzinfo=None)
        deadline.due_time = clock
        deadline.time_assumed = False
    deadline.due_at = localize(datetime.combine(due.at.date(), clock), tz)
    deadline.week_number = deadline.weekday = None


EXAM_SPAN_INVALID = "An exam must end after it starts, on the same day. Ask the user when it ends."


def _exam_length(deadline: Deadline, tz: ZoneInfo) -> timedelta | None:
    """How long an exam with a stated end lasts, on the clock; None without one."""
    if deadline.due_at is None or deadline.due_end_time is None:
        return None
    start = deadline.due_at.astimezone(tz)
    return datetime.combine(start.date(), deadline.due_end_time) - datetime.combine(
        start.date(), start.time()
    )


def _set_when(deadline: Deadline, due: Moment | None, end: Moment | None, tz: ZoneInfo) -> None:
    """Date ``deadline`` from ``due`` (if given) and set an exam's stated end: ``end`` if given,
    else a moved exam keeps its length (dropped if that runs past midnight). Only an exam has an
    end. ``ToolError`` for an end that is not after the start on the same day."""
    length = _exam_length(deadline, tz)
    if due is not None:
        _set_due(deadline, due, tz)
    if deadline.type != DeadlineType.EXAM:
        if end is not None:
            raise ToolError("Only an exam has an end time. Leave end out for this deadline.")
        deadline.due_end_time = None
        return
    if deadline.due_at is None:
        return  # still waiting for its term start; its end comes with its date
    start = deadline.due_at.astimezone(tz)
    if end is not None:
        if end.day_only or deadline.time_assumed:
            raise ToolError(
                "An exam's end needs its start and end times, with the day. Ask the user."
            )
        ends = end.at.astimezone(tz)
        if ends.date() != start.date() or ends <= start:
            raise ToolError(EXAM_SPAN_INVALID)
        deadline.due_end_time = ends.time()
    elif length is not None and due is not None:
        moved_end = datetime.combine(start.date(), start.time()) + length
        deadline.due_end_time = moved_end.time() if moved_end.date() == start.date() else None


async def courses_with_code(ctx: ToolContext, code: str, term: str | None = None) -> list[Course]:
    """The owner's Courses with ``code`` (and ``term``, if given), oldest first; a ``ToolError``
    telling the model to ask when there is none."""
    courses = list(
        (
            await ctx.session.execute(
                select(Course)
                .where(Course.user_id == ctx.user_id, Course.code_named(code))
                .order_by(Course.created_at)
            )
        ).scalars()
    )
    if term is not None:
        courses = [c for c in courses if c.term and c.term.lower().split() == term.lower().split()]
    if not courses:
        named = f"{code} ({term})" if term else code
        raise ToolError(
            f"The user has no course {named}. Courses come from the syllabi they send; ask "
            "which course they mean."
        )
    return courses


async def _course(ctx: ToolContext, code: str, term: str | None) -> Course:
    """The owner's one Course with ``code`` (and ``term``, if given)."""
    courses = await courses_with_code(ctx, code, term)
    if len(courses) > 1:
        labels = ", ".join(course_label(c) for c in courses)
        raise ToolError(
            f"The user has several {code} courses: {labels}. Ask which one they mean and pass "
            "its term. Nothing was added."
        )
    return courses[0]


def _stored(deadline: Deadline, course: Course, tz: ZoneInfo) -> dict[str, Any]:
    return {
        "id": str(deadline.id),
        "course": course_label(course),
        "title": deadline.title,
        "type": deadline.type,
        "due": due_label(deadline, tz),
        "time_assumed": deadline.time_assumed,
        "needs_check": deadline.needs_check,
    }


class AddDeadlineInput(BaseModel):
    course_code: str = Field(description="The course code, e.g. 'CS 429'.")
    term: str | None = Field(
        default=None,
        description="The course's term, e.g. 'Fall 2026', only when the user has several "
        "courses with that code.",
    )
    title: str = Field(description="A short title, as the user names it: 'HW5', 'Midterm 2'.")
    type: DeadlineType = Field(description="exam, assignment, quiz, project or other.")
    due: str = Field(
        description=(
            "When it is due, in the user's own words, resolved by the server in the user's "
            "timezone: 'Friday', 'Oct 30 5pm', 'tomorrow 11am', or an ISO local date or time. "
            "With a day alone it is due at 11:59 PM (time assumed). Do not work out dates "
            "yourself."
        )
    )
    end: str | None = Field(
        default=None,
        description=(
            "Only for an exam whose end the user gave: when it ends, same format as due and "
            "with the day ('Oct 30 9pm'). Leave out otherwise: an exam with only a start is "
            "assumed to last 1 hour and needs checking."
        ),
    )
    on_calendar: bool = Field(
        default=False,
        description="True only when the user also asked to put it on their calendar.",
    )


async def add_deadline(ctx: ToolContext, args: AddDeadlineInput) -> dict[str, Any]:
    title = " ".join(args.title.split())
    if not title:
        raise ToolError("The deadline has no title. Ask the user what to call it.")
    due = _resolve(ctx, args.due)
    end = _resolve(ctx, args.end) if args.end is not None else None
    course = await _course(ctx, args.course_code, args.term)
    deadline = Deadline(
        user_id=ctx.user_id,
        course_id=course.id,
        document_id=None,
        title=title,
        type=args.type,
        date_text=args.due,
        source_text=MANUAL,
        confidence=1.0,
    )
    _set_when(deadline, due, end, ctx.tz)
    check_deadline(deadline, course.term_dates, ctx.tz)
    ctx.session.add(deadline)
    await ctx.session.commit()  # stored whatever happens on the calendar
    result: dict[str, Any] = {"added": True, "deadline": _stored(deadline, course, ctx.tz)}
    if not args.on_calendar:
        return {**result, "on_calendar": False}
    try:
        event = await insert_projected(
            ctx.calendar, project_deadline(deadline, course.code, ctx.tz)
        )
    except CalendarError as exc:
        return {
            **result,
            "on_calendar": False,
            "note": (
                f"The deadline was stored, but Google Calendar failed ({exc.reason}), so it is "
                "not on the calendar. Tell the user; they can ask again later."
            ),
        }
    deadline.calendar_event_id = event.id
    await ctx.session.commit()
    return {**result, "on_calendar": True, "event": describe_event(event)}


ADD_DEADLINE = Tool(
    name="add_deadline",
    description=(
        'Store a Deadline the user gives by text ("HW5 for CS 429 due Friday") for one of '
        "their courses. A day alone means due 11:59 PM (time_assumed). on_calendar=true (the "
        'user said "and put it on my calendar") also adds its calendar event at once. Confirm '
        "with the course, title and absolute due date."
    ),
    input_model=AddDeadlineInput,
    handler=add_deadline,
    changes_state=True,
)


NOT_ON_CALENDAR = "It was not on the calendar."
# Edits to a Deadline never reach its calendar event; the owner is told so.
EVENT_KEPT_ON_UPDATE = (
    "Its calendar event was not changed and still shows the old details. Tell the user; they can "
    "ask to move or edit the event too."
)
EVENT_KEPT_ON_REMOVE = (
    "Its calendar event was not changed and is still on the calendar. Tell the user; they can "
    "ask to delete the event too."
)
NO_SUCH_DEADLINE = (
    "There is no such deadline. Use an id from get_deadlines; do not guess. Nothing was changed."
)


async def _owned(ctx: ToolContext, deadline_id: str) -> tuple[Deadline, Course]:
    """The owner's Deadline ``deadline_id`` and its Course; ``ToolError`` for any other id."""
    try:
        wanted = uuid.UUID(deadline_id)
    except ValueError:
        raise ToolError(NO_SUCH_DEADLINE) from None
    row = (
        await ctx.session.execute(
            select(Deadline, Course)
            .join(Course, Course.id == Deadline.course_id)
            .where(
                Deadline.id == wanted,
                Deadline.user_id == ctx.user_id,
                Course.user_id == ctx.user_id,
            )
        )
    ).one_or_none()
    if row is None:
        raise ToolError(NO_SUCH_DEADLINE)
    return row[0], row[1]


def _calendar_note(deadline: Deadline, kept: str) -> str:
    return NOT_ON_CALENDAR if deadline.calendar_event_id is None else kept


class UpdateDeadlineInput(BaseModel):
    deadline_id: str = Field(description="The Deadline's id, from get_deadlines.")
    title: str | None = Field(default=None, description="New title.")
    type: DeadlineType | None = Field(default=None, description="New type.")
    due: str | None = Field(
        default=None,
        description=(
            "New due date or time, in the user's own words as for add_deadline. A day alone "
            "('Monday') keeps the deadline's time of day. A moved exam keeps its length."
        ),
    )
    end: str | None = Field(
        default=None,
        description="Only for an exam: its new end, as for add_deadline.",
    )


async def update_deadline(ctx: ToolContext, args: UpdateDeadlineInput) -> dict[str, Any]:
    if all(v is None for v in (args.title, args.type, args.due, args.end)):
        raise ToolError("Nothing to change was given. Ask the user what to change.")
    title = " ".join(args.title.split()) if args.title is not None else None
    if title == "":
        raise ToolError("The new title is empty. Ask the user what to call it.")
    due = _resolve(ctx, args.due) if args.due is not None else None
    end = _resolve(ctx, args.end) if args.end is not None else None
    deadline, course = await _owned(ctx, args.deadline_id)
    if title is not None:
        deadline.title = title
    if args.type is not None:
        deadline.type = args.type
    if args.due is not None:
        deadline.date_text = args.due
    try:
        _set_when(deadline, due, end, ctx.tz)
    except ToolError:
        await ctx.session.rollback()  # none of the change is kept
        raise
    deadline.confidence = 1.0  # the owner has just checked it
    check_deadline(deadline, course.term_dates, ctx.tz)
    await ctx.session.commit()
    return {
        "updated": True,
        "deadline": _stored(deadline, course, ctx.tz),
        "calendar": _calendar_note(deadline, EVENT_KEPT_ON_UPDATE),
    }


UPDATE_DEADLINE = Tool(
    name="update_deadline",
    description=(
        "Fix a stored Deadline's title, due date or type, by its id from get_deadlines. It never "
        "touches the Deadline's calendar event: tell the user what the result's calendar field "
        "says."
    ),
    input_model=UpdateDeadlineInput,
    handler=update_deadline,
    changes_state=True,
)


class RemoveDeadlineInput(BaseModel):
    deadline_id: str = Field(description="The Deadline's id, from get_deadlines.")


async def remove_deadline(ctx: ToolContext, args: RemoveDeadlineInput) -> dict[str, Any]:
    deadline, course = await _owned(ctx, args.deadline_id)
    removed = _stored(deadline, course, ctx.tz)
    await ctx.session.delete(deadline)
    await ctx.session.commit()
    return {
        "removed": True,
        "deadline": removed,
        "calendar": _calendar_note(deadline, EVENT_KEPT_ON_REMOVE),
    }


REMOVE_DEADLINE = Tool(
    name="remove_deadline",
    description=(
        "Delete a stored Deadline, by its id from get_deadlines. It never touches the "
        "Deadline's calendar event: tell the user what the result's calendar field says."
    ),
    input_model=RemoveDeadlineInput,
    handler=remove_deadline,
    changes_state=True,
)

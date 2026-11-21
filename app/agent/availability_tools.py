"""The ``find_free_time`` tool: free slots (and the events in the way) from FreeBusy."""

from datetime import date, datetime, time, timedelta
from typing import Any

from pydantic import BaseModel, Field

from app.agent.calendar_tools import (
    calendar_unreachable,
    clock_label,
    day_label,
    describe_event,
    resolve_span,
    sort_events,
)
from app.agent.tools import Tool, ToolContext, ToolError
from app.core.dates import DateRange
from app.core.free_time import Interval, daily_windows, free_slots
from app.integrations.google_calendar import CalendarError, CalendarEvent

MAX_SLOTS = 20


class FindFreeTimeInput(BaseModel):
    when: str = Field(
        description=(
            "The day or span to search, in the user's own words, resolved by the server in the "
            "user's timezone: 'friday', 'this weekend', 'next week', 'Oct 30'. Pass the user's "
            "words; do not work out dates yourself."
        )
    )
    through: str | None = Field(
        default=None,
        description="Optional last day of a longer span, same format as 'when'.",
    )
    duration_minutes: int = Field(
        default=30,
        ge=1,
        le=24 * 60,
        description=(
            "The shortest free slot to report, in minutes. 'Find me 2 free hours' is 120. For "
            "'am I free ...' leave the default."
        ),
    )
    earliest_hour: int = Field(
        default=8,
        ge=0,
        le=23,
        description="Only consider time from this hour (0-23, local). 'After 3pm' is 15.",
    )
    latest_hour: int = Field(
        default=22,
        ge=1,
        le=24,
        description="Only consider time until this hour (1-24, local). 'Before 6pm' is 18.",
    )


def _as_interval(event: CalendarEvent, tz: Any) -> Interval:
    if isinstance(event.start, datetime) and isinstance(event.end, datetime):
        return Interval(event.start, event.end)
    start = event.start if isinstance(event.start, date) else event.start.date()
    end = event.end if isinstance(event.end, date) else event.end.date()
    return Interval(
        datetime.combine(start, time(0), tzinfo=tz), datetime.combine(end, time(0), tzinfo=tz)
    )


def _describe_slot(slot: Interval, ctx: ToolContext) -> dict[str, str]:
    start, end = slot.start.astimezone(ctx.tz), slot.end.astimezone(ctx.tz)
    return {
        "date": day_label(start.date()),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "time": f"{clock_label(start)} - {clock_label(end)}",
    }


async def find_free_time(ctx: ToolContext, args: FindFreeTimeInput) -> dict[str, Any]:
    if args.earliest_hour >= args.latest_hour:
        raise ToolError(
            "earliest_hour must be before latest_hour. Ask the user which hours they mean."
        )
    span = resolve_span(ctx, args.when, args.through)
    span = DateRange(max(span.start, ctx.now), span.end)  # never offer time that has passed
    if span.end <= span.start:
        raise ToolError("That range is already over. Ask the user which dates they mean.")
    try:
        busy = await ctx.calendar.free_busy(span.start, span.end)
        found = await ctx.calendar.list_events(span.start, span.end)
    except CalendarError as exc:
        raise calendar_unreachable(exc) from None

    windows = daily_windows(
        span.start,
        span.end,
        tz=ctx.tz,
        earliest_hour=args.earliest_hour,
        latest_hour=args.latest_hour,
    )
    slots = free_slots(
        [Interval(start, end) for start, end in busy],
        span.start,
        span.end,
        tz=ctx.tz,
        min_duration=timedelta(minutes=args.duration_minutes),
        earliest_hour=args.earliest_hour,
        latest_hour=args.latest_hour,
    )
    in_the_way = [
        e
        for e in sort_events(found.events, ctx.tz)
        if not (e.transparent or e.declined)  # FreeBusy does not count these, so neither do we
        and any((i := _as_interval(e, ctx.tz)).start < w.end and i.end > w.start for w in windows)
    ]
    return {
        "range": {"start": span.start.isoformat(), "end_exclusive": span.end.isoformat()},
        "hours": {"earliest": args.earliest_hour, "latest": args.latest_hour},
        "duration_minutes": args.duration_minutes,
        "free_throughout": not in_the_way,
        "conflicts": [describe_event(e, ctx.tz) for e in in_the_way],
        "free_slots": [_describe_slot(s, ctx) for s in slots[:MAX_SLOTS]],
        "slots_truncated": len(slots) > MAX_SLOTS,
    }


FIND_FREE_TIME = Tool(
    name="find_free_time",
    description=(
        "Find the user's free slots in a day or span, within daily hours (default 8am-10pm; "
        "narrow them for 'after 3pm' or 'mornings only'). Also lists the events that fall inside "
        "those hours as conflicts. Use for 'am I free Friday after 3?' (free_throughout says yes "
        "or no, conflicts names what is in the way) and 'find me 2 free hours this weekend' "
        "(set duration_minutes; free_slots are the answer). Slots are in the user's timezone."
    ),
    input_model=FindFreeTimeInput,
    handler=find_free_time,
)

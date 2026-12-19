"""The ``find_free_time`` tool: free slots, and the Conflicts in the way, from UserCalendar."""

from datetime import timedelta
from typing import Any

from pydantic import BaseModel, Field

from app.agent.calendar_tools import resolve_span
from app.agent.event_text import describe_events, describe_range, describe_slot
from app.agent.tools import Tool, ToolContext, ToolError
from app.core.dates import DateRange

MAX_SLOTS = 20

TRUNCATED_NOTE = (
    "The calendar has more events in this range than could be read at once, so this answer may "
    "be incomplete. Say so, and suggest asking about a shorter range."
)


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
        description="Only consider time from this hour (0-23, user's timezone). 'After 3pm' is 15.",
    )
    latest_hour: int = Field(
        default=22,
        ge=1,
        le=24,
        description=(
            "Only consider time until this hour (1-24, user's timezone). 'Before 6pm' is 18."
        ),
    )


async def find_free_time(ctx: ToolContext, args: FindFreeTimeInput) -> dict[str, Any]:
    if args.earliest_hour >= args.latest_hour:
        raise ToolError(
            "earliest_hour must be before latest_hour. Ask the user which hours they mean."
        )
    span = resolve_span(ctx, args.when, args.through)
    span = DateRange(max(span.start, ctx.now), span.end)  # never offer time that has passed
    if span.end <= span.start:
        raise ToolError("That range is already over. Ask the user which dates they mean.")
    free = await ctx.calendar.free_time(
        span,
        min_duration=timedelta(minutes=args.duration_minutes),
        earliest_hour=args.earliest_hour,
        latest_hour=args.latest_hour,
    )
    result: dict[str, Any] = {
        "range": describe_range(span),
        "hours": {"earliest": args.earliest_hour, "latest": args.latest_hour},
        "duration_minutes": args.duration_minutes,
        "free_throughout": not free.conflicts,
        "conflicts": describe_events(free.conflicts),
        "free_slots": [describe_slot(s) for s in free.slots[:MAX_SLOTS]],
        "slots_truncated": len(free.slots) > MAX_SLOTS,
        "truncated": free.truncated,
    }
    if free.truncated:
        result["note"] = TRUNCATED_NOTE
    return result


FIND_FREE_TIME = Tool(
    name="find_free_time",
    description=(
        "Find the user's free slots in a day or span, within daily hours (default 8am-10pm; "
        "narrow them for 'after 3pm' or 'mornings only'). Also lists the busy events that fall "
        "inside those hours as conflicts (ones shown as Free or declined do not count). Use for "
        "'am I free Friday after 3?' (free_throughout says yes or no, conflicts names what is in "
        "the way) and 'find me 2 free hours this weekend' (set duration_minutes; free_slots are "
        "the answer). Slots are in the user's timezone. truncated means the calendar had too "
        "many events to read at once."
    ),
    input_model=FindFreeTimeInput,
    handler=find_free_time,
    changes_state=False,
)

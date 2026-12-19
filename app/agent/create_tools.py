"""The ``create_event`` tool: one event per call, never booked over a Conflict by accident."""

from datetime import timedelta
from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.agent.event_text import describe_event, describe_events
from app.agent.tools import Tool, ToolContext, ToolError
from app.core.dates import DateRange, DateResolutionError, add_duration, resolve_datetime
from app.user_calendar import Events

DEFAULT_DURATION = timedelta(hours=1)

ONE_EVENT_PER_CALL = (
    "create_event makes one event per call (one event per call, no lists). For more than 3 "
    "events use propose_action with action_type bulk_create_events."
)

ENDS_BEFORE_START = "The event ends before it starts. Ask the user when it should end."

# Filled with what did not happen and what the user may still ask for: ("created", "book").
CONFLICTS_NOTE = (
    "Nothing was {done}. Name the conflicting events and ask whether to {verb} it anyway."
)
CHECK_INCOMPLETE_NOTE = (
    "Nothing was {done}: the calendar has more events around this time than could be read at "
    "once, so it could not be checked for conflicts. Say so, and ask whether to {verb} it anyway."
)


def conflict_refusal(found: Events, *, key: str, done: str, verb: str) -> dict[str, Any] | None:
    """The result refusing a write because a Conflict check found Busy events in the way, or could
    not be completed (Google had more events than it returned); None when the time is clear.
    ``key`` is the result's success flag ("created"), set false."""
    if found.events:
        return {
            key: False,
            "conflicts": describe_events(found.events),
            "note": CONFLICTS_NOTE.format(done=done, verb=verb),
        }
    if found.truncated:  # a Busy event may be on the page Google did not return
        return {
            key: False,
            "conflicts": [],
            "truncated": True,
            "note": CHECK_INCOMPLETE_NOTE.format(done=done, verb=verb),
        }
    return None


class CreateEventInput(BaseModel):
    title: str = Field(description="The event's title, e.g. 'CS 429 study session'.")
    start: str = Field(
        description=(
            "When it starts, in the user's own words with the day and the time, resolved by the "
            "server in the user's timezone: 'Thursday 7pm', 'tomorrow 3pm', 'Oct 30 9am', or an "
            "ISO local time like 2026-10-30T19:00 (no offset). Do not work out dates yourself."
        )
    )
    end: str | None = Field(
        default=None,
        description=(
            "When it ends, same format as start and including the day ('Thursday 9pm', not "
            "'9pm'). Leave out if the user gave only a start: the event is then 1 hour long."
        ),
    )
    description: str | None = Field(default=None, description="Optional notes for the event.")
    location: str | None = Field(default=None, description="Optional place.")
    allow_conflicts: bool = Field(
        default=False,
        description=(
            "Leave false. Set true only after the user has been shown the conflict (or told the "
            "conflict check was incomplete) and has explicitly asked to book it anyway."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _single_event(cls, data: Any) -> Any:
        if isinstance(data, dict) and any(isinstance(v, list) for v in data.values()):
            raise ValueError(ONE_EVENT_PER_CALL)
        return data


async def create_event(ctx: ToolContext, args: CreateEventInput) -> dict[str, Any]:
    title = args.title.strip()
    if not title:
        raise ToolError("The event has no title. Ask the user what to call it.")
    try:
        start = resolve_datetime(args.start, now=ctx.now, tz=ctx.tz)
        end = resolve_datetime(args.end, now=ctx.now, tz=ctx.tz) if args.end else None
    except DateResolutionError as exc:
        raise ToolError(f"{exc}. Ask the user when they mean; do not guess.") from None
    assumed: str | None = None
    if end is None:
        end = add_duration(start, DEFAULT_DURATION)
        assumed = "No end time was given, so the event is assumed to last 1 hour. Say so."
    if end <= start:
        raise ToolError(ENDS_BEFORE_START)

    if not args.allow_conflicts:
        found = await ctx.calendar.conflicts(DateRange(start, end))
        refused = conflict_refusal(found, key="created", done="created", verb="book")
        if refused is not None:
            return refused
    event = await ctx.calendar.insert(
        title=title,
        start=start,
        end=end,
        description=args.description,
        location=args.location,
    )
    result: dict[str, Any] = {"created": True, "event": describe_event(event)}
    if assumed:
        result["assumed"] = assumed
    return result


CREATE_EVENT = Tool(
    name="create_event",
    description=(
        "Add one event to the user's Google Calendar (primary). First checks the time for "
        "overlapping busy events (ones shown as Free or declined do not count): if any exist it "
        "creates nothing and returns them as conflicts; truncated means the check was incomplete "
        "and nothing was created. "
        "With only a start the event is 1 hour long and the result says so. Creates exactly one "
        "event per call. allow_conflicts=true books over a conflict, only after the user has seen "
        "it and explicitly asked."
    ),
    input_model=CreateEventInput,
    handler=create_event,
    changes_state=True,
)

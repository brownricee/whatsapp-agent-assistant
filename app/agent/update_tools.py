"""The ``update_event`` tool: move or edit a Bot-created Event directly, never onto a Conflict by
accident. A user-owned event is refused here, in code, whatever the model asks."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from app.agent.create_tools import ENDS_BEFORE_START, conflict_refusal
from app.agent.event_text import describe_event
from app.agent.tools import Tool, ToolContext, ToolError
from app.core.dates import (
    DateRange,
    DateResolutionError,
    Moment,
    add_duration,
    localize,
    resolve_moment,
)
from app.user_calendar import Event, Events

ONLY_THIS_OCCURRENCE = "Only this occurrence was changed; the rest of the series is as it was."

NO_SUCH_EVENT = (
    "There is no event with that id. Find it with search_events or list_events and use the id "
    "they return; do not guess."
)

USER_OWNED = (
    "This event is the user's own (not one you created), so update_event cannot change it. "
    "Use propose_action with action_type update_event (same fields as payload) to propose the "
    "change and ask the user to confirm it."
)


class UpdateEventInput(BaseModel):
    event_id: str = Field(
        description="The event's id, from list_events or search_events (for a recurring event, "
        "the id of the one occurrence to change)."
    )
    start: str | None = Field(
        default=None,
        description=(
            "New start, in the user's own words with the day and the time, resolved by the server "
            "in the user's timezone: 'Friday 7am', 'tomorrow 3pm', or an ISO local time like "
            "2026-11-20T07:00. If the user named only a day, pass just the day ('Friday'): the "
            "event keeps its time of day. It keeps its length unless end is given."
        ),
    )
    end: str | None = Field(
        default=None,
        description="New end, same format as start and including the day. Leave out to keep the "
        "event's length.",
    )
    title: str | None = Field(default=None, description="New title, to rename it.")
    location: str | None = Field(default=None, description="New place.")
    description: str | None = Field(default=None, description="New notes.")
    allow_conflicts: bool = Field(
        default=False,
        description=(
            "Leave false. Set true only after the user has been shown the conflict (or told the "
            "conflict check was incomplete) and has explicitly asked to move it anyway."
        ),
    )


def _on_day(moment: Moment | None, like: datetime, tz: ZoneInfo) -> datetime | None:
    """The resolved time; for a day alone, that day at ``like``'s time of day in ``tz``."""
    if moment is None or not moment.day_only:
        return None if moment is None else moment.at
    return localize(datetime.combine(moment.at.date(), like.time()), tz)


@dataclass(frozen=True)
class PlannedUpdate:
    """An update worked out against the event as it is now: what ``patch`` will be given."""

    event: Event
    title: str | None
    start: datetime | None  # set (with end) only when the event moves
    end: datetime | None
    location: str | None
    description: str | None


async def plan_update(ctx: ToolContext, args: UpdateEventInput) -> PlannedUpdate:
    """Check the change, find the event and work out its new times (a day alone keeps its time
    of day; with no new end it keeps its length). Raises ``ToolError`` for anything that cannot
    be done. Whether the event may be changed, and Conflicts, are the caller's to check."""
    if all(v is None for v in (args.start, args.end, args.title, args.location, args.description)):
        raise ToolError("Nothing to change was given. Ask the user what to change.")
    title = args.title.strip() if args.title is not None else None
    if title == "":
        raise ToolError("The new title is an empty title. Ask the user what to call it.")
    try:
        start = resolve_moment(args.start, now=ctx.now, tz=ctx.tz) if args.start else None
        end = resolve_moment(args.end, now=ctx.now, tz=ctx.tz) if args.end else None
    except DateResolutionError as exc:
        raise ToolError(f"{exc}. Ask the user when they mean; do not guess.") from None

    event = await ctx.calendar.event(args.event_id)
    if event is None:
        raise ToolError(NO_SUCH_EVENT)

    new_start = new_end = None
    if start is not None or end is not None:
        if event.all_day:
            raise ToolError("This is an all-day event; it cannot be given a start or end time.")
        new_start = _on_day(start, event.start, ctx.tz) or event.start
        new_end = _on_day(end, event.end, ctx.tz) or (
            add_duration(new_start, event.end - event.start) if start else event.end
        )
        if new_end <= new_start:
            raise ToolError(ENDS_BEFORE_START)
    return PlannedUpdate(event, title, new_start, new_end, args.location, args.description)


async def move_conflicts(ctx: ToolContext, event_id: str, start: datetime, end: datetime) -> Events:
    """The Conflicts moving an event to ``start``-``end`` would have; it is not its own."""
    return await ctx.calendar.conflicts(DateRange(start, end), ignoring=event_id)


async def apply_update(ctx: ToolContext, planned: PlannedUpdate) -> Event:
    return await ctx.calendar.patch(
        planned.event.id,
        title=planned.title,
        start=planned.start,
        end=planned.end,
        description=planned.description,
        location=planned.location,
    )


async def update_event(ctx: ToolContext, args: UpdateEventInput) -> dict[str, Any]:
    planned = await plan_update(ctx, args)
    if not planned.event.bot_created:
        raise ToolError(USER_OWNED)
    if planned.start is not None and planned.end is not None and not args.allow_conflicts:
        found = await move_conflicts(ctx, planned.event.id, planned.start, planned.end)
        refused = conflict_refusal(found, key="updated", done="changed", verb="move")
        if refused is not None:
            return refused

    patched = await apply_update(ctx, planned)
    result: dict[str, Any] = {"updated": True, "event": describe_event(patched)}
    if planned.event.recurring:
        result["note"] = ONLY_THIS_OCCURRENCE
    return result


UPDATE_EVENT = Tool(
    name="update_event",
    description=(
        "Move or edit one event you created (bot_created true): new start/end, title, location "
        "or description. A moved event keeps its length unless a new end is given. A new time is "
        "first checked for busy events: if any overlap it, nothing changes and they are returned "
        "as conflicts (truncated means the check was incomplete). On a recurring event it changes "
        "only the given occurrence. Refuses the user's own events: those need propose_action. "
        "allow_conflicts=true moves over a conflict, only after the user has seen it and "
        "explicitly asked."
    ),
    input_model=UpdateEventInput,
    handler=update_event,
    changes_state=True,
)

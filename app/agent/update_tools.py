"""The ``update_event`` tool: move or edit a Bot-created Event directly, never onto a Conflict by
accident. A user-owned event is refused here, in code, whatever the model asks."""

from typing import Any

from pydantic import BaseModel, Field

from app.agent.event_text import describe_event, describe_events
from app.agent.tools import Tool, ToolContext, ToolError
from app.core.dates import DateRange, DateResolutionError, add_duration, resolve_datetime

USER_OWNED = (
    "This event is the user's own (not one you created), so update_event cannot change it. "
    "Use propose_action to propose the change and ask the user to confirm it."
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
            "2026-11-20T07:00. If the user named only a day, pass that day with the event's "
            "current start time. The event keeps its length unless end is given."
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


async def update_event(ctx: ToolContext, args: UpdateEventInput) -> dict[str, Any]:
    if all(v is None for v in (args.start, args.end, args.title, args.location, args.description)):
        raise ToolError("Nothing to change was given. Ask the user what to change.")
    title = args.title.strip() if args.title is not None else None
    if title == "":
        raise ToolError("The new title is an empty title. Ask the user what to call it.")
    try:
        start = resolve_datetime(args.start, now=ctx.now, tz=ctx.tz) if args.start else None
        end = resolve_datetime(args.end, now=ctx.now, tz=ctx.tz) if args.end else None
    except DateResolutionError as exc:
        raise ToolError(f"{exc}. Ask the user when they mean; do not guess.") from None
    if start is not None and end is not None and end <= start:
        raise ToolError("The event ends before it starts. Ask the user when it should end.")

    event = await ctx.calendar.event(args.event_id)
    if event is None:
        raise ToolError(
            "No event has the id given. Find it with list_events or search_events first."
        )
    if not event.bot_created:
        raise ToolError(USER_OWNED)

    if start is not None or end is not None:
        if event.all_day:
            raise ToolError("This is an all-day event; it cannot be given a start or end time.")
        new_start = start or event.start
        new_end = end or (add_duration(new_start, event.end - event.start) if start else event.end)
        if new_end <= new_start:
            raise ToolError("The event ends before it starts. Ask the user when it should end.")
        if not args.allow_conflicts:
            found = await ctx.calendar.conflicts(DateRange(new_start, new_end))
            conflicts = [e for e in found.events if e.id != event.id]  # not in its own way
            if conflicts or found.truncated:
                refused: dict[str, Any] = {
                    "updated": False,
                    "conflicts": describe_events(conflicts),
                    "note": (
                        "Nothing was changed. Name the conflicting events and ask whether to "
                        "move it anyway."
                    ),
                }
                if not conflicts:  # a Busy event may be on the page Google did not return
                    refused |= {
                        "truncated": True,
                        "note": (
                            "Nothing was changed: the calendar has more events around the new "
                            "time than could be read at once, so it could not be checked for "
                            "conflicts. Say so, and ask whether to move it anyway."
                        ),
                    }
                return refused
        start, end = new_start, new_end

    patched = await ctx.calendar.patch(
        event.id,
        title=title,
        start=start,
        end=end,
        description=args.description,
        location=args.location,
    )
    result: dict[str, Any] = {"updated": True, "event": describe_event(patched)}
    if event.recurring:
        result["note"] = "Only this occurrence was changed; the rest of the series is as it was."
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
)

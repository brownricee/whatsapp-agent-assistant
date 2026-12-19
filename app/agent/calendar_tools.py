"""The list and search tools, and ``resolve_span``, which turns the user's date words into a span
for every calendar tool. Both list at most ``MAX_LISTED`` events."""

from datetime import timedelta
from typing import Any

from pydantic import BaseModel, Field

from app.agent.event_text import describe_events, describe_range
from app.agent.tools import MAX_LISTED, Tool, ToolContext, ToolError
from app.core.dates import DateRange, DateResolutionError, add_duration, resolve_range
from app.user_calendar import Events

EVENTS_TRUNCATED_NOTE = (
    "There are more events than these, so the list is cut short. Do not present it as "
    "everything: say so, or narrow it (a shorter span, or search_events for a keyword)."
)


class ListEventsInput(BaseModel):
    when: str = Field(
        description=(
            "The day or span to list, in the user's own words, resolved by the server in the "
            "user's timezone: 'today', 'tomorrow', 'this week', 'next weekend', 'friday', "
            "'Oct 30', 'tomorrow morning' or an ISO date like 2026-10-30. Pass the user's words; "
            "do not work out dates yourself."
        )
    )
    through: str | None = Field(
        default=None,
        description=(
            "Optional last day of a longer span, same format as 'when' (the whole of that day "
            "is included). Example: when='Oct 30', through='Nov 2'."
        ),
    )


def resolve_span(ctx: ToolContext, when: str, through: str | None) -> DateRange:
    """The range the user named, in their timezone; a ToolError telling the model to ask when the
    words cannot be resolved or the range runs backwards."""
    try:
        span = resolve_range(when, now=ctx.now, tz=ctx.tz)
        if through:
            span = DateRange(span.start, resolve_range(through, now=ctx.now, tz=ctx.tz).end)
    except DateResolutionError as exc:
        raise ToolError(f"{exc}. Ask the user which dates they mean; do not guess.") from None
    if span.end <= span.start:
        raise ToolError("The range ends before it starts. Ask the user which dates they mean.")
    return span


async def list_events(ctx: ToolContext, args: ListEventsInput) -> dict[str, Any]:
    span = resolve_span(ctx, args.when, args.through)
    found = await ctx.calendar.events(span)
    return {"range": describe_range(span), **_capped_events(found)}


def _capped_events(found: Events) -> dict[str, Any]:
    """The count, ``truncated``, the first ``MAX_LISTED`` events and, when cut, the note.
    ``truncated`` covers both causes: Google had more than it returned, or more were found than
    are listed; the model narrows the request either way."""
    events = found.events[:MAX_LISTED]
    truncated = found.truncated or len(found.events) > MAX_LISTED
    listed: dict[str, Any] = {
        "count": len(events),
        "truncated": truncated,
        "events": describe_events(events),
    }
    if truncated:
        listed["note"] = EVENTS_TRUNCATED_NOTE
    return listed


LIST_EVENTS = Tool(
    name="list_events",
    description=(
        "List the user's Google Calendar events (primary calendar) in a day or span, in time "
        "order. Recurring events appear as their single occurrences; all-day events are flagged "
        "all_day. An empty list means nothing is scheduled."
    ),
    input_model=ListEventsInput,
    handler=list_events,
    changes_state=False,
)


SEARCH_DAYS = 90


class SearchEventsInput(BaseModel):
    query: str = Field(
        description=(
            "Keywords to look for in event titles and descriptions, e.g. 'dentist'. Use the "
            "most distinctive word, not a whole sentence."
        )
    )
    when: str | None = Field(
        default=None,
        description=(
            "Optional day or span to search, in the user's own words, same format as "
            "list_events. Leave out to search from now through the next 90 days."
        ),
    )
    through: str | None = Field(
        default=None,
        description="Optional last day of a longer span, same format as 'when'.",
    )


async def search_events(ctx: ToolContext, args: SearchEventsInput) -> dict[str, Any]:
    if not args.query.strip():
        raise ToolError("The search query is empty. Ask the user what to look for.")
    if args.when is None:
        span = DateRange(ctx.now, add_duration(ctx.now, timedelta(days=SEARCH_DAYS)))
    else:
        span = resolve_span(ctx, args.when, args.through)
    found = await ctx.calendar.events(span, query=args.query.strip())
    return {"query": args.query.strip(), "range": describe_range(span), **_capped_events(found)}


SEARCH_EVENTS = Tool(
    name="search_events",
    description=(
        "Find events by keyword in their title or description, in time order. Use for "
        '"when\'s my dentist appointment?". Searches from now through the next 90 days unless '
        "'when' gives a range. An empty list means no event matches."
    ),
    input_model=SearchEventsInput,
    handler=search_events,
    changes_state=False,
)

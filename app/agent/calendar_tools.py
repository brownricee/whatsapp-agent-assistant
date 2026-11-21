"""Calendar tools, and the helpers that describe events for the model and the system prompt."""

from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from app.agent.tools import Tool, ToolContext, ToolError
from app.core.dates import DateRange, DateResolutionError, add_duration, resolve_range
from app.integrations.google_calendar import CalendarClient, CalendarError, CalendarEvent


def day_label(day: date) -> str:
    """ "Friday, Nov 20, 2026": always absolute, so replies can state the date back."""
    return f"{day:%A}, {day:%b} {day.day}, {day.year}"


def clock_label(moment: datetime) -> str:
    hour = moment.hour % 12 or 12
    return f"{hour}:{moment.minute:02d} {'AM' if moment.hour < 12 else 'PM'}"


def sort_events(events: list[CalendarEvent], tz: ZoneInfo) -> list[CalendarEvent]:
    """Time order; on one day the all-day events come first."""

    def key(event: CalendarEvent) -> tuple[date, bool, datetime]:
        if isinstance(event.start, datetime):
            local = event.start.astimezone(tz)
            return local.date(), True, local
        return event.start, False, datetime.min.replace(tzinfo=tz)

    return sorted(events, key=key)


def describe_event(event: CalendarEvent, tz: ZoneInfo) -> dict[str, Any]:
    """One event as the model sees it. All-day events carry dates (``end`` is the last day)."""
    described: dict[str, Any]
    if isinstance(event.start, datetime) and isinstance(event.end, datetime):
        start, end = event.start.astimezone(tz), event.end.astimezone(tz)
        described = {
            "title": event.title,
            "all_day": False,
            "date": day_label(start.date()),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "time": f"{clock_label(start)} - {clock_label(end)}",
        }
    else:
        first = event.start if isinstance(event.start, date) else event.start.date()
        last_exclusive = event.end if isinstance(event.end, date) else event.end.date()
        last = last_exclusive - timedelta(days=1)
        described = {
            "title": event.title,
            "all_day": True,
            "date": day_label(first),
            "start": first.isoformat(),
            "end": last.isoformat(),
        }
    described["recurring"] = event.recurring
    described["bot_created"] = event.bot_created
    if event.location:
        described["location"] = event.location
    return described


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


def calendar_unreachable(exc: CalendarError) -> ToolError:
    return ToolError(
        f"Google Calendar is unreachable ({exc.reason}). Tell the user you could not read "
        "their calendar right now; do not guess at their events."
    )


async def list_events(ctx: ToolContext, args: ListEventsInput) -> dict[str, Any]:
    span = resolve_span(ctx, args.when, args.through)
    try:
        found = await ctx.calendar.list_events(span.start, span.end)
    except CalendarError as exc:
        raise calendar_unreachable(exc) from None
    events = [describe_event(e, ctx.tz) for e in sort_events(found.events, ctx.tz)]
    return {
        "range": {"start": span.start.isoformat(), "end_exclusive": span.end.isoformat()},
        "count": len(events),
        "truncated": found.truncated,
        "events": events,
    }


LIST_EVENTS = Tool(
    name="list_events",
    description=(
        "List the user's Google Calendar events (primary calendar) in a day or span, in time "
        "order. Recurring events appear as their single occurrences; all-day events are flagged "
        "all_day. An empty list means nothing is scheduled."
    ),
    input_model=ListEventsInput,
    handler=list_events,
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
    try:
        found = await ctx.calendar.list_events(span.start, span.end, query=args.query.strip())
    except CalendarError as exc:
        raise calendar_unreachable(exc) from None
    events = [describe_event(e, ctx.tz) for e in sort_events(found.events, ctx.tz)]
    return {
        "query": args.query.strip(),
        "range": {"start": span.start.isoformat(), "end_exclusive": span.end.isoformat()},
        "count": len(events),
        "truncated": found.truncated,
        "events": events,
    }


SEARCH_EVENTS = Tool(
    name="search_events",
    description=(
        "Find events by keyword in their title or description, in time order. Use for "
        '"when\'s my dentist appointment?". Searches from now through the next 90 days unless '
        "'when' gives a range. An empty list means no event matches."
    ),
    input_model=SearchEventsInput,
    handler=search_events,
)


async def todays_events(
    calendar: CalendarClient, *, now: datetime, tz: ZoneInfo
) -> list[dict[str, Any]] | None:
    """Today's events described for the prompt; None when Calendar cannot be read."""
    span = resolve_range("today", now=now, tz=tz)
    try:
        found = await calendar.list_events(span.start, span.end)
    except CalendarError:
        return None
    return [describe_event(e, tz) for e in sort_events(found.events, tz)]

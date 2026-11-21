"""Model-facing wording for events and free slots: the tools' results and the system prompt."""

from datetime import date, datetime, timedelta
from typing import Any

from app.core.dates import DateRange
from app.core.free_time import Interval
from app.user_calendar import Event


def day_label(day: date) -> str:
    """ "Friday, Nov 20, 2026": always absolute, so replies can state the date back."""
    return f"{day:%A}, {day:%b} {day.day}, {day.year}"


def clock_label(moment: datetime) -> str:
    hour = moment.hour % 12 or 12
    return f"{hour}:{moment.minute:02d} {'AM' if moment.hour < 12 else 'PM'}"


def describe_event(event: Event) -> dict[str, Any]:
    """One event as the model sees it, in the User Timezone it already carries. All-day events
    carry dates (``end`` is the last day)."""
    described: dict[str, Any]
    if event.all_day:
        described = {
            "title": event.title,
            "all_day": True,
            "date": day_label(event.start.date()),
            "start": event.start.date().isoformat(),
            "end": (event.end.date() - timedelta(days=1)).isoformat(),
        }
    else:
        described = {
            "title": event.title,
            "all_day": False,
            "date": day_label(event.start.date()),
            "start": event.start.isoformat(),
            "end": event.end.isoformat(),
            "time": f"{clock_label(event.start)} - {clock_label(event.end)}",
        }
    described["recurring"] = event.recurring
    described["bot_created"] = event.bot_created
    if event.location:
        described["location"] = event.location
    return described


def describe_events(events: list[Event]) -> list[dict[str, Any]]:
    return [describe_event(e) for e in events]


def describe_slot(slot: Interval) -> dict[str, str]:
    """A free slot (already in the User Timezone) as the model sees it."""
    return {
        "date": day_label(slot.start.date()),
        "start": slot.start.isoformat(),
        "end": slot.end.isoformat(),
        "time": f"{clock_label(slot.start)} - {clock_label(slot.end)}",
    }


def span_text(span: DateRange) -> dict[str, str]:
    """The range a tool looked at, as its result reports it."""
    return {"start": span.start.isoformat(), "end_exclusive": span.end.isoformat()}

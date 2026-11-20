"""Thin Google Calendar client: plain httpx against the REST API, primary calendar only.

One call so far, ``events.list`` with ``singleEvents=true`` (recurring events come back as their
single occurrences) ordered by start. The caller supplies a valid access token; refreshing it is
a later ticket. The token only ever appears in the Authorization header, and no error raised here
carries it or any event content.
"""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import httpx

CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"
MAX_EVENTS = 100


class CalendarError(Exception):
    """Calendar could not be read: a transport error, an HTTP error status or an unusable body.

    ``reason`` is safe to show the model and to log: a status code or an exception class name.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class CalendarEvent:
    """One occurrence. ``start`` and ``end`` are aware datetimes, or dates for an all-day event
    (``end`` is Google's exclusive end: the day after the last day)."""

    id: str
    title: str
    start: datetime | date
    end: datetime | date
    all_day: bool
    recurring: bool
    location: str | None


@dataclass(frozen=True)
class EventList:
    events: list[CalendarEvent]
    truncated: bool  # more events matched than ``MAX_EVENTS``


def _parse_time(value: dict[str, str]) -> datetime | date:
    if "dateTime" in value:
        parsed = datetime.fromisoformat(value["dateTime"])
        if parsed.tzinfo is None:
            raise ValueError("event time has no offset")
        return parsed
    return date.fromisoformat(value["date"])


def _parse_event(raw: dict[str, Any]) -> CalendarEvent:
    start = _parse_time(raw["start"])
    return CalendarEvent(
        id=str(raw["id"]),
        title=str(raw.get("summary") or "(no title)"),
        start=start,
        end=_parse_time(raw["end"]),
        all_day=not isinstance(start, datetime),
        recurring="recurringEventId" in raw,
        location=raw.get("location"),
    )


class CalendarClient:
    def __init__(self, http: httpx.AsyncClient, access_token: str) -> None:
        self._http = http
        self._access_token = access_token

    async def list_events(self, time_min: datetime, time_max: datetime) -> EventList:
        """Events overlapping ``[time_min, time_max)`` (aware datetimes), in start order."""
        if not self._access_token:
            raise CalendarError("no access token")
        try:
            response = await self._http.get(
                f"{CALENDAR_API_BASE}/calendars/primary/events",
                headers={"Authorization": f"Bearer {self._access_token}"},
                params={
                    "timeMin": time_min.isoformat(),
                    "timeMax": time_max.isoformat(),
                    "singleEvents": "true",
                    "orderBy": "startTime",
                    "maxResults": str(MAX_EVENTS),
                },
            )
            response.raise_for_status()
            body = response.json()
            items: list[dict[str, Any]] = body.get("items", [])
            return EventList(
                events=[_parse_event(item) for item in items],
                truncated="nextPageToken" in body,
            )
        except httpx.HTTPStatusError as exc:
            raise CalendarError(f"HTTP {exc.response.status_code}") from None
        except httpx.HTTPError as exc:
            raise CalendarError(type(exc).__name__) from None
        except (ValueError, KeyError, TypeError, AttributeError):
            raise CalendarError("unusable response") from None

"""Thin Google Calendar client: plain httpx against the REST API, primary calendar only.

One call so far, ``events.list`` with ``singleEvents=true`` (recurring events come back as their
single occurrences) ordered by start. The access token comes from a ``TokenSource``, which keeps
it fresh; a 401 triggers one refresh and one retry. The token only ever appears in the
Authorization header, and no error raised here carries it or any event content.
"""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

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


class GoogleAccessLost(Exception):  # noqa: N818 - a state, not an error class of its own
    """Google refused the user's refresh token for good (``invalid_grant``). The stored
    credentials are already gone; the user must link again. Carries no token."""


class TokenSource(Protocol):
    async def access_token(self) -> str | None:
        """A usable access token, refreshed first if it is about to expire; None if there is no
        stored one. Raises ``GoogleAccessLost``, or ``CalendarError`` when refreshing fails."""
        ...

    async def refresh(self) -> str:
        """Refresh now, whatever the stored expiry says; the new access token."""
        ...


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
    def __init__(self, http: httpx.AsyncClient, tokens: TokenSource) -> None:
        self._http = http
        self._tokens = tokens

    async def list_events(self, time_min: datetime, time_max: datetime) -> EventList:
        """Events overlapping ``[time_min, time_max)`` (aware datetimes), in start order."""
        token = await self._tokens.access_token()
        if not token:
            raise CalendarError("no access token")
        params = {
            "timeMin": time_min.isoformat(),
            "timeMax": time_max.isoformat(),
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": str(MAX_EVENTS),
        }
        try:
            response = await self._get(token, params)
            if response.status_code == 401:
                # The token may have been revoked or expired early: refresh once, retry once.
                response = await self._get(await self._tokens.refresh(), params)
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

    async def _get(self, token: str, params: dict[str, str]) -> httpx.Response:
        return await self._http.get(
            f"{CALENDAR_API_BASE}/calendars/primary/events",
            headers={"Authorization": f"Bearer {token}"},
            params=params,
        )

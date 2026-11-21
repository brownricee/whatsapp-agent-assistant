"""Thin Google Calendar client: plain httpx against the REST API, primary calendar only.

Four calls: ``calendars.get`` for the primary calendar's timezone (the User Timezone);
``events.list`` with ``singleEvents=true`` (recurring events come back as their single
occurrences) ordered by start, optionally filtered by ``q``; ``freeBusy`` for the busy intervals
of a range; and ``events.insert``. Every event the bot inserts carries a private extended property
(``BOT_CREATED_PROPERTY``), which is how a Bot-created Event is told from a user-owned one.
The access token comes from a ``TokenSource``, which keeps it fresh; a 401 triggers one refresh and
one retry. The token only ever appears in the Authorization header, and no error raised here
carries it or any event content.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

import httpx

CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"
FREEBUSY_URL = f"{CALENDAR_API_BASE}/freeBusy"
MAX_EVENTS = 100
BOT_CREATED_PROPERTY = "botCreated"  # private extended property, value "true"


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
    bot_created: bool = False  # carries the bot's private marker: a Bot-created Event
    # FreeBusy ignores events shown as Free and ones the owner declined; these mirror that.
    transparent: bool = False
    declined: bool = False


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
        bot_created=raw.get("extendedProperties", {}).get("private", {}).get(BOT_CREATED_PROPERTY)
        == "true",
        transparent=raw.get("transparency") == "transparent",
        declined=any(
            a.get("self") and a.get("responseStatus") == "declined"
            for a in raw.get("attendees", [])
        ),
    )


class CalendarClient:
    def __init__(self, http: httpx.AsyncClient, tokens: TokenSource) -> None:
        self._http = http
        self._tokens = tokens

    async def primary_timezone(self) -> str:
        """The primary calendar's ``timeZone``: the name exactly as Google gave it, which callers
        must still check is a usable IANA zone."""

        def parse(body: dict[str, Any]) -> str:
            name = body["timeZone"]
            if not isinstance(name, str):
                raise TypeError("timeZone is not a string")
            return name

        return await self._call(
            lambda token: self._http.get(
                f"{CALENDAR_API_BASE}/calendars/primary",
                headers={"Authorization": f"Bearer {token}"},
            ),
            parse,
        )

    async def list_events(
        self, time_min: datetime, time_max: datetime, *, query: str | None = None
    ) -> EventList:
        """Events overlapping ``[time_min, time_max)`` (aware datetimes), in start order. A
        ``query`` keeps only events whose title, description or the like contain it (Google's
        ``q``)."""
        params = {
            "timeMin": time_min.isoformat(),
            "timeMax": time_max.isoformat(),
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": str(MAX_EVENTS),
        }
        if query is not None:
            params["q"] = query

        def parse(body: dict[str, Any]) -> EventList:
            items: list[dict[str, Any]] = body.get("items", [])
            return EventList(
                events=[_parse_event(item) for item in items],
                truncated="nextPageToken" in body,
            )

        return await self._call(
            lambda token: self._http.get(
                f"{CALENDAR_API_BASE}/calendars/primary/events",
                headers={"Authorization": f"Bearer {token}"},
                params=params,
            ),
            parse,
        )

    async def free_busy(
        self, time_min: datetime, time_max: datetime
    ) -> list[tuple[datetime, datetime]]:
        """The busy intervals (aware datetimes) of ``[time_min, time_max)`` on the primary
        calendar, in start order. Callers must not assume Google merged them."""
        payload = {
            "timeMin": time_min.isoformat(),
            "timeMax": time_max.isoformat(),
            "items": [{"id": "primary"}],
        }

        def parse(body: dict[str, Any]) -> list[tuple[datetime, datetime]]:
            calendar = body["calendars"]["primary"]
            if calendar.get("errors"):
                raise ValueError("freeBusy reported an error for the calendar")
            busy = [
                (datetime.fromisoformat(b["start"]), datetime.fromisoformat(b["end"]))
                for b in calendar.get("busy", [])
            ]
            if any(start.tzinfo is None or end.tzinfo is None for start, end in busy):
                raise ValueError("busy time has no offset")
            return sorted(busy)

        return await self._call(
            lambda token: self._http.post(
                FREEBUSY_URL, headers={"Authorization": f"Bearer {token}"}, json=payload
            ),
            parse,
        )

    async def insert_event(
        self,
        *,
        title: str,
        start: datetime,
        end: datetime,
        description: str | None = None,
        location: str | None = None,
    ) -> CalendarEvent:
        """Create one event on the primary calendar (aware datetimes), marked as bot-created.
        The new event as Google stored it."""
        payload: dict[str, Any] = {
            "summary": title,
            "start": {"dateTime": start.isoformat()},
            "end": {"dateTime": end.isoformat()},
            "extendedProperties": {"private": {BOT_CREATED_PROPERTY: "true"}},
        }
        if description:
            payload["description"] = description
        if location:
            payload["location"] = location
        return await self._call(
            lambda token: self._http.post(
                f"{CALENDAR_API_BASE}/calendars/primary/events",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            ),
            _parse_event,
        )

    async def _call[T](
        self,
        send: Callable[[str], Awaitable[httpx.Response]],
        parse: Callable[[dict[str, Any]], T],
    ) -> T:
        token = await self._tokens.access_token()
        if not token:
            raise CalendarError("no access token")
        try:
            response = await send(token)
            if response.status_code == 401:
                # The token may have been revoked or expired early: refresh once, retry once.
                response = await send(await self._tokens.refresh())
            response.raise_for_status()
            return parse(response.json())
        except httpx.HTTPStatusError as exc:
            raise CalendarError(f"HTTP {exc.response.status_code}") from None
        except httpx.HTTPError as exc:
            raise CalendarError(type(exc).__name__) from None
        except (ValueError, KeyError, TypeError, AttributeError):
            raise CalendarError("unusable response") from None

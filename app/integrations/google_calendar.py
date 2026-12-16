"""Thin Google Calendar client: plain httpx against the REST API, primary calendar only.

Six calls: ``calendars.get`` for the primary calendar's timezone (the User Timezone);
``events.list`` with ``singleEvents=true`` (recurring events come back as their single
occurrences) ordered by start, optionally filtered by ``q``; ``events.get``; ``events.insert``;
``events.patch``, which on an occurrence's id changes only that occurrence; and
``events.delete``. It is
``UserCalendar``'s private adapter to Google. Every event the bot inserts carries a private
extended property (``BOT_CREATED_PROPERTY``), which is how a Bot-created Event is told from a
user-owned one.
The access token comes from a ``TokenSource``, which keeps it fresh; a 401 triggers one refresh and
one retry. The token only ever appears in the Authorization header, and no error raised here
carries it or any event content.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol
from urllib.parse import quote

import httpx

CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"
MAX_EVENTS = 100
BOT_CREATED_PROPERTY = "botCreated"  # private extended property, value "true"


class CalendarError(Exception):
    """Calendar could not be read: a transport error, an HTTP error status or an unusable body.

    ``reason`` is safe to show the model and to log: a status code or an exception class name.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class CalendarNotFound(CalendarError):  # noqa: N818 - Google's answer, not a failure of ours
    """Google has no such event: it never existed (404) or was deleted (410)."""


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
    # What the Busy rule needs: shown as Free, or declined by the calendar's owner.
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


def _time_field(moment: datetime | date) -> dict[str, str]:
    if isinstance(moment, datetime):
        return {"dateTime": moment.isoformat()}
    return {"date": moment.isoformat()}


def _event_url(event_id: str) -> str:
    return f"{CALENDAR_API_BASE}/calendars/primary/events/{quote(event_id, safe='')}"


def _parse_live_event(raw: dict[str, Any]) -> CalendarEvent:
    """An event as ``events.get`` returns it; Google may still return a deleted one, as
    ``status: cancelled``, which counts as no event."""
    if raw.get("status") == "cancelled":
        raise CalendarNotFound("cancelled")
    return _parse_event(raw)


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

    async def insert_event(
        self,
        *,
        title: str,
        start: datetime | date,
        end: datetime | date,
        description: str | None = None,
        location: str | None = None,
        transparent: bool = False,
    ) -> CalendarEvent:
        """Create one event on the primary calendar, marked as bot-created: timed (aware
        datetimes) or all-day (dates, ``end`` exclusive as in Google); ``transparent`` shows it
        as Free. The new event as Google stored it."""
        payload: dict[str, Any] = {
            "summary": title,
            "start": _time_field(start),
            "end": _time_field(end),
            "extendedProperties": {"private": {BOT_CREATED_PROPERTY: "true"}},
        }
        if transparent:
            payload["transparency"] = "transparent"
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

    async def get_event(self, event_id: str) -> CalendarEvent | None:
        """One event by id (an occurrence's id for one occurrence); None if there is none
        (never existed, deleted, or returned as cancelled)."""
        url = _event_url(event_id)
        try:
            return await self._call(
                lambda token: self._http.get(url, headers={"Authorization": f"Bearer {token}"}),
                _parse_live_event,
            )
        except CalendarNotFound:
            return None

    async def patch_event(
        self,
        event_id: str,
        *,
        title: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        description: str | None = None,
        location: str | None = None,
    ) -> CalendarEvent:
        """Change the given fields of one event (aware datetimes); the rest, the bot's marker
        among them, stay as they are. The event as Google stored it."""
        payload: dict[str, Any] = {}
        if title is not None:
            payload["summary"] = title
        if start is not None:
            payload["start"] = {"dateTime": start.isoformat()}
        if end is not None:
            payload["end"] = {"dateTime": end.isoformat()}
        if description is not None:
            payload["description"] = description
        if location is not None:
            payload["location"] = location
        url = _event_url(event_id)
        return await self._call(
            lambda token: self._http.patch(
                url, headers={"Authorization": f"Bearer {token}"}, json=payload
            ),
            _parse_event,
        )

    async def delete_event(self, event_id: str) -> bool:
        """Delete one event (an occurrence's id deletes only that occurrence): True if deleted,
        False if there was none (never existed, or already deleted)."""
        url = _event_url(event_id)
        try:
            await self._call(
                lambda token: self._http.delete(url, headers={"Authorization": f"Bearer {token}"}),
                lambda body: None,
            )
        except CalendarNotFound:
            return False
        return True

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
            if response.status_code in (404, 410):  # never existed, or deleted
                raise CalendarNotFound(f"HTTP {response.status_code}")
            response.raise_for_status()
            return parse(response.json() if response.content else {})
        except httpx.HTTPStatusError as exc:
            raise CalendarError(f"HTTP {exc.response.status_code}") from None
        except httpx.HTTPError as exc:
            raise CalendarError(type(exc).__name__) from None
        except (ValueError, KeyError, TypeError, AttributeError):
            raise CalendarError("unusable response") from None

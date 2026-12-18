"""An in-memory Google Calendar for the evals, served through ``httpx.MockTransport``.

The evals run in the worker image, without the test suite, so this lives here rather than in
``tests/fakes.py``. It answers the primary calendar's ``calendars.get`` (its timezone) and
``events`` list (overlap with ``[timeMin, timeMax)``, ``q`` on title and description,
``maxResults``), get, insert, patch and delete the way Google does, for any bearer token. Any
other request is answered 404, so nothing reaches the real Google.
"""

import json
import re
from datetime import UTC, date, datetime, time
from typing import Any

import httpx

CALENDAR_PRIMARY_URL = "https://www.googleapis.com/calendar/v3/calendars/primary"
CALENDAR_EVENTS_URL = f"{CALENDAR_PRIMARY_URL}/events"
_ONE_EVENT = re.compile(rf"^{re.escape(CALENDAR_EVENTS_URL)}/([^/?]+)$")


def _event_time(value: dict[str, str], zone_of: datetime) -> datetime:
    if "dateTime" in value:
        return datetime.fromisoformat(value["dateTime"])
    return datetime.combine(date.fromisoformat(value["date"]), time(0), tzinfo=zone_of.tzinfo)


def _error(status: int) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": status}})


class FakeCalendar:
    def __init__(self, events: list[dict[str, Any]], *, time_zone: str) -> None:
        """``events`` as in the seed fixture: ``id``, ``summary``, ISO ``start`` and ``end``,
        optional ``bot_created``."""
        self.time_zone = time_zone
        self.events: list[dict[str, Any]] = [self._google_event(e) for e in events]
        self._created = 0

    def _google_event(self, seeded: dict[str, Any]) -> dict[str, Any]:
        event: dict[str, Any] = {
            "id": seeded["id"],
            "summary": seeded["summary"],
            "start": {"dateTime": seeded["start"], "timeZone": self.time_zone},
            "end": {"dateTime": seeded["end"], "timeZone": self.time_zone},
        }
        if seeded.get("bot_created"):
            event["extendedProperties"] = {"private": {"botCreated": "true"}}
        return event

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url.copy_with(query=None))
        if url == CALENDAR_PRIMARY_URL and request.method == "GET":
            return httpx.Response(200, json={"id": "primary", "timeZone": self.time_zone})
        if url == CALENDAR_EVENTS_URL and request.method == "GET":
            return self._list(request)
        if url == CALENDAR_EVENTS_URL and request.method == "POST":
            return self._insert(request)
        if (match := _ONE_EVENT.match(url)) is not None:
            event = next((e for e in self.events if e["id"] == match.group(1)), None)
            if event is None:
                return _error(404)
            if request.method == "GET":
                return httpx.Response(200, json=event)
            if request.method == "PATCH":
                event.update(json.loads(request.content))
                return httpx.Response(200, json=event)
            if request.method == "DELETE":
                self.events.remove(event)
                return httpx.Response(204)
        return _error(404)

    def _insert(self, request: httpx.Request) -> httpx.Response:
        self._created += 1
        event = {**json.loads(request.content), "id": f"created_{self._created}"}
        self.events.append(event)
        return httpx.Response(200, json=event)

    def _list(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        time_min = datetime.fromisoformat(params["timeMin"])
        time_max = datetime.fromisoformat(params["timeMax"])
        found = [
            e
            for e in self.events
            if _event_time(e["start"], time_min) < time_max
            and _event_time(e["end"], time_min) > time_min
        ]
        if (q := params.get("q")) is not None:
            needle = q.lower()
            found = [
                e
                for e in found
                if needle in e.get("summary", "").lower()
                or needle in e.get("description", "").lower()
            ]
        found.sort(key=lambda e: _event_time(e["start"], time_min).astimezone(UTC))
        page: dict[str, Any] = {"kind": "calendar#events", "items": found}
        limit = int(params.get("maxResults", "250"))
        if len(found) > limit:
            page = {**page, "items": found[:limit], "nextPageToken": "page-2"}
        return httpx.Response(200, json=page)

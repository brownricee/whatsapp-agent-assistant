"""External services as fakes behind respx: the Anthropic Messages API, Google Calendar and Voyage
AI embeddings.

All register on a respx router (the ``graph`` fixture), so a request to anything unmocked fails
the test and no real call can be made. ``ScriptedAnthropic`` answers from a script and records
every request body; ``FakeCalendar`` is a stateful in-memory calendar (the primary calendar's
timezone, events list with ``q`` search and ``maxResults``, get, insert, patch and delete; later
tickets extend it with more writes); ``FakeVoyage`` gives deterministic embeddings.
"""

import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import httpx

from tests.support import GOOGLE_TOKEN_URL

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
CALENDAR_PRIMARY_URL = "https://www.googleapis.com/calendar/v3/calendars/primary"
CALENDAR_EVENTS_URL = f"{CALENDAR_PRIMARY_URL}/events"

Reply = tuple[int, dict[str, Any]]  # an HTTP status and its JSON body
# A scripted reply, or one made from the request it answers (to echo an id a tool returned).
ScriptedReply = Reply | Callable[[dict[str, Any]], Reply]


def _message(content: list[dict[str, Any]], stop_reason: str) -> Reply:
    return 200, {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def say(text: str) -> Reply:
    """The model's final text reply."""
    return _message([text_block(text)], "end_turn")


def call_tool(name: str, tool_input: dict[str, Any], tool_id: str = "toolu_1") -> Reply:
    """The model asking for one tool call."""
    return _message([tool_use_block(name, tool_input, tool_id)], "tool_use")


def thinking(text: str, signature: str = "sig_1") -> dict[str, Any]:
    """A ``thinking`` block, for ``turn``."""
    return {"type": "thinking", "thinking": text, "signature": signature}


def redacted_thinking(data: str) -> dict[str, Any]:
    """A ``redacted_thinking`` block, for ``turn``."""
    return {"type": "redacted_thinking", "data": data}


def text_block(text: str) -> dict[str, Any]:
    """A ``text`` block, for ``turn``."""
    return {"type": "text", "text": text}


def tool_use_block(
    name: str, tool_input: dict[str, Any], tool_id: str = "toolu_1"
) -> dict[str, Any]:
    """A ``tool_use`` block, for ``turn``."""
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}


def turn(*blocks: dict[str, Any], stop_reason: str | None = None) -> Reply:
    """A reply holding ``blocks`` in order. ``stop_reason`` defaults to ``tool_use`` when a
    block is a tool call, else ``end_turn``; pass ``max_tokens`` for a cut-off reply."""
    if stop_reason is None:
        stop_reason = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
    return _message(list(blocks), stop_reason)


def with_usage(reply: Reply, **usage: int) -> Reply:
    """``reply`` reporting other usage, e.g. ``cache_read_input_tokens``."""
    status, body = reply
    return status, {**body, "usage": {**body["usage"], **usage}}


def system_text(request: dict[str, Any]) -> str:
    """The system prompt of a recorded request, its blocks joined as the model reads them."""
    system = request["system"]
    if isinstance(system, str):
        return system
    return "\n\n".join(block["text"] for block in system)


def anthropic_error(status: int = 500) -> Reply:
    return status, {"type": "error", "error": {"type": "api_error", "message": "boom"}}


def tool_result(request: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """The JSON a tool returned, as the model saw it in the last user message of ``request``."""
    block = request["messages"][-1]["content"][index]
    assert block["type"] == "tool_result"
    result: dict[str, Any] = json.loads(block["content"])
    return result


class ScriptedAnthropic:
    """The Messages API: replies come from a script in order; every request body is recorded."""

    def __init__(self, mock: Any) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []
        self._script: list[ScriptedReply] = []
        self._repeat: Reply | None = None
        self._echo = False
        mock.post(ANTHROPIC_URL).mock(side_effect=self._respond)

    def script(
        self, replies: Sequence[ScriptedReply], *, then_forever: Reply | None = None
    ) -> None:
        """The next replies, in order; after them ``then_forever`` repeats (default: fail). A
        reply may be a function of the request body it answers."""
        self._script = list(replies)
        self._repeat = then_forever

    def echo(self) -> None:
        """Reply to every request with the text of the user's message, whatever it is."""
        self._echo = True

    def _respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(request.headers)
        if self._echo:
            status, payload = say(body["messages"][-1]["content"])
        elif self._script:
            reply = self._script.pop(0)
            status, payload = reply(body) if callable(reply) else reply
        elif self._repeat is not None:
            status, payload = self._repeat
        else:
            raise AssertionError("the agent made an Anthropic request the script has no reply for")
        return httpx.Response(status, json=payload)


def _event_time(value: dict[str, str], zone_of: datetime) -> datetime:
    if "dateTime" in value:
        return datetime.fromisoformat(value["dateTime"])
    return datetime.combine(date.fromisoformat(value["date"]), time(0), tzinfo=zone_of.tzinfo)


class FakeCalendar:
    """An in-memory primary calendar answering ``events.list`` the way Google does.

    It insists on ``singleEvents=true`` and ``orderBy=startTime``, answers 401 to any bearer token
    but ``access_token`` (so a test can expire it), returns only events overlapping
    ``[timeMin, timeMax)``, filters on ``q`` (case-insensitive substring of the title or
    description), returns at most ``maxResults`` with a ``nextPageToken`` when more matched, and
    records every requested range and ``q``. ``calendars.get('primary')`` answers with
    ``time_zone`` (the User Timezone); ``fail_with`` fails every route and ``failing_inserts``
    fails chosen ``events.insert`` calls.
    """

    def __init__(self, mock: Any, access_token: str) -> None:
        self.events: list[dict[str, Any]] = []
        self.ranges: list[tuple[str, str]] = []  # every events.list range
        self.queries: list[str | None] = []  # the ``q`` of every events.list, in order
        self.fail_with: int | None = None
        self.access_token = access_token  # the one token it accepts; others get a 401
        self.tokens_seen: list[str] = []  # the bearer token of every request, in order
        self.inserts: list[dict[str, Any]] = []  # the body of every events.insert, in order
        self.insert_attempts = 0  # events.insert calls, failed ones included
        self.failing_inserts: set[int] = set()  # attempt numbers (1-based) answered with a 500
        self.patches: list[tuple[str, dict[str, Any]]] = []  # (id, body) of every events.patch
        self.time_zone = "America/Chicago"  # the primary calendar's timeZone
        self.deletes: list[str] = []  # the event id of every events.delete, in order
        self._deleted: set[str] = set()  # ids deleted here: Google answers 410 Gone for those
        mock.get(CALENDAR_PRIMARY_URL).mock(side_effect=self._get_primary)
        mock.get(CALENDAR_EVENTS_URL).mock(side_effect=self._list)
        mock.post(CALENDAR_EVENTS_URL).mock(side_effect=self._insert)
        one_event = rf"^{re.escape(CALENDAR_EVENTS_URL)}/[^/?]+"
        mock.get(url__regex=one_event).mock(side_effect=self._get)
        mock.patch(url__regex=one_event).mock(side_effect=self._patch)
        mock.delete(url__regex=one_event).mock(side_effect=self._delete)

    def add_event(
        self,
        event_id: str,
        summary: str,
        start: datetime,
        end: datetime,
        *,
        location: str | None = None,
        description: str | None = None,
        recurring_event_id: str | None = None,
        bot_created: bool = False,
        transparent: bool = False,
        declined: bool = False,
    ) -> None:
        event: dict[str, Any] = {
            "id": event_id,
            "summary": summary,
            "start": {"dateTime": start.isoformat(), "timeZone": "America/Chicago"},
            "end": {"dateTime": end.isoformat(), "timeZone": "America/Chicago"},
        }
        if location:
            event["location"] = location
        if description:
            event["description"] = description
        if recurring_event_id:
            event["recurringEventId"] = recurring_event_id
        if transparent:
            event["transparency"] = "transparent"  # shown as Free
        if declined:
            event["attendees"] = [{"self": True, "responseStatus": "declined"}]
        if bot_created:
            event["extendedProperties"] = {"private": {"botCreated": "true"}}
        self.events.append(event)

    def add_all_day(
        self,
        event_id: str,
        summary: str,
        day: date,
        *,
        transparent: bool = False,
        declined: bool = False,
    ) -> None:
        event: dict[str, Any] = {
            "id": event_id,
            "summary": summary,
            "start": {"date": day.isoformat()},
            "end": {"date": (day + timedelta(days=1)).isoformat()},  # exclusive, as in Google
        }
        if transparent:
            event["transparency"] = "transparent"  # shown as Free
        if declined:
            event["attendees"] = [{"self": True, "responseStatus": "declined"}]
        self.events.append(event)

    def add_weekly(
        self,
        base_id: str,
        summary: str,
        start: datetime,
        end: datetime,
        *,
        weeks: int,
        bot_created: bool = False,
    ) -> None:
        """A weekly series, stored as the single occurrences ``singleEvents=true`` would return."""
        for n in range(weeks):
            shift = timedelta(weeks=n)
            self.add_event(
                f"{base_id}_{n}",
                summary,
                start + shift,
                end + shift,
                recurring_event_id=base_id,
                bot_created=bot_created,
            )

    def cancel(self, event_id: str) -> None:
        """Delete an event as Google often leaves it: gone from ``events.list``, but still
        answered by ``events.get`` (200, ``status: cancelled``); deleting it again is 410 Gone."""
        [event] = [e for e in self.events if e["id"] == event_id]
        event["status"] = "cancelled"

    def _unauthorized(self, request: httpx.Request) -> httpx.Response | None:
        token = request.headers["Authorization"].removeprefix("Bearer ")
        self.tokens_seen.append(token)
        if token != self.access_token:
            return httpx.Response(401, json={"error": {"code": 401, "status": "UNAUTHENTICATED"}})
        return None

    def _overlapping(self, time_min: datetime, time_max: datetime) -> list[dict[str, Any]]:
        return [
            e
            for e in self.events
            if e.get("status") != "cancelled"  # Google lists none without showDeleted
            and _event_time(e["start"], time_min) < time_max
            and _event_time(e["end"], time_min) > time_min
        ]

    def _get_primary(self, request: httpx.Request) -> httpx.Response:
        if (denied := self._unauthorized(request)) is not None:
            return denied
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"error": {"code": self.fail_with}})
        return httpx.Response(
            200,
            json={
                "kind": "calendar#calendar",
                "id": "owner@example.com",
                "summary": "owner@example.com",
                "timeZone": self.time_zone,
            },
        )

    def _insert(self, request: httpx.Request) -> httpx.Response:
        if (denied := self._unauthorized(request)) is not None:
            return denied
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"error": {"code": self.fail_with}})
        self.insert_attempts += 1
        if self.insert_attempts in self.failing_inserts:
            return httpx.Response(500, json={"error": {"code": 500}})
        body = json.loads(request.content)
        self.inserts.append(body)
        event = {**body, "id": f"created_{len(self.inserts)}"}
        self.events.append(event)
        return httpx.Response(200, json=event)

    def _find(self, request: httpx.Request) -> dict[str, Any] | None:
        event_id = request.url.path.rsplit("/", 1)[-1]
        return next((e for e in self.events if e["id"] == event_id), None)

    def _get(self, request: httpx.Request) -> httpx.Response:
        if (denied := self._unauthorized(request)) is not None:
            return denied
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"error": {"code": self.fail_with}})
        if (event := self._find(request)) is None:
            return httpx.Response(404, json={"error": {"code": 404, "message": "Not Found"}})
        return httpx.Response(200, json=event)

    def _patch(self, request: httpx.Request) -> httpx.Response:
        """Google's patch: the body's top-level fields replace the event's. An occurrence of a
        recurring event is its own event here (as ``singleEvents=true`` lists it), so patching
        one changes no other."""
        if (denied := self._unauthorized(request)) is not None:
            return denied
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"error": {"code": self.fail_with}})
        if (event := self._find(request)) is None:
            return httpx.Response(404, json={"error": {"code": 404, "message": "Not Found"}})
        body = json.loads(request.content)
        self.patches.append((event["id"], body))
        event.update(body)
        return httpx.Response(200, json=event)

    def _delete(self, request: httpx.Request) -> httpx.Response:
        """Google's delete: 204, then 410 Gone for an id deleted before, 404 for one never seen."""
        if (denied := self._unauthorized(request)) is not None:
            return denied
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"error": {"code": self.fail_with}})
        event_id = request.url.path.rsplit("/", 1)[-1]
        self.deletes.append(event_id)
        if (event := self._find(request)) is None or event.get("status") == "cancelled":
            status = 410 if event_id in self._deleted or event is not None else 404
            return httpx.Response(status, json={"error": {"code": status}})
        self.events.remove(event)
        self._deleted.add(event_id)
        return httpx.Response(204)

    def _list(self, request: httpx.Request) -> httpx.Response:
        if (denied := self._unauthorized(request)) is not None:
            return denied
        params = request.url.params
        assert params["singleEvents"] == "true"
        assert params["orderBy"] == "startTime"
        self.ranges.append((params["timeMin"], params["timeMax"]))
        self.queries.append(params.get("q"))
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"error": {"code": self.fail_with}})
        time_min = datetime.fromisoformat(params["timeMin"])
        time_max = datetime.fromisoformat(params["timeMax"])
        found = self._overlapping(time_min, time_max)
        if (q := params.get("q")) is not None:
            needle = q.lower()
            found = [
                e
                for e in found
                if needle in e["summary"].lower() or needle in e.get("description", "").lower()
            ]
        found.sort(key=lambda e: _event_time(e["start"], time_min).astimezone(UTC))
        page: dict[str, Any] = {"kind": "calendar#events", "items": found}
        if len(found) > (limit := int(params["maxResults"])):
            page = {**page, "items": found[:limit], "nextPageToken": "page-2"}
        return httpx.Response(200, json=page)


class FakeGoogleTokens:
    """Google's token endpoint for the refresh grant: hands out ``new_token`` for the right
    refresh token, or ``invalid_grant`` once ``revoke()`` is called. Records every form body."""

    def __init__(self, mock: Any, refresh_token: str, new_token: str) -> None:
        self.forms: list[dict[str, str]] = []
        self.new_token = new_token
        self._refresh_token = refresh_token
        self._revoked = False
        mock.post(GOOGLE_TOKEN_URL).mock(side_effect=self._respond)

    def revoke(self) -> None:
        self._revoked = True

    def _respond(self, request: httpx.Request) -> httpx.Response:
        form = dict(httpx.QueryParams(request.content.decode()))
        self.forms.append(form)
        if self._revoked or form.get("refresh_token") != self._refresh_token:
            return httpx.Response(
                400, json={"error": "invalid_grant", "error_description": "Token has been revoked."}
            )
        return httpx.Response(
            200,
            json={
                "access_token": self.new_token,
                "expires_in": 3599,
                "scope": "calendar",
                "token_type": "Bearer",
            },
        )


GRAPH_BASE = "https://graph.facebook.com/v21.0"
MEDIA_CDN = "https://lookaside.fbsbx.com/whatsapp_business/attachments"


class FakeWhatsAppMedia:
    """The Graph media API: ``GET /<media id>`` answers with a download URL, and that URL serves
    the file's bytes. Both insist on the WhatsApp access token. Records every media id asked for.
    """

    def __init__(self, mock: Any, access_token: str) -> None:
        self.files: dict[str, bytes] = {}
        self.asked: list[str] = []
        self._token = access_token
        mock.get(url__regex=rf"^{re.escape(GRAPH_BASE)}/\d+$").mock(side_effect=self._lookup)
        mock.get(url__startswith=MEDIA_CDN).mock(side_effect=self._download)

    def serve(self, media_id: str, content: bytes) -> None:
        self.files[media_id] = content

    def _authorized(self, request: httpx.Request) -> bool:
        return bool(request.headers.get("Authorization") == f"Bearer {self._token}")

    def _lookup(self, request: httpx.Request) -> httpx.Response:
        if not self._authorized(request):
            return httpx.Response(401, json={"error": {"code": 190}})
        media_id = request.url.path.rsplit("/", 1)[-1]
        self.asked.append(media_id)
        if media_id not in self.files:
            return httpx.Response(404, json={"error": {"code": 100}})
        return httpx.Response(
            200,
            json={
                "id": media_id,
                "url": f"{MEDIA_CDN}/?mid={media_id}",
                "mime_type": "application/pdf",
                "file_size": len(self.files[media_id]),
            },
        )

    def _download(self, request: httpx.Request) -> httpx.Response:
        if not self._authorized(request):
            return httpx.Response(401)
        return httpx.Response(200, content=self.files[request.url.params["mid"]])


VOYAGE_URL = "https://api.voyageai.com/v1/embeddings"
VOYAGE_DIM = 1024
_NOISE_FROM = 512  # the shared axis and topic axes below this, hashed noise from here up
_SHARED = 0.13  # on axis 0 for every text: unrelated texts are about 0.2 alike, as real ones are
_NOISE = 0.02


class FakeVoyage:
    """Voyage AI's embeddings endpoint with deterministic vectors that a test can make similar.

    ``relate(*phrases)`` adds a topic: every text containing any of the phrases (ignoring case)
    gets 1.0 on that topic's axis, so "what if I submit after the due date?" and "late work" can
    be made neighbours (cosine similarity about 0.9). Every text also gets small noise from a hash
    of it, so each text has its own vector, and a small value on one shared axis, so texts with no
    topic in common are about 0.2 alike (real embeddings of unrelated texts are not orthogonal
    either) and a text with a topic and one without are under 0.1 alike. Vectors are unit length,
    as Voyage's are.
    Insists on the Bearer key and on ``output_dimension``; ``fail_with`` answers every request
    with that status. Records every request body.
    """

    def __init__(self, mock: Any, api_key: str) -> None:
        self.requests: list[dict[str, Any]] = []
        self.fail_with: int | None = None
        self._key = api_key
        self._topics: list[tuple[str, ...]] = []
        mock.post(VOYAGE_URL).mock(side_effect=self._respond)

    def relate(self, *phrases: str) -> None:
        self._topics.append(tuple(p.lower() for p in phrases))

    @property
    def documents(self) -> list[str]:
        """Every text embedded as a document, in order."""
        return [t for r in self.requests if r["input_type"] == "document" for t in r["input"]]

    def vector(self, text: str) -> list[float]:
        lowered = text.lower()
        values = [0.0] * VOYAGE_DIM
        values[0] = _SHARED
        for axis, phrases in enumerate(self._topics, start=1):
            if any(p in lowered for p in phrases):
                values[axis] = 1.0
        noise = random.Random(hashlib.sha256(text.encode()).digest())  # noqa: S311
        for axis in range(_NOISE_FROM, VOYAGE_DIM):
            values[axis] = noise.uniform(-_NOISE, _NOISE)
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values]

    def _respond(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") != f"Bearer {self._key}":
            return httpx.Response(401, json={"detail": "Provided API key is invalid."})
        body = json.loads(request.content)
        self.requests.append(body)
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"detail": "boom"})
        assert body["output_dimension"] == VOYAGE_DIM
        assert body["input_type"] in {"document", "query"}
        data = [
            {"object": "embedding", "embedding": self.vector(text), "index": i}
            for i, text in enumerate(body["input"])
        ]
        tokens = sum(len(text.split()) for text in body["input"])
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": body["model"],
                "usage": {"total_tokens": tokens},
            },
        )

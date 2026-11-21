"""Creating events through the worker: "add CS 429 study session Thursday 7-9pm", end to end.

Same harness as the search tests: real Postgres and Redis, a scripted model and a stateful fake
Calendar. The clock is fixed: Thursday 2026-11-19, 10:00 in Chicago (CST, UTC-6).
"""

from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine

from app.worker import process_message
from tests.fakes import FakeCalendar, ScriptedAnthropic, call_tool, say, tool_result
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2026, 11, 19, 10, 0, tzinfo=CHICAGO)


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 11, day, hour, minute, tzinfo=CHICAGO)


async def _ask(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], body: str
) -> None:
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    inbound_id = await receive_text(client, db, "wamid.IN1", body)
    await process_message(worker_ctx, str(inbound_id))


STUDY = {"title": "CS 429 study session", "start": "Thursday 7pm", "end": "Thursday 9pm"}


async def test_add_study_session_creates_one_marked_event_and_confirms_the_absolute_date(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Added CS 429 study session on Thursday, Nov 19, 2026 from 7:00 PM to 9:00 PM."
    model.script([call_tool("create_event", STUDY), say(reply)])

    await _ask(client, db, worker_ctx, "add CS 429 study session Thursday 7-9pm")

    assert sent_bodies(send) == [reply]
    assert len(calendar.events) == 1
    event = calendar.events[0]
    assert event["summary"] == "CS 429 study session"
    assert event["start"]["dateTime"] == "2026-11-19T19:00:00-06:00"
    assert event["end"]["dateTime"] == "2026-11-19T21:00:00-06:00"
    assert event["extendedProperties"]["private"]["botCreated"] == "true"
    result = tool_result(model.requests[1])
    assert result["created"] is True
    assert result["event"]["date"] == "Thursday, Nov 19, 2026"
    assert result["event"]["time"] == "7:00 PM - 9:00 PM"
    assert result["event"]["bot_created"] is True
    assert "assumed" not in result


async def test_start_only_creates_a_one_hour_event_and_says_it_assumed_that(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    coffee = {"title": "Coffee", "start": "Friday 3pm", "description": "w/ Sam", "location": "Mo's"}
    model.script([call_tool("create_event", coffee), say("Added, assuming 1 hour.")])

    await _ask(client, db, worker_ctx, "coffee Friday 3pm")

    event = calendar.events[0]
    assert event["start"]["dateTime"] == "2026-11-20T15:00:00-06:00"
    assert event["end"]["dateTime"] == "2026-11-20T16:00:00-06:00"
    assert (event["description"], event["location"]) == ("w/ Sam", "Mo's")
    result = tool_result(model.requests[1])
    assert "1 hour" in result["assumed"]
    assert result["event"]["time"] == "3:00 PM - 4:00 PM"


async def test_a_conflicting_create_changes_nothing_and_names_the_clashing_event(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("e1", "Study group", at(19, 18, 30), at(19, 19, 30))
    before = [dict(e) for e in calendar.events]
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "That clashes with Study group, 6:30 PM - 7:30 PM. Book it anyway?"
    model.script([call_tool("create_event", STUDY), say(reply)])

    await _ask(client, db, worker_ctx, "add CS 429 study session Thursday 7-9pm")

    assert sent_bodies(send) == [reply]
    assert calendar.events == before
    result = tool_result(model.requests[1])
    assert result["created"] is False
    assert [(c["title"], c["time"]) for c in result["conflicts"]] == [
        ("Study group", "6:30 PM - 7:30 PM")
    ]


async def test_free_marked_and_declined_events_are_not_conflicts(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_all_day("h1", "Reading day", date(2026, 11, 19), transparent=True)
    calendar.add_event("d1", "Club meeting", at(19, 18, 30), at(19, 19, 30), declined=True)
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("create_event", STUDY), say("Added.")])

    await _ask(client, db, worker_ctx, "add CS 429 study session Thursday 7-9pm")

    assert tool_result(model.requests[1])["created"] is True
    assert [e["summary"] for e in calendar.events] == [
        "Reading day",
        "Club meeting",
        "CS 429 study session",
    ]


async def test_a_busy_all_day_event_is_a_conflict_and_free_ones_are_not_named(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_all_day("b1", "Conference", date(2026, 11, 19))
    calendar.add_all_day("h1", "Reading day", date(2026, 11, 19), transparent=True)
    calendar.add_event("d1", "Club meeting", at(19, 18, 30), at(19, 19, 30), declined=True)
    before = [dict(e) for e in calendar.events]
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("create_event", STUDY), say("That clashes with Conference.")])

    await _ask(client, db, worker_ctx, "add CS 429 study session Thursday 7-9pm")

    assert calendar.events == before
    result = tool_result(model.requests[1])
    assert result["created"] is False
    assert [c["title"] for c in result["conflicts"]] == ["Conference"]


async def test_back_to_back_events_do_not_conflict(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("e1", "Class", at(19, 17), at(19, 19))
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("create_event", STUDY), say("Added.")])

    await _ask(client, db, worker_ctx, "add study Thursday 7-9pm")

    assert len(calendar.events) == 2


async def test_allow_conflicts_creates_the_overlapping_event(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("e1", "Study group", at(19, 18, 30), at(19, 19, 30))
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("create_event", {**STUDY, "allow_conflicts": True}), say("Booked.")])

    await _ask(client, db, worker_ctx, "yes, book it anyway")

    assert [e["summary"] for e in calendar.events] == ["Study group", "CS 429 study session"]
    assert tool_result(model.requests[1])["created"] is True


async def test_listing_and_searching_flag_bot_created_events(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("mine", "Dentist", at(20, 9), at(20, 10))
    calendar.add_event("bot", "Dentist prep", at(20, 11), at(20, 12), bot_created=True)
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [
            call_tool("list_events", {"when": "friday"}, "toolu_1"),
            call_tool("search_events", {"query": "dentist"}, "toolu_2"),
            say("ok"),
        ]
    )

    await _ask(client, db, worker_ctx, "what's on Friday?")

    listed = tool_result(model.requests[1])["events"]
    searched = tool_result(model.requests[2])["events"]
    for events in (listed, searched):
        assert [(e["title"], e["bot_created"]) for e in events] == [
            ("Dentist", False),
            ("Dentist prep", True),
        ]


@pytest.mark.parametrize(
    "bad",
    [
        {"title": "A", "start": "Friday 3pm", "end": "Friday 2pm"},
        {"title": "A", "start": "not a time"},
        {"title": "   ", "start": "Friday 3pm"},
    ],
)
async def test_unusable_requests_create_nothing_and_tell_the_model_why(
    bad: dict[str, Any],
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("create_event", bad), say("Sorry.")])

    await _ask(client, db, worker_ctx, "add things")

    assert calendar.events == []
    assert "error" in tool_result(model.requests[1])


@pytest.mark.parametrize(
    "bulk",
    [
        {"title": "A", "start": ["Friday 1pm", "Friday 3pm"]},
        {"title": ["A", "B"], "start": ["Friday 1pm", "Friday 3pm"]},
    ],
)
async def test_multiple_events_in_one_call_are_refused_with_the_bulk_route_named(
    bulk: dict[str, Any],
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("create_event", bulk), say("x")])

    await _ask(client, db, worker_ctx, "add two things")

    assert calendar.events == []
    assert "one event per call" in tool_result(model.requests[1])["error"]

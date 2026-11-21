"""Search and availability through the worker: "when's my dentist appointment?", "am I free Friday
after 3?" and "find me 2 free hours this weekend", end to end.

Same harness as the agent tests: real Postgres and Redis, a scripted model and a stateful fake
Calendar. The clock is fixed: Thursday 2026-11-19, 10:00 in Chicago (CST, UTC-6).
"""

from datetime import UTC, datetime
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


async def test_whens_my_dentist_appointment_returns_its_date_and_time(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("e1", "Dentist appointment", at(24, 14), at(24, 15))
    calendar.add_event("e2", "CS 429 lecture", at(24, 9), at(24, 10))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Your dentist appointment is Tuesday, Nov 24 at 2:00 PM."
    model.script([call_tool("search_events", {"query": "dentist"}), say(reply)])

    await _ask(client, db, worker_ctx, "when's my dentist appointment?")

    assert sent_bodies(send) == [reply]
    # The first events.list is the system prompt's "today"; the search is the one after it.
    assert calendar.queries[1:] == ["dentist"]
    # The default range: now through the next 90 days.
    assert calendar.ranges[1:] == [("2026-11-19T10:00:00-06:00", "2027-02-17T10:00:00-06:00")]
    result = tool_result(model.requests[1])
    assert result["count"] == 1
    assert result["events"][0]["title"] == "Dentist appointment"
    assert result["events"][0]["date"] == "Tuesday, Nov 24, 2026"
    assert result["events"][0]["time"] == "2:00 PM - 3:00 PM"


async def test_search_matches_descriptions_and_lists_several_matches_in_time_order(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("late", "Dentist: cleaning", at(30, 9), at(30, 10))
    calendar.add_event("early", "Checkup", at(24, 14), at(24, 15), description="Dr. Lee, dentist")
    calendar.add_event("other", "Lunch", at(24, 12), at(24, 13))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Two matches: Tue Nov 24 2:00 PM Checkup, Mon Nov 30 9:00 AM Dentist: cleaning."
    model.script([call_tool("search_events", {"query": "DENTIST"}), say(reply)])

    await _ask(client, db, worker_ctx, "any dentist stuff coming up?")

    assert sent_bodies(send) == [reply]
    result = tool_result(model.requests[1])
    assert [e["title"] for e in result["events"]] == ["Checkup", "Dentist: cleaning"]
    assert result["count"] == 2


async def test_no_match_is_an_empty_result_and_the_scripted_reply_says_so(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("e1", "Lunch", at(24, 12), at(24, 13))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "I couldn't find anything matching dentist in the next 90 days."
    model.script([call_tool("search_events", {"query": "dentist"}), say(reply)])

    await _ask(client, db, worker_ctx, "when's my dentist appointment?")

    assert sent_bodies(send) == [reply]
    result = tool_result(model.requests[1])
    assert (result["count"], result["events"]) == (0, [])


async def test_an_explicit_range_replaces_the_90_day_default(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [call_tool("search_events", {"query": "dentist", "when": "next week"}), say("none")]
    )

    await _ask(client, db, worker_ctx, "dentist next week?")

    assert calendar.ranges[1:] == [("2026-11-23T00:00:00-06:00", "2026-11-30T00:00:00-06:00")]


async def test_am_i_free_friday_after_3_says_yes_with_no_conflict(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("morning", "CS 429 lecture", at(20, 9), at(20, 10, 15))  # before 3pm
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Yes, you're free Friday, Nov 20 from 3:00 PM to 10:00 PM."
    model.script([call_tool("find_free_time", {"when": "friday", "earliest_hour": 15}), say(reply)])

    await _ask(client, db, worker_ctx, "am I free Friday after 3?")

    assert sent_bodies(send) == [reply]
    assert calendar.freebusy_ranges == [("2026-11-20T00:00:00-06:00", "2026-11-21T00:00:00-06:00")]
    result = tool_result(model.requests[1])
    assert result["free_throughout"] is True
    assert result["conflicts"] == []
    assert [(s["start"], s["end"]) for s in result["free_slots"]] == [
        ("2026-11-20T15:00:00-06:00", "2026-11-20T22:00:00-06:00")
    ]


async def test_am_i_free_friday_after_3_says_no_and_names_the_conflict(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("g", "Study group", at(20, 16), at(20, 17))
    calendar.add_event("morning", "CS 429 lecture", at(20, 9), at(20, 10, 15))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Not quite: you have Study group Friday, Nov 20, 4:00-5:00 PM."
    model.script([call_tool("find_free_time", {"when": "friday", "earliest_hour": 15}), say(reply)])

    await _ask(client, db, worker_ctx, "am I free Friday after 3?")

    assert sent_bodies(send) == [reply]
    result = tool_result(model.requests[1])
    assert result["free_throughout"] is False
    assert [c["title"] for c in result["conflicts"]] == ["Study group"]
    assert [(s["start"], s["end"]) for s in result["free_slots"]] == [
        ("2026-11-20T15:00:00-06:00", "2026-11-20T16:00:00-06:00"),
        ("2026-11-20T17:00:00-06:00", "2026-11-20T22:00:00-06:00"),
    ]


async def test_find_free_time_ignores_free_marked_and_declined_events_like_freebusy_does(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("fyi", "Office hours (FYI)", at(20, 16), at(20, 17), transparent=True)
    calendar.add_event("no", "Optional sync", at(20, 18), at(20, 19), declined=True)
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("find_free_time", {"when": "friday", "earliest_hour": 15}), say("ok")])

    await _ask(client, db, worker_ctx, "am I free Friday after 3?")

    result = tool_result(model.requests[1])
    assert result["free_throughout"] is True
    assert result["conflicts"] == []
    assert [(s["start"], s["end"]) for s in result["free_slots"]] == [
        ("2026-11-20T15:00:00-06:00", "2026-11-20T22:00:00-06:00")
    ]


async def test_find_me_2_free_hours_this_weekend_returns_slots_inside_the_hour_window(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("sat", "Football", at(21, 9), at(21, 15))
    calendar.add_event("sun", "Brunch and chores", at(22, 10), at(22, 21, 30))
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [call_tool("find_free_time", {"when": "this weekend", "duration_minutes": 120}), say("ok")]
    )

    await _ask(client, db, worker_ctx, "find me 2 free hours this weekend")

    assert calendar.freebusy_ranges == [("2026-11-21T00:00:00-06:00", "2026-11-23T00:00:00-06:00")]
    result = tool_result(model.requests[1])
    assert [(s["date"], s["time"]) for s in result["free_slots"]] == [
        ("Saturday, Nov 21, 2026", "3:00 PM - 10:00 PM"),
        ("Sunday, Nov 22, 2026", "8:00 AM - 10:00 AM"),
    ]


async def test_free_time_never_offers_slots_in_the_past(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("find_free_time", {"when": "today"}), say("ok")])

    await _ask(client, db, worker_ctx, "am I free today?")

    result = tool_result(model.requests[1])
    assert [s["start"] for s in result["free_slots"]] == ["2026-11-19T10:00:00-06:00"]


async def test_find_free_time_rejects_hours_that_leave_no_window(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    args = {"when": "friday", "earliest_hour": 20, "latest_hour": 9}
    model.script([call_tool("find_free_time", args), say("ok")])

    await _ask(client, db, worker_ctx, "free friday?")

    assert "latest_hour" in tool_result(model.requests[1])["error"]
    assert calendar.freebusy_ranges == []


async def test_a_calendar_failure_during_search_is_an_error_result_not_a_guess(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.fail_with = 503
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [
            call_tool("search_events", {"query": "dentist"}, "t1"),
            call_tool("find_free_time", {"when": "friday"}, "t2"),
            say("ok"),
        ]
    )

    await _ask(client, db, worker_ctx, "dentist? free friday?")

    assert "unreachable" in tool_result(model.requests[1])["error"]
    assert "unreachable" in tool_result(model.requests[2])["error"]

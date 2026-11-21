"""The agent in the worker's reply path: "what's on tomorrow?" end to end.

Real Postgres and Redis; respx stands in for Graph, the Anthropic Messages API (scripted) and
Google Calendar (a stateful fake). The clock is fixed: Thursday 2026-11-19, 10:00 in Chicago.
"""

from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text

import app.agent.calendar_tools as calendar_tools
from app.agent.tools import ToolContext
from app.worker import process_message
from tests.fakes import (
    FakeCalendar,
    ScriptedAnthropic,
    anthropic_error,
    call_tool,
    say,
    tool_result,
)
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2026, 11, 19, 10, 0, tzinfo=CHICAGO)
FALLBACK = "Sorry, I couldn't finish that. Please try again."


def at(day: int, hour: int, minute: int = 0) -> datetime:
    """A November 2026 wall-clock time in Chicago (CST, UTC-6)."""
    return datetime(2026, 11, day, hour, minute, tzinfo=CHICAGO)


async def _ask(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    body: str = "what's on tomorrow?",
    wamid: str = "wamid.IN1",
) -> None:
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    inbound_id = await receive_text(client, db, wamid, body)
    await process_message(worker_ctx, str(inbound_id))


async def test_whats_on_tomorrow_lists_the_seeded_events_from_the_calendar(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("e1", "CS 429 lecture", at(20, 9), at(20, 10, 15), location="GDC 2.216")
    calendar.add_event("e2", "Dentist", at(20, 14), at(20, 15))
    calendar.add_event("e3", "Not tomorrow", at(21, 9), at(21, 10))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Friday, Nov 20: 9:00-10:15am CS 429 lecture (GDC 2.216); 2-3pm Dentist."
    model.script([call_tool("list_events", {"when": "tomorrow"}), say(reply)])

    await _ask(client, db, worker_ctx)

    assert sent_bodies(send) == [reply]
    assert ("2026-11-20T00:00:00-06:00", "2026-11-21T00:00:00-06:00") in calendar.ranges
    result = tool_result(model.requests[1])
    assert [(e["title"], e["start"]) for e in result["events"]] == [
        ("CS 429 lecture", "2026-11-20T09:00:00-06:00"),
        ("Dentist", "2026-11-20T14:00:00-06:00"),
    ]
    assert result["events"][0]["location"] == "GDC 2.216"
    assert result["range"] == {
        "start": "2026-11-20T00:00:00-06:00",
        "end_exclusive": "2026-11-21T00:00:00-06:00",
    }
    assert model.requests[0]["model"] == "claude-sonnet-5-5"
    assert model.headers[0]["x-api-key"] == "test-anthropic-key"


async def test_all_day_and_recurring_events_reach_the_model_correctly(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("one-off", "Coffee with Sam", at(20, 15), at(20, 16))
    calendar.add_weekly("lecture", "CS 429 lecture", at(13, 11), at(13, 12, 15), weeks=3)
    calendar.add_all_day("bday", "Alex's birthday", date(2026, 11, 20))
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("list_events", {"when": "tomorrow"}), say("ok")])

    await _ask(client, db, worker_ctx)

    events = tool_result(model.requests[1])["events"]
    assert [(e["title"], e["all_day"], e["recurring"]) for e in events] == [
        ("Alex's birthday", True, False),  # all-day first, flagged
        ("CS 429 lecture", False, True),  # only tomorrow's occurrence of the series
        ("Coffee with Sam", False, False),
    ]
    assert (events[0]["start"], events[0]["end"]) == ("2026-11-20", "2026-11-20")
    assert events[0]["date"] == "Friday, Nov 20, 2026"
    assert "time" not in events[0]
    assert events[1]["time"] == "11:00 AM - 12:15 PM"


async def test_an_empty_range_gives_an_empty_result_and_the_scripted_nothing_on_reply(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Nothing on your calendar for Friday, Nov 20, 2026."
    model.script([call_tool("list_events", {"when": "tomorrow"}), say(reply)])

    await _ask(client, db, worker_ctx)

    result = tool_result(model.requests[1])
    assert (result["count"], result["events"]) == (0, [])
    assert sent_bodies(send) == [reply]


async def test_the_system_prompt_has_now_a_14_day_table_todays_events_and_the_rules(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("today", "Stand-up", at(19, 13), at(19, 13, 30))
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([say("hi")])

    await _ask(client, db, worker_ctx, body="hello")

    request = model.requests[0]
    system = request["system"]
    assert "Thursday, November 19, 2026, 10:00 (America/Chicago)" in system
    assert "2026-11-19 Thursday (today)" in system
    assert "2026-11-20 Friday" in system
    assert "2026-12-02 Wednesday" in system  # the 14th day
    assert "2026-12-03" not in system
    assert "Today's calendar:\n- 1:00 PM - 1:30 PM: Stand-up" in system
    assert "absolute dates" in system and "Never invent events" in system
    assert "allow_conflicts true only after the user has seen" in system
    assert "change their Google Calendar's timezone" in system
    assert [t["name"] for t in request["tools"]] == [
        "list_events",
        "search_events",
        "find_free_time",
        "create_event",
    ]
    assert request["messages"] == [{"role": "user", "content": "hello"}]


async def test_a_calendar_5xx_reaches_the_model_as_an_error_result_not_a_crash(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.fail_with = 503
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "I can't reach Google Calendar right now. Please try again in a bit."
    model.script([call_tool("list_events", {"when": "tomorrow"}), say(reply)])

    await _ask(client, db, worker_ctx)

    block = model.requests[1]["messages"][-1]["content"][0]
    assert block["is_error"] is True
    assert "unreachable" in tool_result(model.requests[1])["error"]
    assert "Today's calendar" not in model.requests[0]["system"]  # left out, not guessed
    assert sent_bodies(send) == [reply]


async def test_an_anthropic_error_gets_the_fallback_reply(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([], then_forever=anthropic_error(500))

    await _ask(client, db, worker_ctx)

    assert sent_bodies(send) == [FALLBACK]
    with db.connect() as conn:
        status: str = conn.execute(
            text("SELECT status FROM messages WHERE direction='in'")
        ).scalar_one()
    assert status == "replied"


async def test_hitting_the_8_iteration_cap_gets_the_fallback_reply(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([], then_forever=call_tool("list_events", {"when": "today"}))

    await _ask(client, db, worker_ctx)

    assert len(model.requests) == 8
    assert sent_bodies(send) == [FALLBACK]


async def test_invalid_tool_input_is_an_error_result_the_model_can_recover_from(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [
            call_tool("list_events", {}),  # 'when' missing
            call_tool("list_events", {"when": "not a date at all"}, tool_id="toolu_2"),
            say("Which day do you mean?"),
        ]
    )

    await _ask(client, db, worker_ctx)

    assert "when" in tool_result(model.requests[1])["error"]
    assert "which dates" in tool_result(model.requests[2])["error"]
    # Only the prompt's own look at today reached Calendar: neither bad call did.
    assert calendar.ranges == [("2026-11-19T00:00:00-06:00", "2026-11-20T00:00:00-06:00")]
    assert sent_bodies(send) == ["Which day do you mean?"]


async def test_a_tool_that_raises_returns_an_error_result_instead_of_crashing_the_run(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom(ctx: ToolContext, args: Any) -> dict[str, Any]:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(
        calendar_tools, "LIST_EVENTS", replace(calendar_tools.LIST_EVENTS, handler=boom)
    )
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("list_events", {"when": "today"}), say("That didn't work.")])

    await _ask(client, db, worker_ctx)

    error = tool_result(model.requests[1])["error"]
    assert "failed unexpectedly" in error and "secret internal detail" not in error
    assert sent_bodies(send) == ["That didn't work."]


async def test_a_reply_longer_than_whatsapps_limit_is_trimmed(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([say("x" * 5000)])

    await _ask(client, db, worker_ctx)

    [body] = sent_bodies(send)
    assert len(body) == 4096 and body.endswith("…")


async def test_rerunning_the_job_after_the_agent_replied_asks_the_model_nothing_more(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([say("first answer")])
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    inbound_id = str(await receive_text(client, db, "wamid.IN1", "hello"))
    await process_message(worker_ctx, inbound_id)

    await process_message(worker_ctx, inbound_id)

    assert sent_bodies(send) == ["first answer"]
    assert len(model.requests) == 1


async def test_a_message_with_a_sending_intent_never_asks_the_model_or_sends_again(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    """The intent row exists (the worker died mid-send): the claim refuses the message."""
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([say("never used")])
    inbound_id = await receive_text(client, db, "wamid.IN1", "hello")
    with db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO messages (user_id, direction, type, body, status, reply_to_message_id)"
                " SELECT user_id, 'out', 'text', 'earlier reply', 'sending', id FROM messages"
                " WHERE id = :i"
            ),
            {"i": inbound_id},
        )

    await process_message(worker_ctx, str(inbound_id))

    assert send.call_count == 0
    assert model.requests == []

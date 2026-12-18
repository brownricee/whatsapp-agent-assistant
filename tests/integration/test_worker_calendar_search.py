"""Search and availability through the worker: "when's my dentist appointment?" and "am I free
today?", end to end: one happy path per tool. The Busy rule, ordering and free-slot cases are
UserCalendar's (``tests/unit/test_user_calendar.py``).

Same harness as the agent tests: real Postgres and Redis, a scripted model and a stateful fake
Calendar. The clock is fixed: Thursday 2026-11-19, 10:00 in Chicago (CST, UTC-6).
"""

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine

from app.agent.tools import MAX_LISTED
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
    assert result["truncated"] is False
    assert "note" not in result


async def test_am_i_free_today_names_the_conflicts_and_offers_only_time_still_ahead(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("lecture", "CS 429 lecture", at(19, 9), at(19, 11))  # under way at 10
    calendar.add_event("group", "Study group", at(19, 16), at(19, 17))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "You have CS 429 lecture until 11:00 AM and Study group 4-5 PM; free otherwise."
    model.script([call_tool("find_free_time", {"when": "today"}), say(reply)])

    await _ask(client, db, worker_ctx, "am I free today?")

    assert sent_bodies(send) == [reply]
    # The search starts now, not at midnight; one events.list answers it.
    assert calendar.ranges[1:] == [("2026-11-19T10:00:00-06:00", "2026-11-20T00:00:00-06:00")]
    result = tool_result(model.requests[1])
    assert result["free_throughout"] is False
    assert [(c["title"], c["time"]) for c in result["conflicts"]] == [
        ("CS 429 lecture", "9:00 AM - 11:00 AM"),
        ("Study group", "4:00 PM - 5:00 PM"),
    ]
    assert [(s["date"], s["time"]) for s in result["free_slots"]] == [
        ("Thursday, Nov 19, 2026", "11:00 AM - 4:00 PM"),
        ("Thursday, Nov 19, 2026", "5:00 PM - 10:00 PM"),
    ]
    assert result["truncated"] is False


async def test_a_search_matching_many_events_is_cut_to_the_limit_and_says_so(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    for n in range(MAX_LISTED + 5):  # one a day from tomorrow
        calendar.add_event(
            f"e{n:02d}", f"Gym {n}", at(20, 7) + timedelta(days=n), at(20, 8) + timedelta(days=n)
        )
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("search_events", {"query": "gym"}), say("Lots of gym.")])

    await _ask(client, db, worker_ctx, "when do I have gym?")

    result = tool_result(model.requests[1])
    assert result["count"] == MAX_LISTED
    assert [e["id"] for e in result["events"]] == [f"e{n:02d}" for n in range(MAX_LISTED)]
    assert result["truncated"] is True
    assert "narrow" in result["note"]

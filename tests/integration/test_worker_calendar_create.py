"""Creating events through the worker: "add CS 429 study session Thursday 7-9pm", end to end: the
happy path and the conflict refusal. Which events are Conflicts is UserCalendar's
(``tests/unit/test_user_calendar.py``).

Same harness as the search tests: real Postgres and Redis, a scripted model and a stateful fake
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


STUDY = {"title": "CS 429 study session", "start": "Thursday 7pm", "end": "Thursday 9pm"}


async def test_coffee_friday_3pm_creates_one_marked_one_hour_event_and_says_it_assumed_that(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Added Coffee on Friday, Nov 20, 2026 from 3:00 PM to 4:00 PM (assumed 1 hour)."
    coffee = {"title": "Coffee", "start": "Friday 3pm", "description": "w/ Sam", "location": "Mo's"}
    model.script([call_tool("create_event", coffee), say(reply)])

    await _ask(client, db, worker_ctx, "coffee Friday 3pm")

    assert sent_bodies(send) == [reply]
    [event] = calendar.events
    assert event["summary"] == "Coffee"
    assert event["start"]["dateTime"] == "2026-11-20T15:00:00-06:00"
    assert event["end"]["dateTime"] == "2026-11-20T16:00:00-06:00"
    assert (event["description"], event["location"]) == ("w/ Sam", "Mo's")
    assert event["extendedProperties"]["private"]["botCreated"] == "true"
    result = tool_result(model.requests[1])
    assert result["created"] is True
    assert "1 hour" in result["assumed"]
    assert result["event"]["date"] == "Friday, Nov 20, 2026"
    assert result["event"]["time"] == "3:00 PM - 4:00 PM"
    assert result["event"]["bot_created"] is True


async def test_a_conflict_creates_nothing_and_names_it_until_allow_conflicts_books_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("e1", "Study group", at(19, 18, 30), at(19, 19, 30))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [
            call_tool("create_event", STUDY, "toolu_1"),
            call_tool("create_event", {**STUDY, "allow_conflicts": True}, "toolu_2"),
            say("Booked over Study group."),
        ]
    )

    await _ask(client, db, worker_ctx, "add CS 429 study session Thursday 7-9pm, even if busy")

    refused = tool_result(model.requests[1])
    assert refused["created"] is False
    assert [(c["title"], c["time"]) for c in refused["conflicts"]] == [
        ("Study group", "6:30 PM - 7:30 PM")
    ]
    assert len(calendar.inserts) == 1  # only the second call inserted
    assert tool_result(model.requests[2])["created"] is True
    assert [e["summary"] for e in calendar.events] == ["Study group", "CS 429 study session"]
    assert sent_bodies(send) == ["Booked over Study group."]

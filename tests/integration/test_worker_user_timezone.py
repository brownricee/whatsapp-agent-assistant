"""The User Timezone comes from the primary Google Calendar on every message (#40).

Same setup as ``test_worker_agent.py``: real Postgres and Redis, a scripted Anthropic API and a
fake Google Calendar. The clock is fixed: Thursday 2026-11-19, 16:00 UTC (10:00 in Chicago,
11:00 in New York).
"""

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message
from tests.fakes import FakeCalendar, ScriptedAnthropic, call_tool, say, tool_result
from tests.support import SEND_URL, receive_text, send_ok

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

NOW = datetime(2026, 11, 19, 16, 0, tzinfo=UTC)


async def _ask(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], body: str = "hello"
) -> None:
    worker_ctx["clock"] = lambda: NOW
    inbound_id = await receive_text(client, db, "wamid.IN1", body)
    await process_message(worker_ctx, str(inbound_id))


def _stored_timezone(db: Engine) -> str:
    with db.connect() as conn:
        zone: str = conn.execute(text("SELECT timezone FROM users")).scalar_one()
    return zone


def _store_timezone(db: Engine, zone: str) -> None:
    with db.begin() as conn:
        conn.execute(text("UPDATE users SET timezone = :z"), {"z": zone})


async def test_a_run_uses_googles_timezone_for_prompt_dates_and_tools_and_stores_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.time_zone = "America/New_York"
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("list_events", {"when": "tomorrow"}), say("Nothing.")])

    await _ask(client, db, worker_ctx, "what's on tomorrow?")

    assert "Thursday, November 19, 2026, 11:00 (America/New_York)" in model.requests[0]["system"]
    assert calendar.ranges[0] == ("2026-11-19T00:00:00-05:00", "2026-11-20T00:00:00-05:00")
    assert tool_result(model.requests[1])["range"] == {
        "start": "2026-11-20T00:00:00-05:00",
        "end_exclusive": "2026-11-21T00:00:00-05:00",
    }
    assert _stored_timezone(db) == "America/New_York"


async def test_when_google_cannot_be_reached_the_stored_timezone_is_used_and_kept(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    _store_timezone(db, "Europe/London")
    calendar.fail_with = 503
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([say("I can't reach Google Calendar.")])

    await _ask(client, db, worker_ctx)

    assert "Thursday, November 19, 2026, 16:00 (Europe/London)" in model.requests[0]["system"]
    assert _stored_timezone(db) == "Europe/London"


async def test_an_invalid_zone_from_google_falls_back_to_the_stored_one(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    _store_timezone(db, "Europe/London")
    calendar.time_zone = "Mars/Olympus"
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([say("hi")])

    await _ask(client, db, worker_ctx)

    assert "(Europe/London)" in model.requests[0]["system"]
    assert calendar.ranges[0] == ("2026-11-19T00:00:00+00:00", "2026-11-20T00:00:00+00:00")
    assert _stored_timezone(db) == "Europe/London"


async def test_with_no_usable_zone_from_google_or_stored_the_default_is_used(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    _store_timezone(db, "Not/A_Zone")
    calendar.fail_with = 503
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([say("hi")])

    await _ask(client, db, worker_ctx)

    assert "Thursday, November 19, 2026, 10:00 (America/Chicago)" in model.requests[0]["system"]

"""The model's turn sent back unchanged within a run, and cut-off replies (#63).

Same setup as ``test_worker_agent.py``: real Postgres and Redis, a scripted Anthropic API and a
fake Google Calendar. The clock is fixed: Thursday 2026-11-19, 10:00 in Chicago.
"""

from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message
from tests.fakes import (
    FakeCalendar,
    ScriptedAnthropic,
    redacted_thinking,
    say,
    text_block,
    thinking,
    tool_use_block,
    turn,
    with_usage,
)
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

NOW = datetime(2026, 11, 19, 10, 0, tzinfo=ZoneInfo("America/Chicago"))
FALLBACK = "Sorry, I couldn't finish that. Please try again."


async def _ask(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], body: str, wamid: str
) -> None:
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    inbound_id = await receive_text(client, db, wamid, body)
    await process_message(worker_ctx, str(inbound_id))


async def test_a_turn_with_thinking_is_sent_back_whole_and_in_order(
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
            turn(
                thinking("They want tomorrow's events.", signature="sig_abc=="),
                text_block("Let me look."),
                tool_use_block("list_events", {"when": "tomorrow"}),
            ),
            say("Nothing tomorrow."),
        ]
    )

    await _ask(client, db, worker_ctx, "what's on tomorrow?", "wamid.IN1")

    assert model.requests[1]["messages"][-2] == {
        "role": "assistant",
        "content": [
            {
                "type": "thinking",
                "thinking": "They want tomorrow's events.",
                "signature": "sig_abc==",
            },
            {"type": "text", "text": "Let me look."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "list_events",
                "input": {"when": "tomorrow"},
            },
        ],
    }
    assert sent_bodies(send) == ["Nothing tomorrow."]


async def test_every_call_in_a_run_sets_the_same_thinking_effort_and_token_limit(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([turn(tool_use_block("list_events", {"when": "tomorrow"})), say("Nothing.")])

    await _ask(client, db, worker_ctx, "what's on tomorrow?", "wamid.IN1")

    settings = [(r["thinking"], r["output_config"], r["max_tokens"]) for r in model.requests]
    assert settings == [({"type": "adaptive"}, {"effort": "medium"}, 8000)] * 2


async def test_a_redacted_thinking_block_is_sent_back_unchanged(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [
            turn(
                redacted_thinking("EmwKAhgBEgy3va3pzix/LafPsn4a"),
                tool_use_block("list_events", {"when": "tomorrow"}),
            ),
            say("Nothing tomorrow."),
        ]
    )

    await _ask(client, db, worker_ctx, "what's on tomorrow?", "wamid.IN1")

    assert model.requests[1]["messages"][-2]["content"] == [
        {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4a"},
        {"type": "tool_use", "id": "toolu_1", "name": "list_events", "input": {"when": "tomorrow"}},
    ]


async def test_history_from_earlier_messages_stays_text_only(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[send_ok("wamid.O1"), send_ok("wamid.O2")])
    model.script(
        [
            turn(
                thinking("first run's reasoning"), tool_use_block("list_events", {"when": "friday"})
            ),
            turn(thinking("still the first run"), text_block("Nothing on Friday.")),
            turn(thinking("second run"), tool_use_block("list_events", {"when": "saturday"})),
            say("Saturday is free too."),
        ]
    )
    await _ask(client, db, worker_ctx, "what's on friday?", "wamid.IN1")
    await _ask(client, db, worker_ctx, "and Saturday?", "wamid.IN2")

    assert sent_bodies(send) == ["Nothing on Friday.", "Saturday is free too."]
    messages = model.requests[3]["messages"]
    assert messages[:3] == [
        {"role": "user", "content": "what's on friday?"},
        {"role": "assistant", "content": "Nothing on Friday."},
        {"role": "user", "content": "and Saturday?"},
    ]
    # Only the current run's turn carries thinking.
    assert messages[3]["content"][0] == {
        "type": "thinking",
        "thinking": "second run",
        "signature": "sig_1",
    }


async def test_a_reply_cut_off_by_max_tokens_runs_no_tool_and_gets_the_fallback(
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
            with_usage(
                turn(
                    thinking("long reasoning"),
                    text_block("Creating it now"),
                    tool_use_block("create_event", {"title": "Study"}),
                    stop_reason="max_tokens",
                ),
                output_tokens=4000,
            )
        ]
    )

    await _ask(client, db, worker_ctx, "add a study block tomorrow at 3", "wamid.IN1")

    assert len(model.requests) == 1
    assert calendar.inserts == []
    assert sent_bodies(send) == [FALLBACK]
    with db.connect() as conn:
        run = conn.execute(
            text("SELECT error, iterations, tool_calls, output_tokens FROM agent_runs")
        ).one()
    assert run.error == "max_tokens"
    assert run.iterations == 1
    assert run.tool_calls == []
    assert run.output_tokens == 4000

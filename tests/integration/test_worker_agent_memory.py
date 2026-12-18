"""Conversation memory, agent-run logging, and the rate limit (#24).

Same setup as ``test_worker_agent.py``: real Postgres and Redis, a scripted Anthropic API and a
fake Google Calendar. The clock is fixed: Thursday 2026-11-19, 10:00 in Chicago.
"""

import itertools
import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text

from app.agent.loop import RESULT_PREVIEW_CHARS
from app.core.logging import JsonFormatter
from app.worker import process_message
from tests.conftest import ROOT
from tests.fakes import ScriptedAnthropic, anthropic_error, call_tool, say, with_usage
from tests.support import OWNER, SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

NOW = datetime(2026, 11, 19, 10, 0, tzinfo=ZoneInfo("America/Chicago"))
RATE_LIMITED = "You're sending messages too fast. Please wait a few minutes and try again."


async def _ask(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], body: str, wamid: str
) -> None:
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    inbound_id = await receive_text(client, db, wamid, body)
    await process_message(worker_ctx, str(inbound_id))


def _send_each(graph: Any) -> Any:
    """Graph accepts every send, giving each a new message id."""
    ids = itertools.count(1)
    return graph.post(SEND_URL).mock(side_effect=lambda _: send_ok(f"wamid.OUT{next(ids)}"))


def _tool_result_sent(model: ScriptedAnthropic, request: int) -> str:
    """The content of the one tool result the model got back in ``request``, unparsed."""
    content: str = model.requests[request]["messages"][-1]["content"][0]["content"]
    return content


def _runs(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(
            conn.execute(
                text(
                    "SELECT model, iterations, tool_calls, input_tokens, cache_read_tokens, "
                    "cache_write_tokens, output_tokens, latency_ms, error, message_id "
                    "FROM agent_runs ORDER BY created_at"
                )
            ).mappings()
        )


async def test_a_second_message_carries_the_first_exchange_as_history(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[send_ok("wamid.O1"), send_ok("wamid.O2")])
    model.script([say("Nothing on Friday."), say("Saturday is free too.")])
    await _ask(client, db, worker_ctx, "what's on friday?", "wamid.IN1")
    await _ask(client, db, worker_ctx, "and Saturday?", "wamid.IN2")

    assert sent_bodies(send) == ["Nothing on Friday.", "Saturday is free too."]
    assert model.requests[1]["messages"] == [
        {"role": "user", "content": "what's on friday?"},
        {"role": "assistant", "content": "Nothing on Friday."},
        {"role": "user", "content": "and Saturday?"},
    ]


async def test_an_undelivered_intent_is_not_history(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
) -> None:
    _send_each(graph)
    with db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO messages (user_id, direction, type, body, status, created_at) "
                "SELECT id, 'out', 'text', 'ghost reply', 'sending', :t - interval '1 hour' "
                "FROM users"
            ),
            {"t": NOW},
        )
    model.script([say("ok")])
    await _ask(client, db, worker_ctx, "hello", "wamid.IN1")

    assert model.requests[0]["messages"] == [{"role": "user", "content": "hello"}]


async def test_history_is_the_last_twenty_messages_and_starts_with_the_user(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
) -> None:
    _send_each(graph)
    start = NOW - timedelta(hours=1)
    with db.begin() as conn:
        for n in range(15):  # 30 earlier messages, oldest first
            inbound_id: uuid.UUID = conn.execute(
                text(
                    "INSERT INTO messages (user_id, direction, type, body, status, created_at) "
                    "SELECT id, 'in', 'text', :b, 'replied', :t FROM users RETURNING id"
                ),
                {"b": f"q{n}", "t": start + timedelta(seconds=2 * n)},
            ).scalar_one()
            conn.execute(
                text(
                    "INSERT INTO messages (user_id, direction, type, body, status, "
                    "reply_to_message_id, created_at) "
                    "SELECT id, 'out', 'text', :b, 'sent', :r, :t FROM users"
                ),
                {"b": f"a{n}", "r": inbound_id, "t": start + timedelta(seconds=2 * n + 1)},
            )
    model.script([say("ok")])
    await _ask(client, db, worker_ctx, "latest", "wamid.IN1")

    messages = model.requests[0]["messages"]
    assert len(messages) == 21  # 20 of history, then the new message
    assert messages[0] == {"role": "user", "content": "q5"}
    assert messages[-2:] == [
        {"role": "assistant", "content": "a14"},
        {"role": "user", "content": "latest"},
    ]


async def test_successful_fallback_and_errored_runs_each_write_one_row(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
) -> None:
    _send_each(graph)
    model.script([call_tool("list_events", {"when": "tomorrow"}), say("Nothing.")])
    await _ask(client, db, worker_ctx, "tomorrow?", "wamid.IN1")
    model.script([], then_forever=call_tool("list_events", {"when": "today"}))
    await _ask(client, db, worker_ctx, "loop", "wamid.IN2")
    model.script([anthropic_error(400)])
    await _ask(client, db, worker_ctx, "boom", "wamid.IN3")

    ok, capped, failed = _runs(db)
    assert ok["model"] == "claude-sonnet-5-5"
    assert ok["iterations"] == 2
    assert ok["error"] is None
    assert (ok["input_tokens"], ok["output_tokens"]) == (20, 10)
    [call] = ok["tool_calls"]
    assert call["name"] == "list_events"
    assert call["input"] == {"when": "tomorrow"}
    assert call["ok"] is True
    assert "count" in call["result"]
    assert isinstance(call["latency_ms"], int)
    assert ok["latency_ms"] >= 0
    assert capped["iterations"] == 8
    assert len(capped["tool_calls"]) == 8
    assert capped["error"] == "iteration_cap"
    assert failed["iterations"] == 1
    assert failed["tool_calls"] == []
    assert failed["error"] is not None
    assert len({r["message_id"] for r in (ok, capped, failed)}) == 3


async def test_each_tool_call_records_the_full_length_of_its_result(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
) -> None:
    _send_each(graph)
    for hour in range(9, 14):  # enough events that the result runs past the preview
        start = NOW.replace(day=20, hour=hour)
        calendar.add_event(f"e{hour}", f"Study block {hour}", start, start + timedelta(minutes=30))
    model.script(
        [
            call_tool("list_events", {"when": "tomorrow"}),
            call_tool("no_such_tool", {}, tool_id="toolu_2"),
            say("Busy."),
        ]
    )
    await _ask(client, db, worker_ctx, "tomorrow?", "wamid.IN1")

    sent = [_tool_result_sent(model, 1), _tool_result_sent(model, 2)]
    [run] = _runs(db)
    listed, unknown = run["tool_calls"]
    assert len(sent[0]) > RESULT_PREVIEW_CHARS
    assert listed["ok"] is True
    assert listed["result_chars"] == len(sent[0])
    assert listed["result"] == sent[0][:RESULT_PREVIEW_CHARS]
    assert unknown["ok"] is False
    assert unknown["result_chars"] == len(sent[1])
    assert unknown["result"] == sent[1]


async def test_the_tools_and_rules_are_cached_and_each_call_caches_its_own_prefix(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
) -> None:
    _send_each(graph)
    model.script([call_tool("list_events", {"when": "tomorrow"}), say("Nothing.")])
    await _ask(client, db, worker_ctx, "tomorrow?", "wamid.IN1")

    for request in model.requests:
        rules, now = request["system"]
        assert rules["cache_control"] == {"type": "ephemeral"}
        assert "Never invent events" in rules["text"]
        assert "cache_control" not in now  # changes every minute: after the breakpoint
        assert "Current date and time" in now["text"]
        assert request["cache_control"] == {"type": "ephemeral"}  # rolls onto the last block
        assert all("cache_control" not in tool for tool in request["tools"])
    first, second = model.requests
    assert first["system"] == second["system"] and first["tools"] == second["tools"]


async def test_a_run_records_every_input_token_and_the_cache_share_of_them(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
) -> None:
    _send_each(graph)
    model.script(
        [
            with_usage(
                call_tool("list_events", {"when": "tomorrow"}),
                input_tokens=100,
                cache_creation_input_tokens=12000,
                cache_read_input_tokens=0,
            ),
            with_usage(say("Nothing."), input_tokens=300, cache_read_input_tokens=12100),
        ]
    )
    await _ask(client, db, worker_ctx, "tomorrow?", "wamid.IN1")

    [run] = _runs(db)
    assert run["input_tokens"] == 100 + 12000 + 300 + 12100
    assert (run["cache_read_tokens"], run["cache_write_tokens"]) == (12100, 12000)


async def test_the_21st_message_in_ten_minutes_gets_the_fixed_reply_and_no_llm_call(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
) -> None:
    send = _send_each(graph)
    model.script([], then_forever=say("fine"))
    for n in range(20):
        await _ask(client, db, worker_ctx, f"m{n}", f"wamid.IN{n}")
    assert len(model.requests) == 20

    await _ask(client, db, worker_ctx, "one too many", "wamid.IN20")

    assert sent_bodies(send)[-1] == RATE_LIMITED
    assert len(model.requests) == 20
    assert len(_runs(db)) == 20


async def test_a_full_agent_run_logs_no_message_body_event_title_or_secret(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _send_each(graph)
    calendar.add_event(
        "e1", "Secret dentist", NOW + timedelta(days=1), NOW + timedelta(days=1, hours=1)
    )
    model.script(
        [
            call_tool("list_events", {"when": "tomorrow"}),
            call_tool("search_events", {"query": "dentist"}, "toolu_2"),
            say("You have a Secret dentist visit; reply text goes here."),
        ]
    )
    with caplog.at_level(logging.INFO):
        await _ask(client, db, worker_ctx, "my private question", "wamid.IN1")

    lines = [JsonFormatter().format(r) for r in caplog.records if r.levelno >= logging.INFO]
    joined = "\n".join(lines)
    for secret in ("my private question", "Secret dentist", "reply text goes here", "test-"):
        assert secret not in joined
    assert "dentist" not in joined.lower()  # tool inputs are never logged
    assert OWNER not in joined
    [run_line] = [json.loads(line) for line in lines if '"agent run"' in line]
    assert run_line["iterations"] == 3
    assert run_line["tools"] == ["list_events", "search_events"]
    assert run_line["input_usage"] == 30
    assert run_line["output_usage"] == 15
    assert run_line["user_id"] and run_line["message_id"]


def test_the_migration_drops_digest_time_and_round_trips(migrated_database: Engine) -> None:
    config = Config(str(ROOT / "alembic.ini"))
    url = migrated_database.url.render_as_string(hide_password=False)
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))

    def columns(table: str) -> set[str]:
        return {c["name"] for c in inspect(migrated_database).get_columns(table)}

    assert "digest_time" not in columns("users")
    assert {"model", "iterations", "tool_calls", "error", "message_id"} <= columns("agent_runs")
    command.downgrade(config, "0003")
    try:
        assert "digest_time" in columns("users")
        assert "agent_runs" not in inspect(migrated_database).get_table_names()
    finally:
        command.upgrade(config, "head")
    assert "digest_time" not in columns("users")

"""Pending Actions through the worker: "delete my dentist appointment", then a later "yes" or "no".

Deleting an event always takes a deliberate yes in a later message: ``propose_action`` stores an
open Pending Action and ``confirm_action`` (in a later run) carries it out. Same harness as the
create tests: real Postgres and Redis, a scripted model and a stateful fake Calendar. The clock
starts Thursday 2026-11-19, 10:00 in Chicago (CST, UTC-6).
"""

from datetime import UTC, datetime, timedelta
from itertools import count
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text

from app.worker import process_message
from tests.conftest import ROOT
from tests.fakes import FakeCalendar, ScriptedAnthropic, call_tool, say, system_text, tool_result
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2026, 11, 19, 10, 0, tzinfo=CHICAGO)
DELETE_DENTIST = {"action_type": "delete_event", "payload": {"event_id": "dentist"}}


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 11, day, hour, minute, tzinfo=CHICAGO)


@pytest.fixture
def send(graph: Any) -> Any:
    """Graph's send endpoint; each reply gets its own wamid, as on WhatsApp."""
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


@pytest.fixture
def dentist(calendar: FakeCalendar) -> FakeCalendar:
    calendar.add_event("dentist", "Dentist appointment", at(20, 15), at(20, 16))
    calendar.add_event("lunch", "Lunch", at(20, 12), at(20, 13))
    return calendar


async def _ask(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    body: str,
    wamid: str,
    now: datetime = NOW,
) -> None:
    worker_ctx["clock"] = lambda: now.astimezone(UTC)
    inbound_id = await receive_text(client, db, wamid, body)
    await process_message(worker_ctx, str(inbound_id))


def _actions(db: Engine) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT id, action_type, payload, summary, status, expires_at, executed_at, "
                "result FROM pending_actions ORDER BY created_at"
            )
        )
        return [dict(r._mapping) for r in rows]


async def _propose_dentist(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
) -> str:
    """Run "delete my dentist appointment"; the new Pending Action's id, as the tool returned it."""
    model.script(
        [
            call_tool("propose_action", DELETE_DENTIST),
            say("Delete Dentist appointment on Friday, Nov 20 at 3:00 PM? Reply yes or no."),
        ]
    )
    await _ask(client, db, worker_ctx, "delete my dentist appointment", "wamid.IN1")
    proposed = tool_result(model.requests[-1])
    action_id: str = proposed["pending_action_id"]
    return action_id


async def test_delete_my_dentist_appointment_waits_for_a_later_yes_then_deletes_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    action_id = await _propose_dentist(client, db, worker_ctx, model)

    proposed = tool_result(model.requests[1])
    assert proposed["proposed"] is True
    assert "Dentist appointment" in proposed["summary"]
    assert "Friday, Nov 20, 2026" in proposed["summary"]
    assert "3:00 PM" in proposed["summary"]
    assert dentist.deletes == []
    assert [e["id"] for e in dentist.events] == ["dentist", "lunch"]
    [action] = _actions(db)
    assert (str(action["id"]), action["status"], action["action_type"]) == (
        action_id,
        "open",
        "delete_event",
    )
    assert action["payload"]["event_id"] == "dentist"
    assert action["payload"]["title"] == "Dentist appointment"
    assert action["expires_at"] == NOW + timedelta(minutes=15)

    model.script(
        [
            call_tool("confirm_action", {"pending_action_id": action_id}),
            say("Deleted Dentist appointment on Friday, Nov 20."),
        ]
    )
    await _ask(client, db, worker_ctx, "yes", "wamid.IN2", NOW + timedelta(minutes=2))

    system = system_text(model.requests[2])
    assert action_id in system
    assert "Dentist appointment" in system
    assert tool_result(model.requests[3])["executed"] is True
    assert dentist.deletes == ["dentist"]
    assert [e["id"] for e in dentist.events] == ["lunch"]
    [action] = _actions(db)
    assert action["status"] == "executed"
    assert action["executed_at"] is not None
    assert sent_bodies(send)[-1] == "Deleted Dentist appointment on Friday, Nov 20."


async def test_no_cancels_the_pending_action_and_the_event_stays(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    action_id = await _propose_dentist(client, db, worker_ctx, model)
    model.script(
        [
            call_tool("cancel_action", {"pending_action_id": action_id}),
            say("OK, I kept Dentist appointment."),
        ]
    )

    await _ask(client, db, worker_ctx, "no", "wamid.IN2", NOW + timedelta(minutes=1))

    assert tool_result(model.requests[3])["cancelled"] is True
    assert [a["status"] for a in _actions(db)] == ["cancelled"]
    assert dentist.deletes == []
    assert [e["id"] for e in dentist.events] == ["dentist", "lunch"]
    assert sent_bodies(send)[-1] == "OK, I kept Dentist appointment."


async def test_confirming_in_the_run_that_proposed_is_refused_and_the_event_stays(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    model.script(
        [
            call_tool("propose_action", DELETE_DENTIST, "toolu_1"),
            call_tool("confirm_action", {}, "toolu_2"),
            say("Delete Dentist appointment? Reply yes or no."),
        ]
    )

    await _ask(client, db, worker_ctx, "delete my dentist appointment, I am sure", "wamid.IN1")

    refused = tool_result(model.requests[2])
    assert refused["executed"] is False
    assert "later message" in refused["note"]
    assert [a["status"] for a in _actions(db)] == ["open"]
    assert dentist.deletes == []
    assert [e["id"] for e in dentist.events] == ["dentist", "lunch"]


async def test_a_yes_after_15_minutes_is_refused_as_expired_and_the_event_stays(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    await _propose_dentist(client, db, worker_ctx, model)
    expired_reply = "That request expired, so nothing was deleted. Want me to ask again?"
    model.script([call_tool("confirm_action", {}), say(expired_reply)])

    await _ask(client, db, worker_ctx, "yes", "wamid.IN2", NOW + timedelta(minutes=16))

    assert "No pending action is open." in system_text(model.requests[2])
    refused = tool_result(model.requests[3])
    assert (refused["executed"], refused["status"]) == (False, "expired")
    assert "expired" in refused["note"]
    assert [a["status"] for a in _actions(db)] == ["expired"]
    assert dentist.deletes == []
    assert sent_bodies(send)[-1] == expired_reply


async def test_a_second_proposal_supersedes_the_first_which_can_no_longer_be_confirmed(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    first_id = await _propose_dentist(client, db, worker_ctx, model)
    delete_lunch = {"action_type": "delete_event", "payload": {"event_id": "lunch"}}
    model.script(
        [
            call_tool("propose_action", delete_lunch),
            say("Delete Lunch on Friday, Nov 20 at 12:00 PM? Reply yes or no."),
        ]
    )
    await _ask(client, db, worker_ctx, "actually delete lunch instead", "wamid.IN2")
    second = tool_result(model.requests[3])
    assert second["superseded_previous"] is True
    assert [a["status"] for a in _actions(db)] == ["superseded", "open"]

    model.script(
        [
            call_tool("confirm_action", {"pending_action_id": first_id}),
            say("That one was replaced; nothing was deleted."),
        ]
    )
    await _ask(client, db, worker_ctx, "yes", "wamid.IN3", NOW + timedelta(minutes=1))

    assert second["pending_action_id"] in system_text(model.requests[4])
    refused = tool_result(model.requests[5])
    assert (refused["executed"], refused["status"]) == (False, "superseded")
    assert [a["status"] for a in _actions(db)] == ["superseded", "open"]
    assert dentist.deletes == []


async def test_deleting_an_event_already_gone_ends_failed_and_the_result_says_so(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    action_id = await _propose_dentist(client, db, worker_ctx, model)
    dentist.events = [e for e in dentist.events if e["id"] != "dentist"]  # deleted in Google
    gone_reply = "Dentist appointment was already gone from your calendar."
    model.script([call_tool("confirm_action", {"pending_action_id": action_id}), say(gone_reply)])

    await _ask(client, db, worker_ctx, "yes", "wamid.IN2", NOW + timedelta(minutes=1))

    failed = tool_result(model.requests[3])
    assert (failed["executed"], failed["status"]) == (False, "failed")
    assert failed["result"]["error"] == "event_gone"
    assert "already gone" in failed["result"]["note"]
    [action] = _actions(db)
    assert action["status"] == "failed"
    assert action["result"]["error"] == "event_gone"
    assert sent_bodies(send)[-1] == gone_reply


async def test_a_bot_created_event_also_needs_a_yes_to_delete(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    calendar.add_event("coffee", "Coffee", at(20, 15), at(20, 16), bot_created=True)
    delete_coffee = {"action_type": "delete_event", "payload": {"event_id": "coffee"}}
    model.script(
        [call_tool("propose_action", delete_coffee), say("Delete Coffee? Reply yes or no.")]
    )
    await _ask(client, db, worker_ctx, "delete coffee", "wamid.IN1")

    proposed = tool_result(model.requests[1])
    assert proposed["proposed"] is True
    assert "added by you" in proposed["summary"]
    assert [e["id"] for e in calendar.events] == ["coffee"]

    model.script(
        [
            call_tool("confirm_action", {"pending_action_id": proposed["pending_action_id"]}),
            say("Deleted Coffee."),
        ]
    )
    await _ask(client, db, worker_ctx, "yes", "wamid.IN2", NOW + timedelta(minutes=1))

    assert calendar.events == []
    assert [a["status"] for a in _actions(db)] == ["executed"]


async def test_a_payload_that_does_not_fit_the_action_type_is_refused_and_nothing_is_stored(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    model.script(
        [
            call_tool("propose_action", {"action_type": "delete_event", "payload": {"id": "x"}}),
            call_tool(
                "propose_action",
                {"action_type": "delete_event", "payload": {"event_id": "nope"}},
                "toolu_2",
            ),
            say("I could not find that event."),
        ]
    )

    await _ask(client, db, worker_ctx, "delete the thing", "wamid.IN1")

    assert "event_id" in tool_result(model.requests[1])["error"]
    assert "no event with that id" in tool_result(model.requests[2])["error"]
    assert _actions(db) == []


async def test_proposing_to_delete_an_event_google_returns_as_cancelled_says_there_is_none(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    dentist.cancel("dentist")  # deleted elsewhere; events.get still answers, status cancelled
    model.script([call_tool("propose_action", DELETE_DENTIST), say("I could not find it.")])

    await _ask(client, db, worker_ctx, "delete my dentist appointment", "wamid.IN1")

    assert "no event with that id" in tool_result(model.requests[1])["error"]
    assert _actions(db) == []


def test_the_migration_creates_pending_actions_and_round_trips(migrated_database: Engine) -> None:
    config = Config(str(ROOT / "alembic.ini"))
    url = migrated_database.url.render_as_string(hide_password=False)
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))

    def tables() -> list[str]:
        return inspect(migrated_database).get_table_names()

    assert "pending_actions" in tables()
    command.downgrade(config, "0004")
    try:
        assert "pending_actions" not in tables()
    finally:
        command.upgrade(config, "head")
    indexes = {i["name"]: i for i in inspect(migrated_database).get_indexes("pending_actions")}
    assert indexes["uq_pending_actions_one_open_per_user"]["unique"]

"""Pending Actions through the worker for the other two risky changes: moving a user-owned event
("move my dentist to Saturday 10am") and adding more than 3 events at once ("study sessions every
Tue and Thu for 3 weeks"). Both wait for the user's yes in a later message.

Same harness as the delete tests: real Postgres and Redis, a scripted model and a stateful fake
Calendar. The clock starts Thursday 2026-11-19, 10:00 in Chicago (CST, UTC-6).
"""

from datetime import UTC, datetime, timedelta
from itertools import count
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message
from tests.fakes import FakeCalendar, ScriptedAnthropic, call_tool, say, tool_result
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2026, 11, 19, 10, 0, tzinfo=CHICAGO)
MOVE_DENTIST = {
    "action_type": "update_event",
    "payload": {"event_id": "dentist", "start": "Saturday 10am"},
}
# Tue and Thu for 3 weeks, from Tuesday Nov 24, 7-9 PM.
STUDY_DAYS = ["2026-11-24", "2026-11-26", "2026-12-01", "2026-12-03", "2026-12-08", "2026-12-10"]
STUDY_SESSIONS = {
    "action_type": "bulk_create_events",
    "payload": {
        "events": [
            {"title": "Study session", "start": f"{day}T19:00", "end": f"{day}T21:00"}
            for day in STUDY_DAYS
        ]
    },
}


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 11, day, hour, minute, tzinfo=CHICAGO)


@pytest.fixture
def send(graph: Any) -> Any:
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


@pytest.fixture
def dentist(calendar: FakeCalendar) -> FakeCalendar:
    calendar.add_event("dentist", "Dentist appointment", at(20, 15), at(20, 16))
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
                "SELECT id, action_type, payload, summary, status, result "
                "FROM pending_actions ORDER BY created_at"
            )
        )
        return [dict(r._mapping) for r in rows]


def _times(calendar: FakeCalendar, event_id: str) -> tuple[str, str]:
    [event] = [e for e in calendar.events if e["id"] == event_id]
    return event["start"]["dateTime"], event["end"]["dateTime"]


async def _propose(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    proposal: dict[str, Any],
    body: str,
) -> dict[str, Any]:
    """Run ``body`` with the model proposing ``proposal``; what propose_action returned."""
    model.script([call_tool("propose_action", proposal), say("Shall I? Reply yes or no.")])
    await _ask(client, db, worker_ctx, body, "wamid.IN1")
    return tool_result(model.requests[-1])


async def _yes(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    action_id: str,
    reply: str,
) -> dict[str, Any]:
    """Run a later "yes" with the model confirming ``action_id``; what confirm_action returned."""
    model.script([call_tool("confirm_action", {"pending_action_id": action_id}), say(reply)])
    await _ask(client, db, worker_ctx, "yes", "wamid.IN2", NOW + timedelta(minutes=2))
    return tool_result(model.requests[-1])


# --- Moving a user-owned event ------------------------------------------------------------------


async def test_moving_a_user_owned_event_waits_for_a_later_yes_then_moves_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    proposed = await _propose(
        client, db, worker_ctx, model, MOVE_DENTIST, "move my dentist to Saturday 10am"
    )

    assert proposed["proposed"] is True
    summary = proposed["summary"]
    assert "Dentist appointment" in summary
    assert "Friday, Nov 20, 2026, 3:00 PM - 4:00 PM" in summary  # the old time
    assert "Saturday, Nov 21, 2026, 10:00 AM - 11:00 AM" in summary  # the new, same length
    assert dentist.patches == []
    assert _times(dentist, "dentist") == ("2026-11-20T15:00:00-06:00", "2026-11-20T16:00:00-06:00")
    [action] = _actions(db)
    assert (action["action_type"], action["status"]) == ("update_event", "open")

    reply = "Moved Dentist appointment to Saturday, Nov 21, 10:00 AM - 11:00 AM."
    confirmed = await _yes(client, db, worker_ctx, model, proposed["pending_action_id"], reply)

    assert confirmed["executed"] is True
    assert confirmed["result"]["updated"]["time"] == "10:00 AM - 11:00 AM"
    assert _times(dentist, "dentist") == ("2026-11-21T10:00:00-06:00", "2026-11-21T11:00:00-06:00")
    assert [a["status"] for a in _actions(db)] == ["executed"]
    assert sent_bodies(send)[-1] == reply


async def test_a_user_owned_move_onto_a_conflict_at_execution_ends_failed_naming_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    proposed = await _propose(
        client, db, worker_ctx, model, MOVE_DENTIST, "move my dentist to Saturday 10am"
    )
    dentist.add_event("haircut", "Haircut", at(21, 10, 30), at(21, 11, 30))  # booked meanwhile

    confirmed = await _yes(
        client,
        db,
        worker_ctx,
        model,
        proposed["pending_action_id"],
        "Haircut is now at that time, so I did not move it.",
    )

    assert (confirmed["executed"], confirmed["status"]) == (False, "failed")
    assert [c["title"] for c in confirmed["result"]["conflicts"]] == ["Haircut"]
    assert dentist.patches == []
    assert _times(dentist, "dentist") == ("2026-11-20T15:00:00-06:00", "2026-11-20T16:00:00-06:00")
    [action] = _actions(db)
    assert action["status"] == "failed"
    assert action["result"]["conflicts"][0]["title"] == "Haircut"


async def test_proposing_a_user_owned_move_onto_a_conflict_proposes_nothing_and_names_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    dentist.add_event("haircut", "Haircut", at(21, 10, 30), at(21, 11, 30))

    proposed = await _propose(
        client, db, worker_ctx, model, MOVE_DENTIST, "move my dentist to Saturday 10am"
    )

    assert proposed["proposed"] is False
    assert [c["title"] for c in proposed["conflicts"]] == ["Haircut"]
    assert _actions(db) == []


async def test_a_user_owned_rename_shows_the_change_and_applies_after_yes(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    rename = {
        "action_type": "update_event",
        "payload": {"event_id": "dentist", "title": "Dentist (cleaning)"},
    }
    proposed = await _propose(client, db, worker_ctx, model, rename, "call it dentist cleaning")

    assert "Dentist (cleaning)" in proposed["summary"]
    assert "Friday, Nov 20, 2026" in proposed["summary"]
    assert dentist.patches == []

    await _yes(client, db, worker_ctx, model, proposed["pending_action_id"], "Renamed it.")

    assert dentist.patches == [("dentist", {"summary": "Dentist (cleaning)"})]


async def test_a_move_whose_event_is_gone_at_execution_ends_failed(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    proposed = await _propose(
        client, db, worker_ctx, model, MOVE_DENTIST, "move my dentist to Saturday 10am"
    )
    dentist.events = []  # deleted in Google meanwhile

    confirmed = await _yes(
        client, db, worker_ctx, model, proposed["pending_action_id"], "It was already gone."
    )

    assert (confirmed["executed"], confirmed["status"]) == (False, "failed")
    assert confirmed["result"]["error"] == "event_gone"
    assert dentist.patches == []


async def test_a_move_whose_event_was_changed_in_google_meanwhile_ends_failed_and_changes_nothing(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    proposed = await _propose(
        client, db, worker_ctx, model, MOVE_DENTIST, "move my dentist to Saturday 10am"
    )
    [event] = dentist.events  # the user pushes it back an hour in Google meanwhile
    event["start"]["dateTime"] = at(20, 16).isoformat()
    event["end"]["dateTime"] = at(20, 17).isoformat()

    confirmed = await _yes(
        client, db, worker_ctx, model, proposed["pending_action_id"], "It changed; not moved."
    )

    assert (confirmed["executed"], confirmed["status"]) == (False, "failed")
    assert confirmed["result"]["error"] == "event_changed"
    assert confirmed["result"]["now"]["time"] == "4:00 PM - 5:00 PM"
    assert dentist.patches == []


# --- Bulk create --------------------------------------------------------------------------------


async def test_a_six_event_bulk_request_creates_nothing_until_yes_then_all_six_bot_created(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    proposed = await _propose(
        client,
        db,
        worker_ctx,
        model,
        STUDY_SESSIONS,
        "study sessions every Tue and Thu for 3 weeks, 7-9pm",
    )

    assert proposed["proposed"] is True
    summary = proposed["summary"]
    assert "6 events" in summary
    assert "Tuesday, Nov 24, 2026, 7:00 PM - 9:00 PM" in summary
    assert "Thursday, Dec 10, 2026, 7:00 PM - 9:00 PM" in summary
    assert calendar.inserts == []
    assert calendar.events == []
    [action] = _actions(db)
    assert (action["action_type"], action["status"]) == ("bulk_create_events", "open")

    reply = "Added 6 study sessions, Tue and Thu from Nov 24 to Dec 10, 7-9 PM."
    confirmed = await _yes(client, db, worker_ctx, model, proposed["pending_action_id"], reply)

    assert confirmed["executed"] is True
    assert len(confirmed["result"]["created"]) == 6
    assert confirmed["result"]["failed"] == []
    assert [e["start"]["dateTime"] for e in calendar.events] == [
        f"{day}T19:00:00-06:00" for day in STUDY_DAYS
    ]
    assert all(e["extendedProperties"]["private"]["botCreated"] == "true" for e in calendar.events)
    assert [a["status"] for a in _actions(db)] == ["executed"]
    assert sent_bodies(send)[-1] == reply


async def test_one_failed_bulk_insert_still_creates_the_rest_and_records_which_failed(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    proposed = await _propose(
        client, db, worker_ctx, model, STUDY_SESSIONS, "study sessions every Tue and Thu"
    )
    calendar.failing_inserts = {3}  # Google answers 500 to the third insert
    reply = "Added 5 of 6; the one on Tuesday, Dec 1 could not be added."

    confirmed = await _yes(client, db, worker_ctx, model, proposed["pending_action_id"], reply)

    result = confirmed["result"]
    assert confirmed["executed"] is True
    assert result["partial"] is True
    assert len(result["created"]) == 5
    [failed] = result["failed"]
    assert failed["title"] == "Study session"
    assert failed["date"] == "Tuesday, Dec 1, 2026"
    assert "not created" in result["note"]
    assert len(calendar.events) == 5
    assert "2026-12-01T19:00:00-06:00" not in [e["start"]["dateTime"] for e in calendar.events]
    [action] = _actions(db)
    assert action["status"] == "executed"
    assert action["result"]["failed"][0]["date"] == "Tuesday, Dec 1, 2026"
    assert sent_bodies(send)[-1] == reply


async def test_a_bulk_add_where_every_insert_fails_ends_failed(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    proposed = await _propose(
        client, db, worker_ctx, model, STUDY_SESSIONS, "study sessions every Tue and Thu"
    )
    calendar.failing_inserts = set(range(1, 7))

    confirmed = await _yes(
        client, db, worker_ctx, model, proposed["pending_action_id"], "None could be added."
    )

    assert (confirmed["executed"], confirmed["status"]) == (False, "failed")
    assert confirmed["result"]["created"] == []
    assert len(confirmed["result"]["failed"]) == 6
    assert calendar.events == []


async def test_malformed_proposals_reach_the_model_as_errors_and_nothing_is_stored(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    dentist: FakeCalendar,
    send: Any,
) -> None:
    model.script(
        [
            call_tool(
                "propose_action",
                {"action_type": "update_event", "payload": {"event_id": "dentist"}},
            ),
            call_tool(
                "propose_action",
                {"action_type": "bulk_create_events", "payload": {"events": [{"title": "X"}]}},
                "toolu_2",
            ),
            say("Sorry, I could not set that up."),
        ]
    )

    await _ask(client, db, worker_ctx, "do the thing", "wamid.IN1")

    assert "Nothing to change" in tool_result(model.requests[1])["error"]
    assert "events" in tool_result(model.requests[2])["error"]
    assert _actions(db) == []
    assert dentist.patches == []


async def test_a_weekly_pattern_is_expanded_by_the_server_not_the_model(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    weekly = {
        "action_type": "bulk_create_events",
        "payload": {
            "events": [
                {
                    "title": "Study session",
                    "start": "Tuesday 7pm",
                    "end": "Tuesday 9pm",
                    "repeat_weekly": 3,
                },
                {
                    "title": "Study session",
                    "start": "2026-11-26T19:00",
                    "end": "2026-11-26T21:00",
                    "repeat_weekly": 3,
                },
            ]
        },
    }
    proposed = await _propose(
        client, db, worker_ctx, model, weekly, "study sessions every Tue and Thu for 3 weeks"
    )

    assert "6 events" in proposed["summary"]
    assert calendar.events == []

    await _yes(client, db, worker_ctx, model, proposed["pending_action_id"], "Added all 6.")

    assert [e["start"]["dateTime"] for e in calendar.events] == [
        f"{day}T19:00:00-06:00" for day in STUDY_DAYS
    ]

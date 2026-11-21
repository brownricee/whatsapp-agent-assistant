"""Moving and editing events through the worker: "move my gym block to Friday", end to end. A
Bot-created Event is patched directly after a conflict check; one occurrence of a recurring event
moves alone; a user-owned event is refused in code.

Same harness as the create tests: real Postgres and Redis, a scripted model and a stateful fake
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


def _times(calendar: FakeCalendar, event_id: str) -> tuple[str, str]:
    [event] = [e for e in calendar.events if e["id"] == event_id]
    return event["start"]["dateTime"], event["end"]["dateTime"]


async def test_move_my_gym_block_to_friday_keeps_its_length_and_states_the_new_time(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("gym", "Gym block", at(19, 17), at(19, 18, 30), bot_created=True)
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "Moved Gym block to Friday, Nov 20, 2026, 5:00 PM - 6:30 PM."
    model.script(
        [
            call_tool("search_events", {"query": "gym"}, "toolu_1"),
            call_tool("update_event", {"event_id": "gym", "start": "Friday 5pm"}, "toolu_2"),
            say(reply),
        ]
    )

    await _ask(client, db, worker_ctx, "move my gym block to Friday")

    [found] = tool_result(model.requests[1])["events"]
    assert found["id"] == "gym"  # the model learns the id it passes to update_event
    assert _times(calendar, "gym") == ("2026-11-20T17:00:00-06:00", "2026-11-20T18:30:00-06:00")
    result = tool_result(model.requests[2])
    assert result["updated"] is True
    assert result["event"]["date"] == "Friday, Nov 20, 2026"
    assert result["event"]["time"] == "5:00 PM - 6:30 PM"
    assert sent_bodies(send) == [reply]


async def test_a_move_to_just_a_day_keeps_the_events_time_of_day_and_length(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("gym", "Gym block", at(19, 17), at(19, 18, 30), bot_created=True)
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("update_event", {"event_id": "gym", "start": "Friday"}), say("Moved.")])

    await _ask(client, db, worker_ctx, "move my gym block to Friday")

    assert tool_result(model.requests[1])["updated"] is True
    assert _times(calendar, "gym") == ("2026-11-20T17:00:00-06:00", "2026-11-20T18:30:00-06:00")


async def test_a_move_onto_a_conflict_changes_nothing_and_names_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("gym", "Gym block", at(19, 17), at(19, 18, 30), bot_created=True)
    calendar.add_event("e1", "Dinner with Sam", at(20, 18), at(20, 19))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    reply = "That overlaps Dinner with Sam (6-7 PM). Move it anyway?"
    model.script(
        [call_tool("update_event", {"event_id": "gym", "start": "Friday 5pm"}), say(reply)]
    )

    await _ask(client, db, worker_ctx, "move my gym block to Friday 5pm")

    refused = tool_result(model.requests[1])
    assert refused["updated"] is False
    assert [(c["title"], c["time"]) for c in refused["conflicts"]] == [
        ("Dinner with Sam", "6:00 PM - 7:00 PM")
    ]
    assert calendar.patches == []
    assert _times(calendar, "gym") == ("2026-11-19T17:00:00-06:00", "2026-11-19T18:30:00-06:00")
    assert sent_bodies(send) == [reply]


async def test_moving_within_its_own_slot_is_not_a_conflict_with_itself(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("gym", "Gym block", at(19, 17), at(19, 18, 30), bot_created=True)
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [call_tool("update_event", {"event_id": "gym", "start": "Thursday 5:30pm"}), say("Done.")]
    )

    await _ask(client, db, worker_ctx, "push gym back half an hour")

    assert tool_result(model.requests[1])["updated"] is True
    assert _times(calendar, "gym") == ("2026-11-19T17:30:00-06:00", "2026-11-19T19:00:00-06:00")


async def test_rename_location_and_description_edits_apply(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("gym", "Gym block", at(19, 17), at(19, 18, 30), bot_created=True)
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    edits = {"event_id": "gym", "title": "Leg day", "location": "Rec", "description": "squats"}
    model.script([call_tool("update_event", edits), say("Renamed it Leg day at Rec.")])

    await _ask(client, db, worker_ctx, "rename gym to leg day at the rec, note squats")

    [event] = calendar.events
    assert (event["summary"], event["location"], event["description"]) == (
        "Leg day",
        "Rec",
        "squats",
    )
    assert _times(calendar, "gym") == ("2026-11-19T17:00:00-06:00", "2026-11-19T18:30:00-06:00")
    assert event["extendedProperties"]["private"]["botCreated"] == "true"
    result = tool_result(model.requests[1])
    assert (result["updated"], result["event"]["title"]) == (True, "Leg day")


async def test_moving_one_occurrence_of_a_recurring_event_changes_only_that_occurrence(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_weekly("gym", "Gym block", at(16, 17), at(16, 18), weeks=3, bot_created=True)
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [call_tool("update_event", {"event_id": "gym_1", "start": "Nov 24 7am"}), say("Moved.")]
    )

    await _ask(client, db, worker_ctx, "move next week's gym to tuesday 7am")

    assert _times(calendar, "gym_0") == ("2026-11-16T17:00:00-06:00", "2026-11-16T18:00:00-06:00")
    assert _times(calendar, "gym_1") == ("2026-11-24T07:00:00-06:00", "2026-11-24T08:00:00-06:00")
    assert _times(calendar, "gym_2") == ("2026-11-30T17:00:00-06:00", "2026-11-30T18:00:00-06:00")
    result = tool_result(model.requests[1])
    assert result["updated"] is True
    assert "Only this occurrence" in result["note"]


async def test_update_event_on_a_user_owned_event_changes_nothing_and_says_use_propose_action(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("dentist", "Dentist", at(20, 14), at(20, 15))
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [
            call_tool("update_event", {"event_id": "dentist", "start": "Monday 2pm"}),
            say("That is your own event; I need your confirmation to move it."),
        ]
    )

    await _ask(client, db, worker_ctx, "move my dentist to Monday 2pm")

    result = tool_result(model.requests[1])
    assert "propose_action" in result["error"]
    assert calendar.patches == []
    assert _times(calendar, "dentist") == (
        "2026-11-20T14:00:00-06:00",
        "2026-11-20T15:00:00-06:00",
    )


async def test_update_event_on_an_event_google_returns_as_cancelled_says_there_is_none(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
) -> None:
    calendar.add_event("gym", "Gym block", at(19, 17), at(19, 18, 30), bot_created=True)
    calendar.cancel("gym")  # deleted elsewhere; events.get still answers, status cancelled
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script(
        [call_tool("update_event", {"event_id": "gym", "start": "Friday 5pm"}), say("Not found.")]
    )

    await _ask(client, db, worker_ctx, "move my gym block to Friday 5pm")

    assert "no event with that id" in tool_result(model.requests[1])["error"]
    assert calendar.patches == []

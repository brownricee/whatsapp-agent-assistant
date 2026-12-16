"""Deadlines onto the calendar after "yes" (#51): the ``add_deadlines_to_calendar`` Pending Action.

The worker seam: a syllabus PDF goes in through the real ``process_message`` job (real Postgres
and Redis, the scripted model playing course detection, extraction and the agent's turns), then
the owner's later text messages. What is checked is the reply, the Pending Action, the fake
Calendar's events and each Deadline's ``calendar_event_id``.

The clock is Tuesday 2026-09-01, 10:00 in Chicago (CDT, UTC-5), early in Fall 2026.
"""

from datetime import UTC, datetime, timedelta
from itertools import count
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message
from tests.fakes import (
    FakeCalendar,
    FakeWhatsAppMedia,
    ScriptedAnthropic,
    call_tool,
    say,
    tool_result,
)
from tests.integration.test_worker_syllabus_deadlines import deadline, extract
from tests.integration.test_worker_syllabus_intake import detect, send_pdf
from tests.pdfs import syllabus_bytes
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2026, 9, 1, 10, 0, tzinfo=CHICAGO)

HW1 = deadline("Homework 1", "assignment", "2026-09-11", time="23:00")
MIDTERM = {**deadline("Midterm 1", "exam", "2026-10-08", time="19:00"), "end_time": "21:00"}
QUIZ3 = deadline("Quiz 3", "quiz", "2026-10-20", confidence=0.5)  # unsure: needs checking
MIDTERM2 = deadline("Midterm 2", "exam", "2026-11-05", time="19:00")  # only a start: 1 hour
FINAL = deadline("Final Exam", "exam", "2026-12-10")  # no time: all day


@pytest.fixture
def send(graph: Any) -> Any:
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


async def _syllabus(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    *deadlines: dict[str, Any],
) -> None:
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    model.script([detect(), extract(*deadlines)])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))


async def _say(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    body: str,
    turns: list[Any],
    minutes: int,
) -> dict[str, Any]:
    """The owner texts ``body`` ``minutes`` after NOW, the model playing ``turns``; the result of
    the first tool the model called."""
    model.script(turns)
    worker_ctx["clock"] = lambda: (NOW + timedelta(minutes=minutes)).astimezone(UTC)
    before = len(model.requests)
    inbound_id = await receive_text(client, db, f"wamid.IN{minutes}", body)
    await process_message(worker_ctx, str(inbound_id))
    return tool_result(model.requests[before + 1])


async def _yes(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    minutes: int = 2,
) -> dict[str, Any]:
    return await _say(
        client,
        db,
        worker_ctx,
        model,
        "yes",
        [call_tool("confirm_action", {"pending_action_id": _open_action(db)["id"]}), say("Done.")],
        minutes,
    )


def _actions(db: Engine) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT id, action_type, summary, status, result FROM pending_actions "
                "ORDER BY created_at"
            )
        )
        return [dict(r._mapping) for r in rows]


def _open_action(db: Engine) -> dict[str, Any]:
    [action] = [a for a in _actions(db) if a["status"] == "open"]
    return {**action, "id": str(action["id"])}


def _event_ids(db: Engine) -> dict[str, str | None]:
    with db.connect() as conn:
        rows = conn.execute(text("SELECT title, calendar_event_id FROM deadlines")).all()
    return {row.title: row.calendar_event_id for row in rows}


def _deadline_id(db: Engine, title: str) -> str:
    with db.connect() as conn:
        return str(
            conn.execute(text("SELECT id FROM deadlines WHERE title = :t"), {"t": title}).scalar()
        )


def _inserted(calendar: FakeCalendar) -> dict[str, dict[str, Any]]:
    """What each events.insert asked for, by title: start, end and whether shown as Free."""
    return {
        body["summary"]: {
            "start": body["start"],
            "end": body["end"],
            "free": body.get("transparency") == "transparent",
            "bot": body["extendedProperties"]["private"]["botCreated"] == "true",
        }
        for body in calendar.inserts
    }


def _at(day: str, clock: str) -> dict[str, str]:
    moment = datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=CHICAGO)
    return {"dateTime": moment.isoformat()}


async def test_a_syllabus_proposes_its_confident_deadlines_and_yes_puts_them_on_the_calendar(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    await _syllabus(client, db, worker_ctx, media, model, HW1, MIDTERM, QUIZ3)

    [reply] = sent_bodies(send)
    assert reply.endswith("\n\nAdd 2 deadlines to your calendar? Reply yes or no.")
    [action] = _actions(db)
    assert (action["action_type"], action["status"]) == ("add_deadlines_to_calendar", "open")
    assert calendar.inserts == []

    confirmed = await _yes(client, db, worker_ctx, model)

    assert confirmed["executed"] is True
    assert _inserted(calendar) == {
        "CS 429: Homework 1 due": {  # a zero-length Free marker at the due time
            "start": _at("2026-09-11", "23:00"),
            "end": _at("2026-09-11", "23:00"),
            "free": True,
            "bot": True,
        },
        "CS 429: Midterm 1": {  # Busy over the stated span
            "start": _at("2026-10-08", "19:00"),
            "end": _at("2026-10-08", "21:00"),
            "free": False,
            "bot": True,
        },
    }
    ids = _event_ids(db)
    assert {ids["Homework 1"], ids["Midterm 1"]} == {"created_1", "created_2"}
    assert ids["Quiz 3"] is None


async def _add_those_too(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    titles: list[str],
    minutes: int,
) -> dict[str, Any]:
    """The owner says "add those too"; the model proposes the Deadlines ``titles``."""
    ids = [_deadline_id(db, t) for t in titles]
    proposal = {"action_type": "add_deadlines_to_calendar", "payload": {"deadline_ids": ids}}
    return await _say(
        client,
        db,
        worker_ctx,
        model,
        "add those too",
        [call_tool("propose_action", proposal), say("Shall I? Reply yes or no.")],
        minutes,
    )


async def test_the_ones_to_check_are_left_out_until_add_those_too_proposes_and_creates_them(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    await _syllabus(client, db, worker_ctx, media, model, HW1, QUIZ3, MIDTERM2, FINAL)
    [reply] = sent_bodies(send)
    assert reply.endswith("\n\nAdd 1 deadline to your calendar? Reply yes or no.")
    await _yes(client, db, worker_ctx, model)
    assert list(_inserted(calendar)) == ["CS 429: Homework 1 due"]

    proposed = await _add_those_too(
        client, db, worker_ctx, model, ["Quiz 3", "Midterm 2", "Final Exam"], minutes=4
    )

    assert proposed["proposed"] is True
    assert proposed["summary"] == (
        "Add 3 deadlines to your calendar: "
        "CS 429: Quiz 3 due, Tuesday, Oct 20, 2026, 11:59 PM; "
        "CS 429: Midterm 2, Thursday, Nov 5, 2026, 7:00 PM - 8:00 PM; "
        "CS 429: Final Exam, Thursday, Dec 10, 2026 (all day)"
    )
    assert len(calendar.inserts) == 1

    confirmed = await _yes(client, db, worker_ctx, model, minutes=6)

    assert confirmed["executed"] is True
    inserted = _inserted(calendar)
    assert inserted["CS 429: Quiz 3 due"] == {
        "start": _at("2026-10-20", "23:59"),
        "end": _at("2026-10-20", "23:59"),
        "free": True,
        "bot": True,
    }
    assert inserted["CS 429: Midterm 2"] == {  # only a start: 1 hour, Busy
        "start": _at("2026-11-05", "19:00"),
        "end": _at("2026-11-05", "20:00"),
        "free": False,
        "bot": True,
    }
    assert inserted["CS 429: Final Exam"] == {  # no time: all day, Free
        "start": {"date": "2026-12-10"},
        "end": {"date": "2026-12-11"},
        "free": True,
        "bot": True,
    }
    assert all(event_id is not None for event_id in _event_ids(db).values())


async def test_proposing_a_deadline_already_on_the_calendar_skips_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    await _syllabus(client, db, worker_ctx, media, model, HW1, QUIZ3)
    await _yes(client, db, worker_ctx, model)

    again = await _add_those_too(client, db, worker_ctx, model, ["Homework 1"], minutes=4)

    assert again["proposed"] is False
    assert again["already_on_calendar"] == ["Homework 1"]

    proposed = await _add_those_too(
        client, db, worker_ctx, model, ["Homework 1", "Quiz 3"], minutes=6
    )
    assert proposed["summary"] == (
        "Add 1 deadline to your calendar: CS 429: Quiz 3 due, Tuesday, Oct 20, 2026, 11:59 PM "
        "(already on it, skipped: Homework 1)"
    )
    await _yes(client, db, worker_ctx, model, minutes=8)
    assert [body["summary"] for body in calendar.inserts] == [
        "CS 429: Homework 1 due",
        "CS 429: Quiz 3 due",
    ]


async def test_a_failed_insert_leaves_the_rest_created_and_the_result_names_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    await _syllabus(client, db, worker_ctx, media, model, HW1, MIDTERM)
    calendar.failing_inserts = {1}  # Homework 1, the first by due time

    confirmed = await _yes(client, db, worker_ctx, model)

    assert confirmed["executed"] is True
    result = confirmed["result"]
    assert [c["title"] for c in result["created"]] == ["CS 429: Midterm 1"]
    assert [(f["title"], f["reason"]) for f in result["failed"]] == [
        ("CS 429: Homework 1 due", "Google Calendar error (HTTP 500)")
    ]
    assert result["partial"] is True
    assert _actions(db)[0]["status"] == "executed"
    ids = _event_ids(db)
    assert ids["Homework 1"] is None
    assert ids["Midterm 1"] == "created_1"


async def test_no_cancels_and_the_deadlines_stay_stored_and_off_the_calendar(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    await _syllabus(client, db, worker_ctx, media, model, HW1, MIDTERM)

    cancelled = await _say(
        client,
        db,
        worker_ctx,
        model,
        "no",
        [call_tool("cancel_action", {}), say("OK, I won't.")],
        minutes=2,
    )

    assert cancelled["cancelled"] is True
    assert _actions(db)[0]["status"] == "cancelled"
    assert calendar.inserts == []
    assert _event_ids(db) == {"Homework 1": None, "Midterm 1": None}


async def test_free_markers_are_not_conflicts_but_a_timed_exam_is(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    send: Any,
) -> None:
    await _syllabus(client, db, worker_ctx, media, model, HW1, MIDTERM)
    await _yes(client, db, worker_ctx, model)

    homework_night = await _say(
        client,
        db,
        worker_ctx,
        model,
        "am I free Sep 11 at night?",
        [
            call_tool(
                "find_free_time",
                {"when": "Sep 11", "earliest_hour": 20, "latest_hour": 24},
            ),
            say("Yes."),
        ],
        minutes=4,
    )
    exam_night = await _say(
        client,
        db,
        worker_ctx,
        model,
        "am I free Oct 8 at night?",
        [
            call_tool("find_free_time", {"when": "Oct 8", "earliest_hour": 18, "latest_hour": 22}),
            say("No."),
        ],
        minutes=6,
    )

    assert homework_night["conflicts"] == []
    assert [c["title"] for c in exam_night["conflicts"]] == ["CS 429: Midterm 1"]

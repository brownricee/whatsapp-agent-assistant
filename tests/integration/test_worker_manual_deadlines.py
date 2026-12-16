"""Deadlines added, fixed and removed by text (#52): ``add_deadline``, ``update_deadline`` and
``remove_deadline``.

The worker seam: the owner's text goes through the real ``process_message`` job (real Postgres
and Redis, the scripted model calling the tool). What is checked is the tool's result, the
stored Deadline and the fake Calendar. The clock is Tuesday 2026-09-01, 10:00 in Chicago (CDT,
UTC-5).
"""

import uuid
from datetime import UTC, datetime, time
from itertools import count
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message
from tests.fakes import FakeCalendar, ScriptedAnthropic, call_tool, say, tool_result
from tests.integration.test_worker_whats_due import course, deadline
from tests.support import SEND_URL, receive_text, send_ok

pytestmark = [pytest.mark.services]

CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2026, 9, 1, 10, 0, tzinfo=CHICAGO)
messages = count(1)


@pytest.fixture(autouse=True)
def send(graph: Any) -> Any:
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


@pytest.fixture
def cs429(db: Engine, linked_owner: uuid.UUID) -> uuid.UUID:
    return course(db, linked_owner, "CS 429")


async def _say(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    body: str,
    tool: str,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    """The owner texts ``body``; the model calls ``tool`` with ``tool_input``; its result."""
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    model.script([call_tool(tool, tool_input), say("Done.")])
    before = len(model.requests)
    inbound_id = await receive_text(client, db, f"wamid.IN{next(messages)}", body)
    await process_message(worker_ctx, str(inbound_id))
    return tool_result(model.requests[before + 1])


def _deadlines(db: Engine) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT id, course_id, document_id, title, type, due_at, time_assumed, "
                "calendar_event_id FROM deadlines ORDER BY created_at"
            )
        )
        return [dict(r._mapping) for r in rows]


def _id(db: Engine, title: str) -> str:
    [found] = [d for d in _deadlines(db) if d["title"] == title]
    return str(found["id"])


async def test_add_stores_a_manual_deadline_dated_by_the_date_resolution(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    cs429: uuid.UUID,
) -> None:
    result = await _say(
        client,
        db,
        worker_ctx,
        model,
        "add HW5 for CS 429 due Friday",
        "add_deadline",
        {"course_code": "cs429", "title": "HW5", "type": "assignment", "due": "Friday"},
    )

    assert result["added"] is True
    assert result["on_calendar"] is False
    [stored] = _deadlines(db)
    assert stored["course_id"] == cs429
    assert stored["document_id"] is None  # no Syllabus
    assert (stored["title"], stored["type"]) == ("HW5", "assignment")
    # Friday Sep 4, no time given: 11:59 PM assumed.
    assert stored["due_at"] == datetime(2026, 9, 4, 23, 59, tzinfo=CHICAGO)
    assert stored["time_assumed"] is True
    assert stored["calendar_event_id"] is None
    assert calendar.inserts == []


async def test_add_on_the_calendar_creates_its_event_at_once_and_keeps_its_id(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    cs429: uuid.UUID,
) -> None:
    result = await _say(
        client,
        db,
        worker_ctx,
        model,
        "add the CS 429 midterm Oct 8 7pm and put it on my calendar",
        "add_deadline",
        {
            "course_code": "CS 429",
            "title": "Midterm 1",
            "type": "exam",
            "due": "Oct 8 7pm",
            "on_calendar": True,
        },
    )

    assert result["on_calendar"] is True
    assert result["event"]["title"] == "CS 429: Midterm 1"
    # No Pending Action: the event exists already, Busy for 1 hour (only a start was given).
    with db.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM pending_actions")).scalar() == 0
    [inserted] = calendar.inserts
    assert inserted["summary"] == "CS 429: Midterm 1"
    assert inserted["start"]["dateTime"] == "2026-10-08T19:00:00-05:00"
    assert inserted["end"]["dateTime"] == "2026-10-08T20:00:00-05:00"
    assert inserted.get("transparency") != "transparent"
    [stored] = _deadlines(db)
    assert stored["calendar_event_id"] == "created_1"


def _projected(db: Engine, title: str, event_id: str) -> None:
    """``title`` was put on the calendar as ``event_id``."""
    with db.begin() as conn:
        conn.execute(
            text("UPDATE deadlines SET calendar_event_id = :e WHERE title = :t"),
            {"e": event_id, "t": title},
        )


def _untouched(calendar: FakeCalendar) -> bool:
    return calendar.inserts == [] and calendar.patches == [] and calendar.deletes == []


async def test_update_fixes_the_deadline_and_leaves_its_calendar_event_alone(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    deadline(db, linked_owner, cs429, "HW 5", datetime(2026, 9, 4, 17, 0, tzinfo=CHICAGO))
    _projected(db, "HW 5", "evt_hw5")

    result = await _say(
        client,
        db,
        worker_ctx,
        model,
        "HW5 is actually a project, called Project 1, due Monday",
        "update_deadline",
        {
            "deadline_id": _id(db, "HW 5"),
            "title": "Project 1",
            "type": "project",
            "due": "Monday",
        },
    )

    assert result["updated"] is True
    [stored] = _deadlines(db)
    assert (stored["title"], stored["type"]) == ("Project 1", "project")
    # A day alone keeps its time of day: Monday Sep 7, still 5 PM.
    assert stored["due_at"] == datetime(2026, 9, 7, 17, 0, tzinfo=CHICAGO)
    assert stored["calendar_event_id"] == "evt_hw5"
    assert _untouched(calendar)
    assert "not changed" in result["calendar"]


async def test_update_of_a_deadline_not_on_the_calendar_says_there_is_no_event(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    deadline(db, linked_owner, cs429, "HW 5", datetime(2026, 9, 4, 23, 59, tzinfo=CHICAGO))

    result = await _say(
        client,
        db,
        worker_ctx,
        model,
        "HW5 is due Thursday 5pm",
        "update_deadline",
        {"deadline_id": _id(db, "HW 5"), "due": "Thursday 5pm"},
    )

    [stored] = _deadlines(db)
    assert stored["title"] == "HW 5"
    assert stored["due_at"] == datetime(2026, 9, 3, 17, 0, tzinfo=CHICAGO)
    assert stored["time_assumed"] is False
    assert _untouched(calendar)
    assert "not on the calendar" in result["calendar"]


async def test_remove_deletes_the_deadline_and_leaves_its_calendar_event_alone(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    deadline(db, linked_owner, cs429, "HW 5", datetime(2026, 9, 4, 23, 59, tzinfo=CHICAGO))
    deadline(db, linked_owner, cs429, "HW 6", datetime(2026, 9, 11, 23, 59, tzinfo=CHICAGO))
    _projected(db, "HW 5", "evt_hw5")

    result = await _say(
        client,
        db,
        worker_ctx,
        model,
        "remove HW5, it was cancelled",
        "remove_deadline",
        {"deadline_id": _id(db, "HW 5")},
    )

    assert result["removed"] is True
    assert result["deadline"]["title"] == "HW 5"
    assert [d["title"] for d in _deadlines(db)] == ["HW 6"]
    assert _untouched(calendar)
    assert "not changed" in result["calendar"]


def _error(model: ScriptedAnthropic) -> str:
    """The error the last tool call returned, as the model saw it."""
    block = model.requests[-1]["messages"][-1]["content"][0]
    assert block["is_error"] is True
    message: str = tool_result(model.requests[-1])["error"]
    return message


async def test_add_for_an_unknown_course_code_is_refused(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    cs429: uuid.UUID,
) -> None:
    await _say(
        client,
        db,
        worker_ctx,
        model,
        "add HW1 for M 408D due Friday",
        "add_deadline",
        {"course_code": "M 408D", "title": "HW1", "type": "assignment", "due": "Friday"},
    )

    assert "no course M 408D" in _error(model)
    assert _deadlines(db) == []


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [("update_deadline", {"title": "Mine now"}), ("remove_deadline", {})],
)
async def test_another_users_deadline_is_refused(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    cs429: uuid.UUID,
    tool: str,
    tool_input: dict[str, Any],
) -> None:
    with db.begin() as conn:
        stranger: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES ('15550009999') RETURNING id")
        ).scalar_one()
    theirs = course(db, stranger, "CS 429")
    deadline(db, stranger, theirs, "Their HW", datetime(2026, 9, 4, 23, 59, tzinfo=CHICAGO))

    await _say(
        client,
        db,
        worker_ctx,
        model,
        "change that deadline",
        tool,
        {"deadline_id": _id(db, "Their HW"), **tool_input},
    )

    assert "no such deadline" in _error(model)
    assert [d["title"] for d in _deadlines(db)] == ["Their HW"]


def _sql(db: Engine, statement: str, **params: Any) -> None:
    with db.begin() as conn:
        conn.execute(text(statement), params)


def _row(db: Engine, title: str) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute(text("SELECT * FROM deadlines WHERE title = :t"), {"t": title}).one()
    return dict(row._mapping)


async def test_add_an_exam_with_its_end_puts_its_whole_span_on_the_calendar(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    cs429: uuid.UUID,
) -> None:
    await _say(
        client,
        db,
        worker_ctx,
        model,
        "CS 429 midterm Oct 8 7-9pm, put it on my calendar",
        "add_deadline",
        {
            "course_code": "CS 429",
            "title": "Midterm 1",
            "type": "exam",
            "due": "Oct 8 7pm",
            "end": "Oct 8 9pm",
            "on_calendar": True,
        },
    )

    [inserted] = calendar.inserts
    assert inserted["start"]["dateTime"] == "2026-10-08T19:00:00-05:00"
    assert inserted["end"]["dateTime"] == "2026-10-08T21:00:00-05:00"
    assert _row(db, "Midterm 1")["needs_check"] is False  # its span is stated, not assumed


async def test_moving_an_exam_keeps_its_length_and_a_new_type_drops_its_end(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    deadline(
        db, linked_owner, cs429, "Midterm", datetime(2026, 10, 8, 10, 0, tzinfo=CHICAGO), "exam"
    )
    _sql(
        db,
        "UPDATE deadlines SET due_time = :s, due_end_time = :e WHERE title = 'Midterm'",
        s=time(10, 0),
        e=time(12, 0),
    )

    await _say(
        client,
        db,
        worker_ctx,
        model,
        "the midterm moved to Oct 9 2pm",
        "update_deadline",
        {"deadline_id": _id(db, "Midterm"), "due": "Oct 9 2pm"},
    )

    moved = _row(db, "Midterm")
    assert moved["due_at"] == datetime(2026, 10, 9, 14, 0, tzinfo=CHICAGO)
    assert moved["due_end_time"] == time(16, 0)  # still 2 hours, not ending before it starts

    await _say(
        client,
        db,
        worker_ctx,
        model,
        "actually it's a project",
        "update_deadline",
        {"deadline_id": _id(db, "Midterm"), "type": "project"},
    )

    assert _row(db, "Midterm")["due_end_time"] is None


async def test_a_deadline_the_owner_fixed_no_longer_needs_checking(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    deadline(
        db, linked_owner, cs429, "Quiz 3", datetime(2026, 10, 20, 23, 59, tzinfo=CHICAGO), "quiz"
    )
    # An unsure reading of the Syllabus.
    _sql(db, "UPDATE deadlines SET confidence = 0.5, needs_check = true WHERE title = 'Quiz 3'")

    await _say(
        client,
        db,
        worker_ctx,
        model,
        "Quiz 3 is on Oct 22",
        "update_deadline",
        {"deadline_id": _id(db, "Quiz 3"), "due": "Oct 22"},
    )

    assert _row(db, "Quiz 3")["needs_check"] is False

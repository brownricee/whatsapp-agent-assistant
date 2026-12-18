"""'What's due this week?' answered from the stored Deadlines by ``get_deadlines`` (#49).

Same harness as the agent tests: real Postgres and Redis, a scripted model and a fake Calendar.
Deadlines are stored directly, as ingestion would have. The clock is fixed: Thursday
2026-11-19, 10:00 in Chicago (CST, UTC-6), so "this week" is Mon Nov 16 to Sun Nov 22.
"""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text

from app.agent.tools import MAX_LISTED
from app.worker import process_message
from tests.fakes import ScriptedAnthropic, call_tool, say, tool_result
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("calendar")]

CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2026, 11, 19, 10, 0, tzinfo=CHICAGO)


def at(month: int, day: int, hour: int = 23, minute: int = 59) -> datetime:
    return datetime(2026, month, day, hour, minute, tzinfo=CHICAGO)


def course(db: Engine, user_id: uuid.UUID, code: str) -> uuid.UUID:
    with db.begin() as conn:
        course_id: uuid.UUID = conn.execute(
            text(
                "INSERT INTO courses (user_id, code, term) VALUES (:u, :c, 'Fall 2026') "
                "RETURNING id"
            ),
            {"u": user_id, "c": code},
        ).scalar_one()
    return course_id


def deadline(
    db: Engine,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    title: str,
    due_at: datetime,
    kind: str = "assignment",
    *,
    time_assumed: bool = False,
    needs_check: bool = False,
) -> None:
    with db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO deadlines (user_id, course_id, title, type, due_at, time_assumed, "
                "date_text, source_text, confidence, needs_check) "
                "VALUES (:u, :c, :t, :k, :d, :a, 'x', 'x', 0.9, :n)"
            ),
            {
                "u": user_id,
                "c": course_id,
                "t": title,
                "k": kind,
                "d": due_at,
                "a": time_assumed,
                "n": needs_check,
            },
        )


async def ask(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    tool_input: dict[str, Any],
    body: str = "what's due this week?",
) -> dict[str, Any]:
    """The owner asks; the model calls get_deadlines with ``tool_input``; what the tool gave."""
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    model.script([call_tool("get_deadlines", tool_input), say("Here you go.")])
    inbound_id = await receive_text(client, db, "wamid.IN1", body)
    await process_message(worker_ctx, str(inbound_id))
    return tool_result(model.requests[1])


@pytest.fixture(autouse=True)
def send(graph: Any) -> Any:
    return graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))


@pytest.fixture
def cs429(db: Engine, linked_owner: uuid.UUID) -> uuid.UUID:
    return course(db, linked_owner, "CS 429")


async def test_whats_due_this_week_lists_the_deadlines_in_the_range_in_order(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    deadline(db, linked_owner, cs429, "Midterm 2", at(11, 20, 19, 0), "exam")
    deadline(db, linked_owner, cs429, "Homework 5", at(11, 17), time_assumed=True)
    deadline(db, linked_owner, cs429, "Homework 4", at(11, 13))  # last week
    deadline(db, linked_owner, cs429, "Homework 6", at(11, 23, 0, 0))  # next Monday

    result = await ask(client, db, worker_ctx, graph, model, {"start": "this week"})

    assert result["count"] == 2
    assert [(d["course"], d["title"], d["type"]) for d in result["deadlines"]] == [
        ("CS 429", "Homework 5", "assignment"),
        ("CS 429", "Midterm 2", "exam"),
    ]
    homework = result["deadlines"][0]
    assert (homework["due"], homework["time_assumed"]) == (
        "Tuesday, Nov 17, 2026, 11:59 PM",
        True,
    )
    assert result["range"] == {
        "start": "2026-11-16T00:00:00-06:00",
        "end_exclusive": "2026-11-23T00:00:00-06:00",
    }


async def test_an_empty_range_says_nothing_is_due(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
    send: Any,
) -> None:
    deadline(db, linked_owner, cs429, "Homework 4", at(11, 13))

    result = await ask(client, db, worker_ctx, graph, model, {"start": "this week"})

    assert (result["count"], result["deadlines"]) == (0, [])
    assert result["message"] == "Nothing due in this range."
    assert sent_bodies(send) == ["Here you go."]


async def test_course_range_and_type_filters_narrow_the_list(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    ee306 = course(db, linked_owner, "EE 306")
    deadline(db, linked_owner, cs429, "Midterm 2", at(11, 20, 19, 0), "exam")
    deadline(db, linked_owner, cs429, "Homework 5", at(11, 24))
    deadline(db, linked_owner, cs429, "Final exam", at(12, 12, 9, 0), "exam")
    deadline(db, linked_owner, cs429, "Final exam", at(1, 20, 9, 0).replace(year=2027), "exam")
    deadline(db, linked_owner, ee306, "Exam 2", at(11, 25, 18, 0), "exam")

    result = await ask(
        client,
        db,
        worker_ctx,
        graph,
        model,
        {"course_code": "cs429", "start": "this week", "end": "Dec 31", "type": "exam"},
        body="CS 429 exams through December?",
    )

    assert [(d["course"], d["title"], d["due"]) for d in result["deadlines"]] == [
        ("CS 429", "Midterm 2", "Friday, Nov 20, 2026, 7:00 PM"),
        ("CS 429", "Final exam", "Saturday, Dec 12, 2026, 9:00 AM"),
    ]


async def test_without_a_range_it_lists_what_is_due_from_now_on(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    deadline(db, linked_owner, cs429, "Homework 5", at(11, 18))  # already past
    deadline(db, linked_owner, cs429, "Homework 6", at(11, 19, 11, 0))
    deadline(db, linked_owner, cs429, "Final exam", at(12, 12, 9, 0), "exam")

    result = await ask(client, db, worker_ctx, graph, model, {}, body="what's due?")

    assert [d["title"] for d in result["deadlines"]] == ["Homework 6", "Final exam"]


async def test_another_users_deadlines_never_appear(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    with db.begin() as conn:
        other: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES ('15555550999') RETURNING id")
        ).scalar_one()
    their_cs429 = course(db, other, "CS 429")
    deadline(db, other, their_cs429, "Their homework", at(11, 20))
    deadline(db, linked_owner, cs429, "Homework 5", at(11, 20))

    result = await ask(
        client, db, worker_ctx, graph, model, {"course_code": "CS 429", "start": "this week"}
    )

    assert [d["title"] for d in result["deadlines"]] == ["Homework 5"]


async def test_a_long_list_of_deadlines_is_cut_to_the_limit_and_says_so(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    for n in range(MAX_LISTED + 5):  # one a day from tomorrow
        deadline(db, linked_owner, cs429, f"Homework {n:02d}", at(11, 20) + timedelta(days=n))

    result = await ask(client, db, worker_ctx, graph, model, {}, body="what's due?")

    assert result["count"] == MAX_LISTED
    assert [d["title"] for d in result["deadlines"]] == [
        f"Homework {n:02d}" for n in range(MAX_LISTED)
    ]
    assert result["truncated"] is True
    assert "narrow" in result["note"]


async def test_a_short_list_of_deadlines_is_not_cut(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
    cs429: uuid.UUID,
) -> None:
    for n in range(MAX_LISTED):
        deadline(db, linked_owner, cs429, f"Homework {n:02d}", at(11, 20) + timedelta(days=n))

    result = await ask(client, db, worker_ctx, graph, model, {}, body="what's due?")

    assert result["count"] == MAX_LISTED
    assert result["truncated"] is False
    assert "note" not in result

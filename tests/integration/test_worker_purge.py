"""The daily Purge of due Courses (#67).

The cron is called directly with the worker's own context and "today" set through its clock, as
the stranded-sweep tests do, against real Postgres and Redis. External HTTP is mocked with
nothing registered (respx), so any calendar request would fail the run. What is checked is the
database afterwards: which Courses are left, and whether anything of a Purged one remains.

A Course is due on its ``purge_after`` if set, else on its Term end + 14 days, where a missing
Term end falls back to the UT term table (Fall 2026 ends Mon 2026-12-14, so it is due 12-28).
"""

import uuid
from datetime import UTC, date, datetime
from itertools import count
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import Engine, text

from app.worker import process_message, purge_courses
from tests.fakes import FakeCalendar, ScriptedAnthropic, call_tool, say, tool_result
from tests.support import (
    CASCADE,
    CHICAGO,
    SEND_URL,
    add_course,
    chicago_clock,
    course_kept,
    course_purged,
    db_scalar,
    receive_text,
    send_ok,
    sent_bodies,
)

pytestmark = pytest.mark.services


@pytest.fixture
def run_on(worker_ctx: dict[str, Any], graph: Any) -> Any:
    """Run the cron on a day (Chicago, 03:00), with all external HTTP mocked and unregistered."""

    async def run(day: date) -> None:
        worker_ctx["clock"] = chicago_clock(day, 3)
        await purge_courses(worker_ctx)

    return run


async def test_a_due_course_is_purged_with_everything_stored_for_it_and_others_are_kept(
    db: Engine, owner: uuid.UUID, run_on: Any, graph: Any
) -> None:
    ended = add_course(db, owner, "CS 429", "Spring 2026", term_end=date(2026, 5, 4))
    running = add_course(db, owner, "CS 439", "Fall 2026", term_end=date(2026, 12, 14))

    await run_on(date(2026, 9, 1))

    assert course_purged(db, ended)
    assert course_kept(db, running)
    assert graph.calls.call_count == 0


async def test_a_course_is_due_on_term_end_plus_14_days_and_not_the_day_before(
    db: Engine, owner: uuid.UUID, run_on: Any
) -> None:
    course = add_course(db, owner, term_end=date(2026, 12, 14))

    await run_on(date(2026, 12, 27))
    assert course_kept(db, course)

    await run_on(date(2026, 12, 28))
    assert course_purged(db, course)


async def test_purge_after_overrides_term_end_plus_14(
    db: Engine, owner: uuid.UUID, run_on: Any
) -> None:
    kept_longer = add_course(
        db, owner, "CS 429", term_end=date(2026, 12, 14), purge_after=date(2027, 1, 27)
    )
    sooner = add_course(
        db, owner, "CS 439", term_end=date(2026, 12, 14), purge_after=date(2026, 12, 20)
    )

    await run_on(date(2026, 12, 28))

    assert course_kept(db, kept_longer)
    assert course_purged(db, sooner)

    await run_on(date(2027, 1, 27))

    assert course_purged(db, kept_longer)


async def test_the_ut_term_table_stands_in_for_a_missing_term_end(
    db: Engine, owner: uuid.UUID, run_on: Any
) -> None:
    from_table = add_course(db, owner, "CS 429", term="Fall 2026", term_end=None)
    unknown_term = add_course(db, owner, "CS 439", term="Fall 2019", term_end=None)
    no_term = add_course(db, owner, "M 408D", term=None, term_end=None)

    await run_on(date(2026, 12, 27))
    assert course_kept(db, from_table)

    await run_on(date(2026, 12, 28))
    assert course_purged(db, from_table)

    await run_on(date(2030, 1, 1))
    assert course_kept(db, unknown_term)
    assert course_kept(db, no_term)


async def test_a_busy_user_is_skipped_for_the_day_and_purged_on_the_next_run(
    db: Engine,
    owner: uuid.UUID,
    run_on: Any,
    redis_client: aioredis.Redis,
) -> None:
    course = add_course(db, owner, term_end=date(2026, 5, 4))
    lock_key = f"lock:user:{owner}"
    await redis_client.set(lock_key, "a-message-being-processed")

    await run_on(date(2026, 9, 1))

    assert course_kept(db, course)
    assert await redis_client.get(lock_key) == b"a-message-being-processed"
    await redis_client.delete(lock_key)

    await run_on(date(2026, 9, 2))

    assert course_purged(db, course)
    assert await redis_client.get(lock_key) is None


async def test_one_busy_user_does_not_hold_up_another(
    db: Engine, owner: uuid.UUID, run_on: Any, redis_client: aioredis.Redis
) -> None:
    other = db_scalar(db, "INSERT INTO users (wa_phone) VALUES ('15550000002') RETURNING id")
    busy = add_course(db, owner, term_end=date(2026, 5, 4))
    free = add_course(db, other, term_end=date(2026, 5, 4))
    await redis_client.set(f"lock:user:{owner}", "a-message-being-processed")

    await run_on(date(2026, 9, 1))

    assert course_kept(db, busy)
    assert course_purged(db, free)


def _snapshot(db: Engine) -> dict[str, list[Any]]:
    """Every row of courses and its cascaded tables, as stored."""
    with db.connect() as conn:
        return {
            table: sorted(
                (tuple(row) for row in conn.execute(text(f"SELECT * FROM {table}"))),  # noqa: S608
                key=str,
            )
            for table in ("courses", *CASCADE)
        }


async def test_a_second_run_on_the_same_day_changes_nothing(
    db: Engine, owner: uuid.UUID, run_on: Any
) -> None:
    ended = add_course(db, owner, "CS 429", term_end=date(2026, 5, 4))
    running = add_course(db, owner, "CS 439", term_end=date(2026, 12, 14))
    await run_on(date(2026, 9, 1))
    after_first = _snapshot(db)

    await run_on(date(2026, 9, 1))

    assert _snapshot(db) == after_first
    assert course_purged(db, ended)
    assert course_kept(db, running)


async def test_a_purge_leaves_the_calendar_alone_even_for_deadlines_on_it(
    db: Engine, linked_owner: uuid.UUID, run_on: Any, graph: Any
) -> None:
    course = add_course(db, linked_owner, term_end=date(2026, 5, 4))
    with db.begin() as conn:
        conn.execute(text("UPDATE deadlines SET calendar_event_id = 'evt_hw1'"))

    await run_on(date(2026, 9, 1))  # any request would hit respx unregistered and fail

    assert course_purged(db, course)
    assert graph.calls.call_count == 0


# A Pending Action naming a Purged Deadline, confirmed afterwards: through the real worker job, the
# scripted model playing the agent's turns, the fake Calendar behind the owner's Google link.


async def _text(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    at: datetime,
    body: str,
    turns: list[Any],
) -> dict[str, Any]:
    """The owner texts ``body`` at ``at``, the model playing ``turns``; the first tool's result."""
    model.script(turns)
    worker_ctx["clock"] = lambda: at.astimezone(UTC)
    before = len(model.requests)
    inbound_id = await receive_text(client, db, f"wamid.{body}", body)
    await process_message(worker_ctx, str(inbound_id))
    return tool_result(model.requests[before + 1])


async def test_confirming_a_pending_action_whose_deadline_was_purged_says_it_no_longer_exists(
    client: httpx.AsyncClient,
    db: Engine,
    linked_owner: uuid.UUID,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    graph: Any,
) -> None:
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    send = graph.post(SEND_URL).mock(side_effect=lambda _: next(replies))
    add_course(db, linked_owner, term_end=date(2026, 12, 14))  # due on Mon 2026-12-28
    db_scalar(
        db, "UPDATE google_credentials SET expires_at = '2027-01-01Z' RETURNING id"
    )  # still good
    homework = str(db_scalar(db, "SELECT id FROM deadlines WHERE title = 'Homework 1'"))
    proposal = {"action_type": "add_deadlines_to_calendar", "payload": {"deadline_ids": [homework]}}
    proposed = await _text(
        client,
        db,
        worker_ctx,
        model,
        datetime(2026, 12, 28, 2, 55, tzinfo=CHICAGO),
        "put homework 1 on my calendar",
        [call_tool("propose_action", proposal), say("Shall I? Reply yes or no.")],
    )
    assert proposed["proposed"] is True

    worker_ctx["clock"] = lambda: datetime(2026, 12, 28, 3, 0, tzinfo=CHICAGO).astimezone(UTC)
    await purge_courses(worker_ctx)

    confirmed = await _text(
        client,
        db,
        worker_ctx,
        model,
        datetime(2026, 12, 28, 3, 5, tzinfo=CHICAGO),
        "yes",
        [call_tool("confirm_action", {}), say("That deadline no longer exists.")],
    )

    assert confirmed["executed"] is False
    assert [(f["title"], f["reason"]) for f in confirmed["result"]["failed"]] == [
        ("CS 429: Homework 1 due", "the deadline no longer exists")
    ]
    assert calendar.inserts == []
    assert sent_bodies(send)[-1] == "That deadline no longer exists."
    assert (
        db_scalar(db, "SELECT status FROM messages WHERE wa_message_id = 'wamid.yes'") == "replied"
    )

"""Keeping a Course: "keep CS 429" delays its Purge by 30 days (#70).

The worker seam, as in ``test_worker_purge.py``: a text goes in, the real ``process_message`` job
runs against real Postgres and Redis with "now" set through its clock, and the scripted model
plays the agent's turns. What is checked is the tool result the model is given, the reply sent
and each Course's stored ``purge_after``; the daily Purge is then run to see it respects the date.

Fall 2026 ends Mon 2026-12-14 (stored, or from the UT term table), so on Mon 2026-12-28 a "keep"
moves the Purge to Wed 2027-01-27.
"""

import uuid
from datetime import date
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message, purge_courses
from tests.fakes import ScriptedAnthropic, call_tool, say, tool_result
from tests.support import (
    add_course,
    chicago_clock,
    course_kept,
    course_purged,
    next_wamid,
    receive_text,
    sent_bodies,
)

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("calendar")]


@pytest.fixture
def keep(
    client: httpx.AsyncClient,
    db: Engine,
    linked_any_day: uuid.UUID,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    send: Any,
) -> Any:
    """The owner says "keep <code>" on ``day`` (10:00 Chicago); the keep_course result."""

    async def run(day: date, code: str, reply: str = "Done.") -> dict[str, Any]:
        model.script([call_tool("keep_course", {"course_code": code}), say(reply)])
        worker_ctx["clock"] = chicago_clock(day)
        before = len(model.requests)
        inbound_id = await receive_text(client, db, next_wamid("wamid.keep"), f"keep {code}")
        await process_message(worker_ctx, str(inbound_id))
        return tool_result(model.requests[before + 1])

    return run


def purge_after(db: Engine, course_id: uuid.UUID) -> date | None:
    with db.connect() as conn:
        value: date | None = conn.execute(
            text("SELECT purge_after FROM courses WHERE id = :c"), {"c": course_id}
        ).scalar_one()
    return value


async def test_keeping_an_ended_course_moves_its_purge_to_30_days_from_today(
    db: Engine, linked_owner: uuid.UUID, keep: Any, send: Any
) -> None:
    course = add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))

    result = await keep(
        date(2026, 12, 28),
        "cs429",
        reply="Kept CS 429 (Fall 2026). It will be deleted on Wednesday, Jan 27, 2027.",
    )

    assert result == {
        "kept": [{"course": "CS 429 (Fall 2026)", "deleted_on": "Wednesday, Jan 27, 2027"}]
    }
    assert purge_after(db, course) == date(2027, 1, 27)
    assert sent_bodies(send) == [  # the Course is still in its window, so the warning follows
        "Kept CS 429 (Fall 2026). It will be deleted on Wednesday, Jan 27, 2027.\n\n"
        "CS 429 (Fall 2026) will be deleted on Wednesday, Jan 27, 2027. "
        "Say 'keep CS 429' to keep it 30 more days."
    ]


async def test_every_ended_course_with_the_code_is_kept_and_a_running_one_is_not(
    db: Engine, linked_owner: uuid.UUID, keep: Any
) -> None:
    spring = add_course(db, linked_owner, "CS 429", "Spring 2026", term_end=date(2026, 5, 4))
    fall = add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=None)  # UT table: 12-14
    spring_27 = add_course(db, linked_owner, "CS 429", "Spring 2027", term_end=date(2027, 5, 10))

    result = await keep(date(2026, 12, 28), "CS 429")

    assert result == {
        "kept": [
            {"course": "CS 429 (Spring 2026)", "deleted_on": "Wednesday, Jan 27, 2027"},
            {"course": "CS 429 (Fall 2026)", "deleted_on": "Wednesday, Jan 27, 2027"},
        ]
    }
    assert purge_after(db, spring) == date(2027, 1, 27)
    assert purge_after(db, fall) == date(2027, 1, 27)
    assert purge_after(db, spring_27) is None


async def test_a_code_whose_term_has_not_ended_is_not_due_for_deletion(
    db: Engine, linked_owner: uuid.UUID, keep: Any
) -> None:
    ends_today = add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))
    no_term_end = add_course(db, linked_owner, "CS 429", None, term_end=None)

    result = await keep(date(2026, 12, 14), "CS 429")

    assert result == {
        "kept": [],
        "message": "CS 429 isn't due for deletion: its term hasn't ended. Nothing was changed.",
    }
    assert purge_after(db, ends_today) is None
    assert purge_after(db, no_term_end) is None


async def test_a_code_with_no_term_end_anywhere_is_not_due_for_deletion(
    db: Engine, linked_owner: uuid.UUID, keep: Any
) -> None:
    no_term_end = add_course(db, linked_owner, "CS 429", None, term_end=None)

    result = await keep(date(2026, 12, 28), "CS 429")

    assert result == {
        "kept": [],
        "message": "CS 429 isn't due for deletion: it has no term end date, so it is never "
        "deleted. Nothing was changed.",
    }
    assert purge_after(db, no_term_end) is None


async def test_an_unknown_code_gets_the_course_lookup_error(
    db: Engine, linked_owner: uuid.UUID, keep: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Spring 2026", term_end=date(2026, 5, 4))

    result = await keep(date(2026, 12, 28), "CS 439")

    assert result == {
        "error": "The user has no course CS 439. Courses come from the syllabi they send; ask "
        "which course they mean."
    }


async def test_keeping_again_moves_the_date_again_and_the_daily_purge_follows_it(
    db: Engine, linked_owner: uuid.UUID, keep: Any, worker_ctx: dict[str, Any]
) -> None:
    course = add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))

    async def purge_on(day: date) -> None:
        worker_ctx["clock"] = chicago_clock(day, 3)
        await purge_courses(worker_ctx)

    await keep(date(2026, 12, 27), "CS 429")  # the day before it was due (12-28)
    await purge_on(date(2026, 12, 28))
    assert course_kept(db, course)

    again = await keep(date(2027, 1, 20), "CS 429")
    assert again == {
        "kept": [{"course": "CS 429 (Fall 2026)", "deleted_on": "Friday, Feb 19, 2027"}]
    }
    assert purge_after(db, course) == date(2027, 2, 19)

    await purge_on(date(2027, 1, 26))  # the first keep's date, 12-27 + 30
    assert course_kept(db, course)
    await purge_on(date(2027, 2, 18))
    assert course_kept(db, course)
    await purge_on(date(2027, 2, 19))
    assert course_purged(db, course)

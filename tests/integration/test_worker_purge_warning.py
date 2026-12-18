"""The Purge warning line in replies (#71).

The worker seam, as in ``test_worker_keep_course.py``: a text goes in, the real
``process_message`` job runs against real Postgres and Redis with "now" set through its clock, and
the scripted model plays the agent's turns. What is checked is the reply sent: the model's text,
then (after a blank line) one fixed line per Course in its warning window that has not been warned
about yet that day.

Fall 2026 ends Mon 2026-12-14 (stored, or from the UT term table), so its window runs from Tue
12-15 to its Purge date, Mon 12-28.
"""

import uuid
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine

from app.agent.service import WHATSAPP_TEXT_LIMIT
from app.worker import process_message
from tests.fakes import ScriptedAnthropic, call_tool, say
from tests.support import add_course, chicago_clock, next_wamid, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("calendar")]

WARNING = "{course} will be deleted on {day}. Say 'keep {code}' to keep it 30 more days."


@pytest.fixture
def ask(
    client: httpx.AsyncClient,
    db: Engine,
    linked_any_day: uuid.UUID,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    send: Any,
) -> Any:
    """The owner texts on ``day`` at ``hour`` (Chicago) and the model answers "Sure."; the reply
    sent. ``turns`` replaces the model's script; ``clock`` replaces the fixed one."""

    async def run(
        day: date,
        hour: int = 10,
        turns: list[Any] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> str:
        model.script(turns or [say("Sure.")])
        worker_ctx["clock"] = clock or chicago_clock(day, hour)
        inbound_id = await receive_text(client, db, next_wamid("wamid.warn"), "hi")
        await process_message(worker_ctx, str(inbound_id))
        return sent_bodies(send)[-1]

    return run


def warned(reply: str, *lines: str) -> str:
    return "\n\n".join([reply, "\n".join(lines)])


async def test_a_reply_inside_the_window_carries_the_warning_line(
    db: Engine, linked_owner: uuid.UUID, ask: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))

    assert await ask(date(2026, 12, 20)) == warned(
        "Sure.",
        WARNING.format(course="CS 429 (Fall 2026)", day="Monday, Dec 28, 2026", code="CS 429"),
    )


async def test_no_warning_up_to_the_term_end_day_or_for_a_course_with_no_term_end(
    db: Engine, linked_owner: uuid.UUID, ask: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))
    add_course(db, linked_owner, "M 408C", None, term_end=None)  # no term, so no table fallback

    assert await ask(date(2026, 12, 14), hour=23) == "Sure."


async def test_the_warning_is_still_given_on_the_purge_date_itself(
    db: Engine, linked_owner: uuid.UUID, ask: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=None)  # UT table: 12-14

    assert await ask(date(2026, 12, 28)) == warned(
        "Sure.",
        WARNING.format(course="CS 429 (Fall 2026)", day="Monday, Dec 28, 2026", code="CS 429"),
    )


async def test_a_second_reply_the_same_day_has_no_warning_and_the_next_days_does(
    db: Engine, linked_owner: uuid.UUID, ask: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))
    line = WARNING.format(course="CS 429 (Fall 2026)", day="Monday, Dec 28, 2026", code="CS 429")

    assert await ask(date(2026, 12, 20), hour=9) == warned("Sure.", line)
    assert await ask(date(2026, 12, 20), hour=23) == "Sure."  # 05:00 UTC on 12-21
    assert await ask(date(2026, 12, 21), hour=0) == warned("Sure.", line)


async def test_two_courses_in_their_window_each_get_their_line(
    db: Engine, linked_owner: uuid.UUID, ask: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))
    add_course(db, linked_owner, "M 408C", "Fall 2026", term_end=date(2026, 12, 11))
    add_course(db, linked_owner, "CS 439", "Spring 2027", term_end=date(2027, 5, 10))  # running

    assert await ask(date(2026, 12, 20)) == warned(
        "Sure.",
        WARNING.format(course="M 408C (Fall 2026)", day="Friday, Dec 25, 2026", code="M 408C"),
        WARNING.format(course="CS 429 (Fall 2026)", day="Monday, Dec 28, 2026", code="CS 429"),
    )


async def test_after_keep_the_line_shows_the_new_date(
    db: Engine, linked_owner: uuid.UUID, ask: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))
    kept_line = WARNING.format(
        course="CS 429 (Fall 2026)", day="Wednesday, Jan 20, 2027", code="CS 429"
    )

    keep = [call_tool("keep_course", {"course_code": "CS 429"}), say("Kept.")]
    assert await ask(date(2026, 12, 21), turns=keep) == warned("Kept.", kept_line)
    assert await ask(date(2026, 12, 22)) == warned("Sure.", kept_line)


async def test_a_reply_graph_refused_does_not_use_up_the_days_warning(
    db: Engine, linked_owner: uuid.UUID, ask: Any, send: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))
    line = WARNING.format(course="CS 429 (Fall 2026)", day="Monday, Dec 28, 2026", code="CS 429")
    responses = iter([httpx.Response(400, json={"error": {"code": 131030}}), send_ok("wamid.OK")])
    send.side_effect = lambda request: next(responses)

    assert await ask(date(2026, 12, 20), hour=9) == warned("Sure.", line)  # refused
    assert await ask(date(2026, 12, 20), hour=10) == warned("Sure.", line)


async def test_a_reply_at_the_length_limit_keeps_its_warning_line_whole(
    db: Engine, linked_owner: uuid.UUID, ask: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))
    line = WARNING.format(course="CS 429 (Fall 2026)", day="Monday, Dec 28, 2026", code="CS 429")

    reply = await ask(date(2026, 12, 20), turns=[say("x" * 5000)])

    assert len(reply) == WHATSAPP_TEXT_LIMIT
    assert reply.endswith("…\n\n" + line)
    assert reply.startswith("x" * 3000)


async def test_the_warning_follows_the_day_the_agent_ran_on_even_across_midnight(
    db: Engine, linked_owner: uuid.UUID, ask: Any
) -> None:
    add_course(db, linked_owner, "CS 429", "Fall 2026", term_end=date(2026, 12, 14))
    readings = iter([chicago_clock(date(2026, 12, 14), 23), chicago_clock(date(2026, 12, 15), 0)])

    def clock() -> datetime:  # the clock passes midnight into the window after its first reading
        return next(readings, chicago_clock(date(2026, 12, 15), 0))()

    assert await ask(date(2026, 12, 14), clock=clock) == "Sure."

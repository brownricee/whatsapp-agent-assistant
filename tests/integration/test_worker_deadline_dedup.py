"""A second Syllabus for the same Course stores only the Deadlines not already known (#53).

The worker seam, as in ``test_worker_course_match.py``: the owner sends a CS 429 syllabus, then a
second file for CS 429, answers "same course", and the agent passes the answer to
``assign_syllabus_course``. Its Deadlines are compared with the Course's by type, due date and
fuzzy title; only the new ones are stored, and they are the ones handed on to the calendar
proposal (``new_deadline_ids``).
"""

from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, text

from tests.fakes import FakeWhatsAppMedia, ScriptedAnthropic, call_tool, say, tool_result
from tests.integration.test_worker_course_match import answer, waiting_document
from tests.integration.test_worker_syllabus_deadlines import deadline, extract
from tests.integration.test_worker_syllabus_intake import detect, send_pdf
from tests.pdfs import syllabus_bytes
from tests.support import SEND_URL, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner", "calendar")]

HOMEWORK_1 = deadline("Homework 1", "assignment", "2026-09-11")
HOMEWORK_3 = deadline("Homework 3", "assignment", "2026-09-25")
MIDTERM_1 = deadline("Midterm 1", "exam", "2026-10-08", time="19:00", end_time="21:00")


@pytest.fixture
def send(graph: Any) -> Any:
    return graph.post(SEND_URL).mock(side_effect=[send_ok(f"wamid.OUT{n}") for n in range(1, 9)])


async def second_syllabus_same_course(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
    *,
    term: str = "Fall 2026",
    stated: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The owner sends a CS 429 syllabus for ``term`` with ``first``, then another CS 429 file
    with ``second`` (and the term dates it ``stated``, if any) and answers "same course"; what
    ``assign_syllabus_course`` returned."""
    model.script([detect(term=term), extract(*first), detect(term=term)])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )
    document_id, course_id = waiting_document(db)
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": document_id, "course_id": course_id}
            ),
            call_tool("report_syllabus", {"deadlines": second, **(stated or {})}),
            say("Done."),
        ]
    )
    await answer(client, db, worker_ctx, "same course")
    result: dict[str, Any] = tool_result(model.requests[-1])
    return result


def stored(db: Engine) -> list[Any]:
    """Every stored Deadline with the Syllabus it came from (1 or 2, in the order sent)."""
    with db.connect() as conn:
        return list(
            conn.execute(
                text(
                    "SELECT d.id, d.title, d.type, "
                    "dense_rank() OVER (ORDER BY doc.created_at) AS syllabus "
                    "FROM deadlines d JOIN documents doc ON doc.id = d.document_id "
                    "ORDER BY syllabus, d.due_at"
                )
            ).all()
        )


async def test_a_second_syllabus_for_the_same_course_stores_only_new_deadlines_and_counts_them(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    project = deadline("Final Project", "project", "2026-12-04")

    result = await second_syllabus_same_course(
        client,
        db,
        worker_ctx,
        media,
        model,
        first=[HOMEWORK_1, HOMEWORK_3, MIDTERM_1],
        second=[HOMEWORK_1, MIDTERM_1, project],
    )

    assert result["outcome"] == (
        "Got the CS 429 (Fall 2026) syllabus. "
        "Found 3 deadlines for CS 429: 1 new, 2 already known.\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    )
    rows = stored(db)
    assert [(r.syllabus, r.title) for r in rows] == [
        (1, "Homework 1"),
        (1, "Homework 3"),
        (1, "Midterm 1"),
        (2, "Final Project"),
    ]
    # The calendar proposal is for the new Deadlines only.
    assert result["new_deadline_ids"] == [str(rows[3].id)]


async def test_a_slightly_different_title_with_the_same_type_and_date_is_already_known(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    result = await second_syllabus_same_course(
        client,
        db,
        worker_ctx,
        media,
        model,
        first=[HOMEWORK_3, MIDTERM_1],
        second=[
            deadline("HW 3", "assignment", "2026-09-25", time="17:00"),
            deadline("Midterm #1", "exam", "2026-10-08", time="19:00"),
        ],
    )

    assert result["outcome"].endswith("Found 2 deadlines for CS 429: 0 new, 2 already known.")
    assert [(r.syllabus, r.title) for r in stored(db)] == [(1, "Homework 3"), (1, "Midterm 1")]
    assert result["new_deadline_ids"] == []


async def test_the_same_title_on_another_date_or_another_number_on_the_same_date_is_new(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    result = await second_syllabus_same_course(
        client,
        db,
        worker_ctx,
        media,
        model,
        first=[HOMEWORK_3],
        second=[
            deadline("Homework 3", "assignment", "2026-09-29"),  # moved: a different date
            deadline("Homework 4", "assignment", "2026-09-25"),
            deadline("Homework 3", "quiz", "2026-09-25"),  # a different type
        ],
    )

    assert result["outcome"].endswith(
        "Found 3 deadlines for CS 429.\n\nAdd 3 deadlines to your calendar? Reply yes or no."
    )
    rows = stored(db)
    assert sorted((r.syllabus, r.title, r.type) for r in rows) == [
        (1, "Homework 3", "assignment"),
        (2, "Homework 3", "assignment"),
        (2, "Homework 3", "quiz"),
        (2, "Homework 4", "assignment"),
    ]
    assert sorted(result["new_deadline_ids"]) == sorted(str(r.id) for r in rows if r.syllabus == 2)


async def test_the_new_deadlines_needing_a_check_are_listed_and_the_known_ones_are_not(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    unsure_quiz = deadline("Quiz 2", "quiz", "2026-10-20", confidence=0.5, date_text="Oct 20")
    unsure_homework = deadline("Homework 3", "assignment", "2026-09-25", confidence=0.5)

    result = await second_syllabus_same_course(
        client,
        db,
        worker_ctx,
        media,
        model,
        first=[HOMEWORK_3],
        second=[unsure_homework, unsure_quiz],
    )

    assert result["outcome"] == (
        "Got the CS 429 (Fall 2026) syllabus. "
        "Found 2 deadlines for CS 429: 1 new, 1 already known.\n"
        "Please check these:\n"
        "- Quiz 2: Tuesday, Oct 20, 2026, 11:59 PM (time assumed)"
    )


async def test_a_deadline_listed_twice_in_one_syllabus_is_stored_once(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    # Fall 2030 is not in the UT table, so the homework given by week stays undated.
    homework_3 = {
        **deadline("Homework 3", "assignment", None, date_text="Week 6, Thursday"),
        "week_number": 6,
        "weekday": "Thursday",
    }
    model.script(
        [
            detect(term="Fall 2030"),
            extract(
                deadline("Homework 1", "assignment", "2030-09-11"),
                homework_3,
                deadline("HW 1", "assignment", "2030-09-11"),  # the schedule table repeats it
                {**homework_3, "title": "HW 3"},
            ),
        ]
    )

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [
        "Got the CS 429 (Fall 2030) syllabus. Found 2 deadlines for CS 429.\n"
        "When does the term start for CS 429? I need the first day of classes to date "
        "1 deadline given by week.\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    ]
    assert [r.title for r in stored(db)] == ["Homework 1", "Homework 3"]


async def test_a_title_whose_words_are_all_in_the_other_on_the_same_date_is_already_known(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    result = await second_syllabus_same_course(
        client,
        db,
        worker_ctx,
        media,
        model,
        first=[deadline("Midterm", "exam", "2026-10-08", time="19:00", end_time="21:00")],
        second=[
            deadline("Midterm Exam", "exam", "2026-10-08", time="19:00", end_time="21:00"),
            deadline(
                "Midterm 2 Exam", "exam", "2026-10-08", time="19:00", end_time="21:00"
            ),  # numbers differ
        ],
    )

    assert result["outcome"].endswith(
        "Found 2 deadlines for CS 429: 1 new, 1 already known.\n\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    )
    assert [(r.syllabus, r.title) for r in stored(db)] == [(1, "Midterm"), (2, "Midterm 2 Exam")]

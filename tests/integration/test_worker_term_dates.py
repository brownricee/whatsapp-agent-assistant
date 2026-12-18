"""Relative dates ("Week 6, Thursday") and term dates for Deadlines (#50).

The worker seam, as in ``test_worker_syllabus_deadlines.py``: a document message goes in, the
real ``process_message`` job runs against real Postgres and Redis, and only outside HTTP is mocked
(the Graph routes and the scripted model). Term dates come from the Syllabus, else the UT term
table, else the owner's answer to the reply's question (``set_term_start``).

UT Fall 2026 (from the table) runs Mon Aug 24 to Mon Dec 14, 2026, so its Week 6 Thursday is
Oct 1.
"""

from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message
from tests.fakes import (
    FakeWhatsAppMedia,
    ScriptedAnthropic,
    call_tool,
    say,
    system_text,
    tool_result,
)
from tests.integration.test_worker_deadline_dedup import second_syllabus_same_course
from tests.integration.test_worker_syllabus_deadlines import deadline
from tests.integration.test_worker_syllabus_intake import detect, send_pdf
from tests.pdfs import syllabus_bytes
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

CHICAGO = ZoneInfo("America/Chicago")


def by_week(
    title: str, kind: str, week: int, weekday: str, *, time: str | None = None, **more: Any
) -> dict[str, Any]:
    """A Deadline the syllabus gives as a week and weekday, as the extraction model reports it."""
    found = deadline(title, kind, None, time=time, date_text=f"Week {week}, {weekday}", **more)
    return {**found, "week_number": week, "weekday": weekday}


def extract(*deadlines: dict[str, Any], **term: str) -> tuple[int, dict[str, Any]]:
    """The model's forced extraction tool call; ``term`` holds any term dates the syllabus
    states (``term_start_date``, ``term_end_date``)."""
    return call_tool("report_syllabus", {"deadlines": list(deadlines), **term})


HW3 = by_week("Homework 3", "assignment", 6, "Thursday")
MIDTERM = by_week("Midterm 1", "exam", 8, "Wednesday", time="19:00", end_time="21:00")


def stored(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(
            conn.execute(
                text(
                    "SELECT title, due_at, time_assumed, week_number, weekday, needs_check "
                    "FROM deadlines ORDER BY title"
                )
            ).all()
        )


def term_of_course(db: Engine) -> tuple[date | None, date | None]:
    with db.connect() as conn:
        row = conn.execute(text("SELECT term_start_date, term_end_date FROM courses")).one()
    return row.term_start_date, row.term_end_date


@pytest.fixture
def send(graph: Any) -> Any:
    return graph.post(SEND_URL).mock(side_effect=[send_ok(f"wamid.OUT{n}") for n in range(1, 9)])


async def test_relative_dates_in_a_known_ut_term_are_stored_with_their_due_dates(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), extract(HW3, MIDTERM)])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [
        "Got the CS 429 (Fall 2026) syllabus. Found 2 deadlines for CS 429.\n"
        "\n"
        "Add 2 deadlines to your calendar? Reply yes or no."
    ]
    homework, midterm = stored(db)
    assert homework.due_at == datetime(2026, 10, 1, 23, 59, tzinfo=CHICAGO).astimezone(UTC)
    assert (homework.time_assumed, homework.week_number, homework.weekday) == (True, 6, 3)
    assert midterm.due_at == datetime(2026, 10, 14, 19, 0, tzinfo=CHICAGO).astimezone(UTC)
    assert (midterm.time_assumed, midterm.needs_check) == (False, False)
    assert term_of_course(db) == (date(2026, 8, 24), date(2026, 12, 14))


async def test_term_dates_the_syllabus_states_override_the_ut_table(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    # Classes begin a week later than the table says, on Mon Aug 31: Week 6 is Oct 5 to 11.
    stated = {"term_start_date": "2026-08-31", "term_end_date": "2026-12-18"}
    model.script([detect(), extract(HW3, **stated)])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    [homework] = stored(db)
    assert homework.due_at == datetime(2026, 10, 8, 23, 59, tzinfo=CHICAGO).astimezone(UTC)
    assert term_of_course(db) == (date(2026, 8, 31), date(2026, 12, 18))


@pytest.mark.usefixtures("calendar")
async def test_an_unknown_term_asks_for_its_start_and_set_term_start_dates_those_deadlines(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    # Fall 2030 is not in the UT table and the syllabus states no term dates.
    lab = deadline("Lab 1", "assignment", "2030-09-03", time="17:00")
    quiz = by_week("Quiz 1", "quiz", 2, "Friday")
    model.script([detect(term="Fall 2030"), extract(HW3, lab, quiz)])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [
        "Got the CS 429 (Fall 2030) syllabus. Found 3 deadlines for CS 429.\n"
        "When does the term start for CS 429? I need the first day of classes to date "
        "2 deadlines given by week.\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    ]
    homework, lab_row, quiz_row = stored(db)
    assert (homework.due_at, homework.week_number, homework.weekday) == (None, 6, 3)
    assert (quiz_row.due_at, quiz_row.week_number, quiz_row.weekday) == (None, 2, 4)
    assert lab_row.due_at == datetime(2030, 9, 3, 17, 0, tzinfo=CHICAGO).astimezone(UTC)
    assert term_of_course(db) == (None, None)

    # The owner answers; classes began on Monday, Aug 26, 2030.
    model.script(
        [
            call_tool("set_term_start", {"course_code": "cs429", "term_start_date": "2030-08-26"}),
            say("Thanks, dated."),
            call_tool("get_deadlines", {"start": "2030-09-01", "end": "2030-10-31"}),
            say("Here you go."),
        ]
    )
    answer = await receive_text(client, db, "wamid.IN1", "classes started Aug 26")
    await process_message(worker_ctx, str(answer))

    resolved = tool_result(model.requests[3])  # after detection, extraction, the first turn
    assert resolved["course"] == "CS 429 (Fall 2030)"
    assert [(d["title"], d["due"]) for d in resolved["deadlines"]] == [
        ("Quiz 1", "Friday, Sep 6, 2030, 11:59 PM (time assumed)"),
        ("Homework 3", "Thursday, Oct 3, 2030, 11:59 PM (time assumed)"),
    ]
    assert "CS 429 (Fall 2030): 2 deadline(s) given by week" in system_text(model.requests[2])
    assert term_of_course(db) == (date(2030, 8, 26), None)

    question = await receive_text(client, db, "wamid.IN2", "what's due?")
    await process_message(worker_ctx, str(question))

    due = tool_result(model.requests[5])
    assert [d["title"] for d in due["deadlines"]] == ["Lab 1", "Quiz 1", "Homework 3"]


async def test_a_deadline_dated_outside_the_term_is_listed_under_please_check_these(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    # UT Fall 2026 ends Mon Dec 14: a Dec 18 project and a Week 18 quiz fall after it.
    late = deadline("Project", "project", "2026-12-18", time="17:00")
    model.script([detect(), extract(HW3, late, by_week("Quiz 9", "quiz", 18, "Monday"))])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [
        "Got the CS 429 (Fall 2026) syllabus. Found 3 deadlines for CS 429.\n"
        "Please check these:\n"
        "- Project: Friday, Dec 18, 2026, 5:00 PM\n"
        "- Quiz 9: Monday, Dec 21, 2026, 11:59 PM (time assumed)\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    ]
    assert [(r.title, r.needs_check) for r in stored(db)] == [
        ("Homework 3", False),
        ("Project", True),
        ("Quiz 9", True),
    ]


@pytest.mark.usefixtures("calendar")
async def test_a_deadline_dated_by_set_term_start_is_known_to_a_later_syllabus_of_the_course(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(term="Fall 2030"), extract(HW3)])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    model.script(
        [
            call_tool("set_term_start", {"course_code": "CS 429", "term_start_date": "2030-08-26"}),
            say("Dated."),
            detect(term="Fall 2030"),
        ]
    )
    reply = await receive_text(client, db, "wamid.IN1", "it started Aug 26")
    await process_message(worker_ctx, str(reply))
    # A second CS 429 file: the same homework, abbreviated, and a new lab.
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )
    with db.connect() as conn:
        document_id = str(
            conn.execute(text("SELECT id FROM documents WHERE course_id IS NULL")).scalar_one()
        )
        course_id = str(conn.execute(text("SELECT id FROM courses")).scalar_one())
    lab = deadline("Lab 1", "assignment", "2030-09-03")
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": document_id, "course_id": course_id}
            ),
            extract(by_week("HW 3", "assignment", 6, "Thursday"), lab),
            say("Done."),
        ]
    )
    same = await receive_text(client, db, "wamid.IN2", "same course")
    await process_message(worker_ctx, str(same))

    assert tool_result(model.requests[-1])["outcome"] == (
        "Got the CS 429 (Fall 2030) syllabus. "
        "Found 2 deadlines for CS 429: 1 new, 1 already known.\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    )
    homework, new_lab = stored(db)
    assert homework.due_at == datetime(2030, 10, 3, 23, 59, tzinfo=CHICAGO).astimezone(UTC)
    assert new_lab.title == "Lab 1"


@pytest.mark.usefixtures("calendar")
async def test_a_later_syllabus_stating_the_term_start_dates_the_deadlines_waiting_for_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    # Fall 2030 is not in the UT table: the first syllabus leaves Homework 3 undated. The
    # second states the first day of classes, Mon Aug 26, 2030, and lists Homework 3 again.
    result = await second_syllabus_same_course(
        client,
        db,
        worker_ctx,
        media,
        model,
        first=[HW3],
        second=[HW3, deadline("Lab 1", "assignment", "2030-09-03")],
        term="Fall 2030",
        stated={"term_start_date": "2030-08-26"},
    )

    assert result["outcome"] == (
        "Got the CS 429 (Fall 2030) syllabus. "
        "Found 2 deadlines for CS 429: 1 new, 1 already known.\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    )
    homework, lab = stored(db)
    assert homework.due_at == datetime(2030, 10, 3, 23, 59, tzinfo=CHICAGO).astimezone(UTC)
    assert lab.title == "Lab 1"
    assert term_of_course(db) == (date(2030, 8, 26), None)


def needs_check(db: Engine) -> dict[str, bool]:
    return {row.title: row.needs_check for row in stored(db)}


@pytest.mark.usefixtures("calendar")
async def test_a_term_start_given_later_checks_every_deadline_and_a_corrected_one_clears_the_check(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    # Fall 2030 is not in the UT table: nothing can be outside the term yet.
    lab = deadline("Lab 0", "assignment", "2030-08-20")
    unsure = deadline("Quiz 1", "quiz", "2030-09-10", confidence=0.5)
    model.script([detect(term="Fall 2030"), extract(HW3, lab, unsure)])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    assert needs_check(db) == {"Homework 3": False, "Lab 0": False, "Quiz 1": True}

    # Classes start Mon Aug 26: Lab 0, on Aug 20, is before the term.
    model.script(
        [
            call_tool("set_term_start", {"course_code": "CS 429", "term_start_date": "2030-08-26"}),
            say("Dated."),
        ]
    )
    reply = await receive_text(client, db, "wamid.IN1", "classes start Aug 26")
    await process_message(worker_ctx, str(reply))
    assert needs_check(db) == {"Homework 3": False, "Lab 0": True, "Quiz 1": True}

    # The owner corrects it to Mon Aug 19: Lab 0 is inside the term; Quiz 1 is still unsure.
    model.script(
        [
            call_tool("set_term_start", {"course_code": "CS 429", "term_start_date": "2030-08-19"}),
            say("Fixed."),
        ]
    )
    correction = await receive_text(client, db, "wamid.IN2", "sorry, Aug 19")
    await process_message(worker_ctx, str(correction))
    assert needs_check(db) == {"Homework 3": False, "Lab 0": False, "Quiz 1": True}


async def test_term_dates_a_later_syllabus_states_replace_the_ut_tables_and_recheck_deadlines(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
    calendar: Any,
) -> None:
    # The table's Fall 2026 ends Mon Dec 14, so a Dec 18 project needs checking at first; the
    # second syllabus says finals run to Fri Dec 18.
    project = deadline("Project", "project", "2026-12-18", time="17:00")
    await second_syllabus_same_course(
        client,
        db,
        worker_ctx,
        media,
        model,
        first=[project],
        second=[],
        stated={"term_start_date": "2026-08-24", "term_end_date": "2026-12-18"},
    )

    assert term_of_course(db) == (date(2026, 8, 24), date(2026, 12, 18))
    assert needs_check(db) == {"Project": False}


@pytest.mark.usefixtures("calendar")
async def test_the_owners_term_start_outranks_the_one_a_later_syllabus_states(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(term="Fall 2030"), extract(HW3)])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    model.script(
        [
            call_tool("set_term_start", {"course_code": "CS 429", "term_start_date": "2030-08-26"}),
            say("Dated."),
            detect(term="Fall 2030"),
        ]
    )
    reply = await receive_text(client, db, "wamid.IN1", "it started Aug 26")
    await process_message(worker_ctx, str(reply))
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )
    with db.connect() as conn:
        document_id = str(
            conn.execute(text("SELECT id FROM documents WHERE course_id IS NULL")).scalar_one()
        )
        course_id = str(conn.execute(text("SELECT id FROM courses")).scalar_one())
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": document_id, "course_id": course_id}
            ),
            extract(term_start_date="2030-09-02", term_end_date="2030-12-20"),
            say("Done."),
        ]
    )
    same = await receive_text(client, db, "wamid.IN2", "same course")
    await process_message(worker_ctx, str(same))

    # The owner gave no end, so the syllabus's is taken; their start is kept.
    assert term_of_course(db) == (date(2030, 8, 26), date(2030, 12, 20))
    [homework] = stored(db)
    assert homework.due_at == datetime(2030, 10, 3, 23, 59, tzinfo=CHICAGO).astimezone(UTC)


@pytest.mark.usefixtures("calendar")
async def test_a_term_start_after_the_courses_term_end_is_refused_and_changes_nothing(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    # UT Fall 2026 ends Mon Dec 14; a start in January with no new end makes no term.
    model.script([detect(), extract(HW3)])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    model.script(
        [
            call_tool("set_term_start", {"course_code": "CS 429", "term_start_date": "2027-01-11"}),
            say("That can't be right."),
        ]
    )
    reply = await receive_text(client, db, "wamid.IN1", "classes start Jan 11")
    await process_message(worker_ctx, str(reply))

    assert "after the term ends" in tool_result(model.requests[-1])["error"]
    assert term_of_course(db) == (date(2026, 8, 24), date(2026, 12, 14))
    assert needs_check(db) == {"Homework 3": False}


def terms_of_courses(db: Engine) -> dict[str, date | None]:
    with db.connect() as conn:
        rows = conn.execute(text("SELECT term, term_start_date FROM courses")).all()
    return {row.term: row.term_start_date for row in rows}


@pytest.mark.usefixtures("calendar")
async def test_set_term_start_asks_which_course_when_several_with_the_code_wait_unless_given_a_term(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    # Neither term is in the UT table, so both CS 429 Courses wait for their term start.
    model.script([detect(term="Fall 2030"), extract(HW3), detect(term="Spring 2031"), extract(HW3)])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )
    model.script(
        [
            call_tool("set_term_start", {"course_code": "CS 429", "term_start_date": "2031-01-13"}),
            say("Which one?"),
            call_tool(
                "set_term_start",
                {"course_code": "CS 429", "term": "spring 2031", "term_start_date": "2031-01-13"},
            ),
            say("Dated."),
        ]
    )
    reply = await receive_text(client, db, "wamid.IN1", "it starts Jan 13")
    await process_message(worker_ctx, str(reply))
    error = tool_result(model.requests[-1])["error"]
    assert "CS 429 (Fall 2030)" in error
    assert "CS 429 (Spring 2031)" in error
    assert terms_of_courses(db) == {"Fall 2030": None, "Spring 2031": None}

    which = await receive_text(client, db, "wamid.IN2", "the spring one")
    await process_message(worker_ctx, str(which))
    assert tool_result(model.requests[-1])["course"] == "CS 429 (Spring 2031)"
    assert terms_of_courses(db) == {"Fall 2030": None, "Spring 2031": date(2031, 1, 13)}

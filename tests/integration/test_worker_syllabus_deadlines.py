"""Deadlines from a Syllabus, and "what's due this week?" (#49).

The worker seam, as in ``test_worker_syllabus_intake.py``: a document message goes in, the real
``process_message`` job runs against real Postgres and Redis, and only outside HTTP is mocked (the
Graph send and media routes and the scripted model, which plays both the forced course-detection
and extraction calls). What is checked is the reply and the stored Deadlines.
"""

import uuid
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text

from app.core.config import get_settings
from app.worker import process_message
from tests.fakes import FakeWhatsAppMedia, ScriptedAnthropic, call_tool, say, tool_result
from tests.integration.test_worker_syllabus_intake import detect, send_pdf
from tests.pdfs import syllabus_bytes
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

CHICAGO = ZoneInfo("America/Chicago")


def deadline(
    title: str,
    kind: str,
    day: str | None,
    *,
    time: str | None = None,
    end_time: str | None = None,
    confidence: float = 0.95,
    date_text: str | None = None,
) -> dict[str, Any]:
    """One Deadline as the extraction model reports it."""
    return {
        "title": title,
        "type": kind,
        "date_text": date_text or day or "",
        "resolved_date": day,
        "time": time,
        "end_time": end_time,
        "confidence": confidence,
        "source_text": f"{title} is due {date_text or day}.",
    }


def extract(*deadlines: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """The model's forced extraction tool call."""
    return call_tool("report_syllabus", {"deadlines": list(deadlines)})


HW1 = deadline("Homework 1", "assignment", "2026-09-11", time="23:00")
MIDTERM = deadline(
    "Midterm 1", "exam", "2026-10-08", time="19:00", end_time="21:00", confidence=0.9
)
QUIZ3 = deadline("Quiz 3", "quiz", "2026-10-20", confidence=0.5, date_text="Oct 20")


def stored_deadlines(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(
            conn.execute(
                text(
                    "SELECT d.user_id, d.course_id, d.document_id, d.title, d.type, d.due_at, "
                    "d.time_assumed, d.date_text, d.source_text, d.confidence, d.needs_check "
                    "FROM deadlines d ORDER BY d.due_at"
                )
            ).all()
        )


@pytest.fixture
def send(graph: Any) -> Any:
    return graph.post(SEND_URL).mock(side_effect=[send_ok(f"wamid.OUT{n}") for n in range(1, 9)])


async def test_a_syllabus_stores_its_deadlines_and_replies_with_the_count_and_the_ones_to_check(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), extract(HW1, MIDTERM, QUIZ3)])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [
        "Got the CS 429 (Fall 2026) syllabus. Found 3 deadlines for CS 429.\n"
        "Please check these:\n"
        "- Quiz 3: Tuesday, Oct 20, 2026, 11:59 PM (time assumed)\n"
        "\n"
        "Add 2 deadlines to your calendar? Reply yes or no."
    ]
    rows = stored_deadlines(db)
    with db.connect() as conn:
        course_id, document_id = conn.execute(
            text("SELECT c.id, d.id FROM courses c JOIN documents d ON d.course_id = c.id")
        ).one()
    assert [(r.title, r.type, r.needs_check) for r in rows] == [
        ("Homework 1", "assignment", False),
        ("Midterm 1", "exam", False),
        ("Quiz 3", "quiz", True),
    ]
    assert rows[0].due_at == datetime(2026, 9, 11, 23, 0, tzinfo=CHICAGO).astimezone(UTC)
    assert rows[0].time_assumed is False
    assert {(r.course_id, r.document_id) for r in rows} == {(course_id, document_id)}
    assert rows[2].date_text == "Oct 20"
    assert rows[2].source_text == "Quiz 3 is due Oct 20."
    assert rows[2].confidence == 0.5


async def test_an_unusable_stored_timezone_falls_back_to_default_timezone(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEFAULT_TIMEZONE", "Europe/London")
    get_settings.cache_clear()
    with db.begin() as conn:
        conn.execute(text("UPDATE users SET timezone = 'Not/AZone'"))
    model.script([detect(), extract(HW1)])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    [hw1] = stored_deadlines(db)
    london = ZoneInfo("Europe/London")
    assert hw1.due_at == datetime(2026, 9, 11, 23, 0, tzinfo=london).astimezone(UTC)


async def test_a_deadline_without_a_time_is_due_at_1159_pm_in_the_user_timezone_and_marked_assumed(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    with db.begin() as conn:
        conn.execute(text("UPDATE users SET timezone = 'America/New_York'"))
    final = deadline("Final exam", "exam", "2026-12-12")  # an exam with no time: check it
    model.script([detect(), extract(deadline("Lab 2", "assignment", "2026-11-03"), final)])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    lab, exam = stored_deadlines(db)
    new_york = ZoneInfo("America/New_York")
    assert lab.due_at == datetime(2026, 11, 3, 23, 59, tzinfo=new_york).astimezone(UTC)
    assert (lab.time_assumed, lab.needs_check) == (True, False)
    assert exam.due_at == datetime(2026, 12, 12, 23, 59, tzinfo=new_york).astimezone(UTC)
    assert (exam.time_assumed, exam.needs_check) == (True, True)
    [reply] = sent_bodies(send)
    assert reply.endswith(
        "Found 2 deadlines for CS 429.\n"
        "Please check these:\n"
        "- Final exam: Saturday, Dec 12, 2026, 11:59 PM (time assumed)\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    )


INVALID = call_tool("report_syllabus", {"deadlines": [{**HW1, "confidence": 7, "type": "lecture"}]})


def ingestion_runs(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(
            conn.execute(
                text("SELECT kind, tool_calls, error FROM agent_runs ORDER BY created_at")
            ).all()
        )


async def test_an_extraction_that_fails_validation_is_retried_once(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), INVALID, extract(HW1)])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [
        "Got the CS 429 (Fall 2026) syllabus. Found 1 deadline for CS 429.\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    ]
    assert [r.title for r in stored_deadlines(db)] == ["Homework 1"]
    extraction = model.requests[1]
    assert extraction["tool_choice"] == {"type": "tool", "name": "report_syllabus"}
    assert "LC-3" in extraction["messages"][0]["content"]  # the whole syllabus text
    runs = ingestion_runs(db)
    assert [(r.kind, r.error) for r in runs] == [
        ("ingestion", None),  # course detection
        ("ingestion", "invalid_answer"),
        ("ingestion", None),
    ]
    assert runs[2].tool_calls[0]["name"] == "report_syllabus"


async def test_a_second_invalid_extraction_apologises_and_stores_no_deadlines_but_keeps_the_course(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), INVALID, INVALID])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    [reply] = sent_bodies(send)
    assert reply == (
        "Got the CS 429 (Fall 2026) syllabus. I couldn't read the deadlines in it, sorry."
    )
    assert stored_deadlines(db) == []
    with db.connect() as conn:
        assert conn.execute(text("SELECT code FROM courses")).scalar_one() == "CS 429"
        assert conn.execute(text("SELECT count(*) FROM documents")).scalar_one() == 1
    assert len(model.requests) == 3  # one detection, two extraction attempts, no more


@pytest.mark.usefixtures("calendar")
async def test_answering_the_course_question_extracts_the_deadlines_and_reports_them(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), extract(HW1), detect()])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )
    with db.connect() as conn:
        document_id: uuid.UUID = conn.execute(
            text("SELECT id FROM documents WHERE course_id IS NULL")
        ).scalar_one()
        course_id: uuid.UUID = conn.execute(text("SELECT id FROM courses")).scalar_one()
    model.script(
        [
            call_tool(
                "assign_syllabus_course",
                {"document_id": str(document_id), "course_id": str(course_id)},
            ),
            extract(MIDTERM, QUIZ3),
            say("Done."),
        ]
    )

    inbound_id = await receive_text(client, db, "wamid.IN1", "same course")
    await process_message(worker_ctx, str(inbound_id))

    assert tool_result(model.requests[-1])["outcome"] == (
        "Got the CS 429 (Fall 2026) syllabus. Found 2 deadlines for CS 429.\n"
        "Please check these:\n"
        "- Quiz 3: Tuesday, Oct 20, 2026, 11:59 PM (time assumed)\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    )
    assert model.requests[-2]["tool_choice"] == {"type": "tool", "name": "report_syllabus"}
    rows = stored_deadlines(db)
    assert [(r.title, r.document_id) for r in rows if r.document_id == document_id] == [
        ("Midterm 1", document_id),
        ("Quiz 3", document_id),
    ]
    assert {r.course_id for r in rows} == {course_id}

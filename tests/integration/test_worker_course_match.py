"""A Syllabus matching a Course the owner already has asks which Course it is for (#48).

The worker seam, as in the syllabus intake tests: real ``process_message`` against real Postgres
and Redis, with only the Graph routes and the scripted model mocked. The owner answers the
question in a later text message, and the agent passes the answer to ``assign_syllabus_course``.
"""

import uuid
from datetime import date
from typing import Any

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
from tests.integration.test_worker_syllabus_intake import (
    GOT_CS429,
    NO_DEADLINES,
    count,
    detect,
    send_pdf,
)
from tests.pdfs import syllabus_bytes
from tests.support import SEND_URL, chicago_clock, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

QUESTION = "Is this for CS 429 (Fall 2026), or a new course?"


@pytest.fixture(autouse=True)
def mid_term(worker_ctx: dict[str, Any]) -> None:
    """Fix the clock inside the Fall 2026 term, so no Purge warning line joins the replies."""
    worker_ctx["clock"] = chicago_clock(date(2026, 10, 1))


@pytest.fixture
def send(graph: Any) -> Any:
    return graph.post(SEND_URL).mock(side_effect=[send_ok(f"wamid.OUT{n}") for n in range(1, 9)])


async def send_two_cs429_pdfs(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    """The owner sends a CS 429 syllabus, then a second, different file for CS 429 too."""
    model.script([detect(), NO_DEADLINES, detect()])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )


async def test_a_second_pdf_for_the_same_code_and_term_is_stored_with_no_course_and_asks(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    await send_two_cs429_pdfs(client, db, worker_ctx, media, model)

    assert sent_bodies(send) == [GOT_CS429, QUESTION]
    assert count(db, "courses") == 1
    with db.connect() as conn:
        courses = [r.course_id for r in conn.execute(
            text("SELECT course_id FROM documents ORDER BY created_at")
        )]  # fmt: skip
    assert courses[0] is not None
    assert courses[1] is None


async def test_the_same_code_written_without_its_space_still_asks(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), NO_DEADLINES, detect(code="cs429")])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )

    assert sent_bodies(send) == [GOT_CS429, QUESTION]
    assert count(db, "courses") == 1


def waiting_document(db: Engine) -> tuple[str, str]:
    """The Syllabus awaiting the answer and the Course it matched, as the agent is shown them."""
    with db.connect() as conn:
        document_id = conn.execute(text("SELECT id FROM documents WHERE course_id IS NULL"))
        course_id = conn.execute(text("SELECT id FROM courses"))
        return str(document_id.scalar_one()), str(course_id.scalar_one())


async def answer(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], body: str
) -> None:
    inbound_id = await receive_text(client, db, "wamid.IN1", body)
    await process_message(worker_ctx, str(inbound_id))


@pytest.mark.usefixtures("calendar")
async def test_same_course_attaches_the_syllabus_to_the_existing_course(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    await send_two_cs429_pdfs(client, db, worker_ctx, media, model)
    document_id, course_id = waiting_document(db)
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": document_id, "course_id": course_id}
            ),
            NO_DEADLINES,  # the extraction that finishing the Syllabus runs
            say("Got the CS 429 (Fall 2026) syllabus."),
        ]
    )

    await answer(client, db, worker_ctx, "same course")

    system = system_text(model.requests[-3])
    assert document_id in system and course_id in system  # the agent is shown the question
    result = tool_result(model.requests[-1])
    assert result["assigned"] is True
    assert "Got the CS 429 (Fall 2026) syllabus." in result["outcome"]
    assert count(db, "courses") == 1
    with db.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM documents WHERE course_id = :c"), {
            "c": course_id
        }).scalar_one() == 2  # fmt: skip
    assert sent_bodies(send)[-1] == "Got the CS 429 (Fall 2026) syllabus."


@pytest.mark.usefixtures("calendar")
async def test_new_course_creates_a_second_course_with_the_same_code_and_term(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    await send_two_cs429_pdfs(client, db, worker_ctx, media, model)
    document_id, first_course_id = waiting_document(db)
    model.script(
        [
            call_tool("assign_syllabus_course", {"document_id": document_id, "new_course": True}),
            NO_DEADLINES,
            say("Got the CS 429 (Fall 2026) syllabus, as a new course."),
        ]
    )

    await answer(client, db, worker_ctx, "it's a new one")

    result = tool_result(model.requests[-1])
    assert (result["assigned"], result["new_course"]) == (True, True)
    with db.connect() as conn:
        courses = conn.execute(text("SELECT id, code, term FROM courses ORDER BY created_at")).all()
        doc_course: uuid.UUID = conn.execute(
            text("SELECT course_id FROM documents WHERE id = :d"), {"d": document_id}
        ).scalar_one()
    assert [(c.code, c.term) for c in courses] == [("CS 429", "Fall 2026")] * 2
    assert doc_course == courses[1].id != uuid.UUID(first_course_id)


async def test_a_pdf_for_a_different_code_or_term_creates_its_course_without_asking(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script(
        [
            detect(),
            NO_DEADLINES,
            detect(term="Spring 2027"),
            NO_DEADLINES,
            detect(code="CS 303E"),
            NO_DEADLINES,
        ]
    )
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs324e-fall2021.pdf"), wamid="wamid.PDF3"
    )

    assert sent_bodies(send) == [
        GOT_CS429,
        "Got the CS 429 (Spring 2027) syllabus. Found no deadlines for CS 429.",
        "Got the CS 303E (Fall 2026) syllabus. Found no deadlines for CS 303E.",
    ]
    assert count(db, "courses") == 3
    with db.connect() as conn:
        assert conn.execute(
            text("SELECT count(*) FROM documents WHERE course_id IS NULL")
        ).scalar_one() == 0  # fmt: skip


@pytest.mark.usefixtures("calendar")
async def test_a_waiting_syllabus_whose_course_is_gone_can_only_be_a_new_course(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    await send_two_cs429_pdfs(client, db, worker_ctx, media, model)
    document_id, _ = waiting_document(db)
    with db.begin() as conn:  # the matching Course is purged (its term is over)
        conn.execute(text("DELETE FROM courses"))
    model.script([say("Is it a new course?")])

    await answer(client, db, worker_ctx, "which course was that?")

    [line] = [ln for ln in system_text(model.requests[-1]).splitlines() if document_id in ln]
    assert line.endswith("matches no course any more; it can only be a new course")


def attached_document(db: Engine) -> str:
    """A Syllabus that already has its Course, so it is not waiting for an answer."""
    with db.connect() as conn:
        return str(
            conn.execute(text("SELECT id FROM documents WHERE course_id IS NOT NULL")).scalar_one()
        )


def documents_by_course(db: Engine) -> list[tuple[uuid.UUID, uuid.UUID | None]]:
    with db.connect() as conn:
        rows = conn.execute(text("SELECT id, course_id FROM documents ORDER BY id"))
        return [(r.id, r.course_id) for r in rows]


@pytest.mark.usefixtures("calendar")
async def test_assign_syllabus_course_refuses_a_syllabus_that_is_not_waiting_for_an_answer(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    await send_two_cs429_pdfs(client, db, worker_ctx, media, model)
    before = documents_by_course(db)
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": attached_document(db), "new_course": True}
            ),
            say("That syllabus is already filed."),
        ]
    )

    await answer(client, db, worker_ctx, "it's a new one")

    assert "not waiting" in tool_result(model.requests[-1])["error"]
    assert documents_by_course(db) == before
    assert count(db, "courses") == 1


@pytest.mark.usefixtures("calendar")
async def test_assign_syllabus_course_refuses_another_users_syllabus(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    await send_two_cs429_pdfs(client, db, worker_ctx, media, model)
    document_id, course_id = waiting_document(db)
    with db.begin() as conn:  # hand the waiting Syllabus to a different user
        other: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES ('15555550999') RETURNING id")
        ).scalar_one()
        conn.execute(
            text("UPDATE documents SET user_id = :u WHERE id = :d"), {"u": other, "d": document_id}
        )
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": document_id, "course_id": course_id}
            ),
            say("I can't find that syllabus."),
        ]
    )

    await answer(client, db, worker_ctx, "same course")

    assert "no such syllabus" in tool_result(model.requests[-1])["error"]
    assert document_id not in system_text(model.requests[-2])  # never shown to this user either
    with db.connect() as conn:
        assert conn.execute(
            text("SELECT course_id FROM documents WHERE id = :d"), {"d": document_id}
        ).scalar_one() is None  # fmt: skip

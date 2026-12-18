"""Syllabus Q&A by keyword search, with citations (#54).

The worker seam: a Syllabus PDF goes through the real intake job and is stored as chunks; the
owner's question goes through the real ``process_message`` job, and the scripted model calls
``search_syllabus``. Real Postgres (its ``english`` full-text search) and Redis; only outside HTTP
is mocked. What is checked is the tool's result the model is given, the rules in its system
prompt and what is stored.
"""

import uuid
from itertools import count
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
from tests.integration.test_worker_course_match import answer, send_two_cs429_pdfs, waiting_document
from tests.integration.test_worker_syllabus_intake import NO_DEADLINES, detect, send_pdf
from tests.integration.test_worker_whats_due import course
from tests.pdfs import syllabus_bytes
from tests.support import SEND_URL, receive_text, send_ok

pytestmark = [pytest.mark.services]

LATE_POLICY = "Policy for late assignments (both homework and programming)"
messages = count(1)


@pytest.fixture(autouse=True)
def send(graph: Any) -> Any:
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


def stored_chunks(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(
            conn.execute(
                text(
                    "SELECT user_id, document_id, course_id, section, page_start, content "
                    "FROM chunks ORDER BY page_start"
                )
            ).all()
        )


def chunk(
    db: Engine,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    section: str | None,
    page: int,
    content: str,
    embedding: list[float] | None = None,
) -> None:
    """A stored chunk of a Syllabus of ``course_id`` (its own Syllabus row, one per chunk), with
    ``embedding`` when given; ``section`` None for text under no heading."""
    with db.begin() as conn:
        document_id: uuid.UUID = conn.execute(
            text(
                "INSERT INTO documents (user_id, course_id, sha256, page_count, raw_text, "
                "detected_course) VALUES (:u, :c, :s, 1, :t, '{}') RETURNING id"
            ),
            {"u": user_id, "c": course_id, "s": uuid.uuid4().hex, "t": content},
        ).scalar_one()
        conn.execute(
            text(
                "INSERT INTO chunks (user_id, document_id, course_id, section, page_start, "
                "content, embedding) VALUES (:u, :d, :c, :s, :p, :t, CAST(:e AS vector))"
            ),
            {"u": user_id, "d": document_id, "c": course_id, "s": section, "p": page,
             "t": content, "e": None if embedding is None else str(embedding)},
        )  # fmt: skip


async def ask(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    body: str,
    tool_input: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """The owner asks ``body``; the model calls ``search_syllabus`` with ``tool_input``. The
    tool's result and the system prompt the model was given."""
    model.script([call_tool("search_syllabus", tool_input), say("Answered.")])
    before = len(model.requests)
    inbound_id = await receive_text(client, db, f"wamid.IN{next(messages)}", body)
    await process_message(worker_ctx, str(inbound_id))
    return tool_result(model.requests[before + 1]), system_text(model.requests[before])


@pytest.mark.usefixtures("linked_owner")
async def test_a_syllabus_is_stored_as_chunks_of_its_course_by_section(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    model.script([detect(), NO_DEADLINES])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    with db.connect() as conn:
        document = conn.execute(text("SELECT id, user_id, course_id FROM documents")).one()
    chunks = stored_chunks(db)
    assert {(c.user_id, c.document_id, c.course_id) for c in chunks} == {
        (document.user_id, document.id, document.course_id)
    }
    [late] = [c for c in chunks if c.section == LATE_POLICY]
    assert late.page_start == 4
    assert "medical or family emergency" in late.content


@pytest.mark.usefixtures("linked_owner", "calendar")
async def test_a_syllabus_waiting_for_its_course_gets_its_chunks_attached_with_it(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    await send_two_cs429_pdfs(client, db, worker_ctx, media, model)
    document_id, course_id = waiting_document(db)
    # Stored with its Syllabus, but no Course yet: not searchable.
    waiting = [c for c in stored_chunks(db) if str(c.document_id) == document_id]
    assert waiting and all(c.course_id is None for c in waiting)
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": document_id, "course_id": course_id}
            ),
            NO_DEADLINES,
            say("Got it."),
        ]
    )

    await answer(client, db, worker_ctx, "same course")

    attached = [c for c in stored_chunks(db) if str(c.document_id) == document_id]
    assert {str(c.course_id) for c in attached} == {course_id}


@pytest.mark.usefixtures("linked_owner", "calendar")
async def test_the_late_policy_question_is_answered_from_the_syllabus_with_a_citation(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    model.script([detect(), NO_DEADLINES])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    result, system = await ask(
        client,
        db,
        worker_ctx,
        model,
        "What's the late policy for CS 429?",
        {"query": "late policy", "course_code": "CS 429"},
    )

    top = result["results"][0]
    assert (top["course"], top["section"], top["page"]) == ("CS 429", LATE_POLICY, 4)
    assert top["citation"] == f"CS 429 syllabus, {LATE_POLICY} (p. 4)"
    assert "medical or family emergency" in top["content"]
    assert len(result["results"]) <= 5
    # The rules: cite the course, section and page, and never answer past the syllabus.
    assert '"CS 429 syllabus, Late Work (p. 3)"' in system
    assert "the syllabus doesn't say" in system


@pytest.mark.usefixtures("calendar")
async def test_a_question_with_no_course_searches_every_course_of_the_owner(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    cs429 = course(db, linked_owner, "CS 429")
    cs439 = course(db, linked_owner, "CS 439")
    chunk(db, linked_owner, cs429, "Late Work", 3, "Late work loses 10% per day.")
    chunk(db, linked_owner, cs439, "Late Policy", 2, "No late work is accepted.")
    chunk(db, linked_owner, cs439, "Grading", 1, "Exams are 60% of the grade.")

    result, _ = await ask(
        client, db, worker_ctx, model, "which of my classes take late work?", {"query": "late work"}
    )

    assert sorted(r["citation"] for r in result["results"]) == [
        "CS 429 syllabus, Late Work (p. 3)",
        "CS 439 syllabus, Late Policy (p. 2)",
    ]


@pytest.mark.usefixtures("calendar")
async def test_a_course_code_limits_the_search_to_that_course(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    cs429 = course(db, linked_owner, "CS 429")
    cs439 = course(db, linked_owner, "CS 439")
    chunk(db, linked_owner, cs429, "Late Work", 3, "Late work loses 10% per day.")
    chunk(db, linked_owner, cs439, "Late Policy", 2, "No late work is accepted.")

    result, _ = await ask(
        client,
        db,
        worker_ctx,
        model,
        "late policy cs439?",
        {"query": "late", "course_code": "cs439"},
    )

    assert [r["course"] for r in result["results"]] == ["CS 439"]


@pytest.mark.usefixtures("calendar")
async def test_sections_with_every_word_of_the_question_are_all_that_is_returned(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    cs429 = course(db, linked_owner, "CS 429")
    chunk(db, linked_owner, cs429, "Late Work", 3, "Late work loses 10% per day; late is late.")
    chunk(db, linked_owner, cs429, "Grading", 1, "Exams are 60% of the grade.")
    chunk(db, linked_owner, cs429, "Make-up Exams", 4, "A late exam needs a doctor's note.")

    result, _ = await ask(
        client, db, worker_ctx, model, "can I take the exam late?", {"query": "late exam"}
    )

    # Each of the others has one of the words, and "Late Work" has "late" more often.
    assert [r["section"] for r in result["results"]] == ["Make-up Exams"]


@pytest.mark.usefixtures("calendar")
async def test_when_no_section_has_every_word_any_word_is_enough(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    cs429 = course(db, linked_owner, "CS 429")
    chunk(db, linked_owner, cs429, "Late Work", 3, "Late work loses 10% per day; late is late.")
    chunk(db, linked_owner, cs429, "Grading", 1, "Exams are 60% of the grade.")
    chunk(db, linked_owner, cs429, "Attendance", 2, "Attendance is taken in every lecture.")

    result, _ = await ask(
        client, db, worker_ctx, model, "what's the late penalty?", {"query": "late penalty"}
    )

    # No section says "penalty"; the ones that say "late" are found.
    assert [r["section"] for r in result["results"]] == ["Late Work"]


@pytest.mark.usefixtures("calendar")
async def test_text_under_no_heading_is_cited_by_its_page(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    cs429 = course(db, linked_owner, "CS 429")
    chunk(db, linked_owner, cs429, None, 2, "Attendance is taken in every lecture.")

    result, _ = await ask(
        client, db, worker_ctx, model, "is attendance taken?", {"query": "attendance"}
    )

    [hit] = result["results"]
    assert (hit["section"], hit["citation"]) == ("p. 2", "CS 429 syllabus, p. 2")


@pytest.mark.usefixtures("calendar")
async def test_only_the_top_five_are_returned_best_first(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    cs429 = course(db, linked_owner, "CS 429")
    for page in range(1, 8):
        chunk(db, linked_owner, cs429, f"Section {page}", page, "Attendance is taken weekly.")
    chunk(db, linked_owner, cs429, "Attendance", 9, "Attendance attendance attendance matters.")

    result, _ = await ask(
        client, db, worker_ctx, model, "is attendance required?", {"query": "attendance"}
    )

    assert len(result["results"]) == 5
    assert result["results"][0]["section"] == "Attendance"


@pytest.mark.usefixtures("calendar")
async def test_nothing_relevant_says_the_syllabus_does_not_say(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    cs429 = course(db, linked_owner, "CS 429")
    chunk(db, linked_owner, cs429, "Late Work", 3, "Late work loses 10% per day.")

    result, _ = await ask(
        client,
        db,
        worker_ctx,
        model,
        "can I bring my dog to the exam?",
        {"query": "dog pets animals", "course_code": "CS 429"},
    )

    assert result["results"] == []
    assert "the syllabus doesn't say" in result["note"]


@pytest.mark.usefixtures("calendar")
async def test_an_unknown_course_code_is_an_error_result(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    course(db, linked_owner, "CS 429")

    result, _ = await ask(
        client,
        db,
        worker_ctx,
        model,
        "late policy for M 408D?",
        {"query": "late", "course_code": "M 408D"},
    )

    assert "M 408D" in result["error"]


@pytest.mark.usefixtures("calendar")
async def test_another_users_chunks_are_never_returned(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    with db.begin() as conn:
        stranger: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES ('15555550199') RETURNING id")
        ).scalar_one()
    theirs = course(db, stranger, "CS 429")
    chunk(db, stranger, theirs, "Late Work", 3, "Late work loses 10% per day.")
    mine = course(db, linked_owner, "CS 429")
    chunk(db, linked_owner, mine, "Grading", 1, "Exams are 60% of the grade.")

    for tool_input in ({"query": "late work"}, {"query": "late work", "course_code": "CS 429"}):
        result, _ = await ask(client, db, worker_ctx, model, "late policy?", tool_input)

        assert result["results"] == []

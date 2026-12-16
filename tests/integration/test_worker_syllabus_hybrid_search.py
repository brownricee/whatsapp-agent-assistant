"""Syllabus Q&A by hybrid search: Voyage embeddings plus full-text, fused by RRF (#55).

The worker seam, as in ``test_worker_syllabus_search``: a Syllabus PDF goes through the real
intake job, and the owner's question through the real ``process_message`` job with the scripted
model calling ``search_syllabus``. Voyage AI is ``FakeVoyage`` (deterministic vectors a test can
make similar); Postgres (pgvector, full-text search) and Redis are real.
"""

import logging
import uuid
from itertools import count
from typing import Any

import pytest
from sqlalchemy import Engine, text

from tests.fakes import FakeVoyage, FakeWhatsAppMedia, ScriptedAnthropic
from tests.integration.test_worker_syllabus_intake import GOT_CS429, NO_DEADLINES, detect, send_pdf
from tests.integration.test_worker_syllabus_search import LATE_POLICY, ask, chunk
from tests.integration.test_worker_whats_due import course
from tests.pdfs import syllabus_bytes
from tests.support import SEND_URL, send_ok, sent_bodies

pytestmark = [pytest.mark.services]


@pytest.fixture(autouse=True)
def send(graph: Any) -> Any:
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


def stored_chunks(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(
            conn.execute(
                text(
                    "SELECT section, content, embedding::text AS embedding, "
                    "vector_dims(embedding) AS dims FROM chunks ORDER BY page_start, id"
                )
            ).all()
        )


def embed_text(code: str, section: str, content: str) -> str:
    """What is embedded for a chunk: its course code and section name, then its text."""
    return f"{code} — {section}: {content}"


@pytest.mark.usefixtures("linked_owner")
async def test_ingesting_a_syllabus_stores_an_embedding_per_chunk(
    client: Any,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    voyage: FakeVoyage,
) -> None:
    model.script([detect(), NO_DEADLINES])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    chunks = stored_chunks(db)
    assert chunks and all(c.dims == 1024 for c in chunks)
    assert sorted(voyage.documents) == sorted(
        embed_text("CS 429", c.section, c.content) for c in chunks
    )
    assert {(r["model"], r["output_dimension"]) for r in voyage.requests} == {
        ("voyage-3.5-lite", 1024)
    }
    # Each chunk has the vector of its own text.
    [late] = [c for c in chunks if c.section == LATE_POLICY]
    stored = [float(v) for v in late.embedding.strip("[]").split(",")]
    expected = voyage.vector(embed_text("CS 429", late.section, late.content))
    assert stored == pytest.approx(expected, abs=1e-6)


@pytest.mark.usefixtures("linked_owner", "calendar")
async def test_a_voyage_failure_still_stores_the_chunks_for_keyword_search_and_is_logged(
    client: Any,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    voyage: FakeVoyage,
    send: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    voyage.fail_with = 503
    model.script([detect(), NO_DEADLINES])

    with caplog.at_level(logging.INFO, logger="app.ingestion.embed"):
        await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [GOT_CS429]
    chunks = stored_chunks(db)
    assert chunks and all(c.embedding is None for c in chunks)
    [failed] = [r for r in caplog.records if r.name == "app.ingestion.embed"]
    assert failed.levelno == logging.ERROR
    assert (failed.__dict__["chunks"], failed.__dict__["error"]) == (len(chunks), "status 503")

    # Voyage is back: the question is embedded, and the chunks with no embedding are found by
    # their words.
    voyage.fail_with = None
    result, _ = await ask(
        client, db, worker_ctx, model, "What's the late policy?", {"query": "late policy"}
    )

    assert result["results"][0]["section"] == LATE_POLICY
    assert voyage.requests[-1]["input_type"] == "query"


# None of these share a word with "can I turn stuff in late?" ('turn', 'stuff', 'late').
MISSED = ("Missed Deadlines", 3, "Work submitted after the due date loses 10% per day.")
OTHERS = [
    ("Grading", 1, "Exams are 60% of the grade and homework is 40%."),
    ("Attendance", 2, "Attendance is taken in every lecture."),
    ("Academic Integrity", 4, "Copying code from another student is cheating."),
]
PARAPHRASE = "can I turn stuff in late?"


def embedded_chunk(
    db: Engine,
    voyage: FakeVoyage,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    code: str,
    section: str,
    page: int,
    content: str,
) -> None:
    """A stored chunk with the embedding ingestion would have given it."""
    vector = voyage.vector(embed_text(code, section, content))
    chunk(db, user_id, course_id, section, page, content, embedding=vector)


@pytest.mark.usefixtures("calendar")
async def test_a_paraphrased_question_finds_the_late_work_section_by_meaning(
    client: Any,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    voyage: FakeVoyage,
    linked_owner: uuid.UUID,
) -> None:
    voyage.relate(PARAPHRASE, "after the due date")  # neighbours by meaning, not by words
    cs429 = course(db, linked_owner, "CS 429")
    for section, page, content in [MISSED, *OTHERS]:
        embedded_chunk(db, voyage, linked_owner, cs429, "CS 429", section, page, content)

    result, _ = await ask(client, db, worker_ctx, model, PARAPHRASE, {"query": PARAPHRASE})

    top = result["results"][0]
    assert top["citation"] == "CS 429 syllabus, Missed Deadlines (p. 3)"
    assert len(result["results"]) == 4  # every chunk is a vector candidate; at most 5 returned
    assert voyage.requests[-1]["input"] == [PARAPHRASE]
    assert voyage.requests[-1]["input_type"] == "query"


@pytest.mark.usefixtures("calendar")
async def test_the_vector_side_keeps_to_the_owner_and_the_course_asked_about(
    client: Any,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    voyage: FakeVoyage,
    linked_owner: uuid.UUID,
) -> None:
    voyage.relate(PARAPHRASE, "after the due date")
    with db.begin() as conn:
        stranger: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES ('15555550199') RETURNING id")
        ).scalar_one()
    theirs = course(db, stranger, "CS 429")
    embedded_chunk(db, voyage, stranger, theirs, "CS 429", *MISSED)
    cs429 = course(db, linked_owner, "CS 429")
    cs439 = course(db, linked_owner, "CS 439")
    embedded_chunk(db, voyage, linked_owner, cs439, "CS 439", *MISSED)
    embedded_chunk(db, voyage, linked_owner, cs429, "CS 429", *OTHERS[0])

    result, _ = await ask(
        client,
        db,
        worker_ctx,
        model,
        PARAPHRASE,
        {"query": PARAPHRASE, "course_code": "CS 429"},
    )

    assert [r["citation"] for r in result["results"]] == ["CS 429 syllabus, Grading (p. 1)"]


@pytest.mark.usefixtures("calendar")
async def test_a_question_voyage_cannot_embed_is_searched_by_keyword(
    client: Any,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    voyage: FakeVoyage,
    linked_owner: uuid.UUID,
) -> None:
    cs429 = course(db, linked_owner, "CS 429")
    for section, page, content in [MISSED, *OTHERS]:
        embedded_chunk(db, voyage, linked_owner, cs429, "CS 429", section, page, content)
    voyage.fail_with = 500

    result, _ = await ask(
        client, db, worker_ctx, model, "is attendance taken?", {"query": "attendance"}
    )

    assert [r["section"] for r in result["results"]] == ["Attendance"]

"""A syllabus PDF from the owner becomes a Course and a Syllabus (#47).

The worker seam: a signed document message goes in, the real ``process_message`` job runs against
real Postgres and Redis, and only outside HTTP is mocked (the Graph send and media routes and the
scripted model). What is checked is what the owner sees (the reply) and what is stored.
"""

import json
import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message
from tests.fakes import (
    FakeWhatsAppMedia,
    ScriptedAnthropic,
    anthropic_error,
    call_tool,
    with_usage,
)
from tests.pdfs import encrypted_pdf, scanned_pdf, syllabus_bytes, text_pdf
from tests.support import (
    SEND_URL,
    load_fixture,
    send_ok,
    sent_bodies,
    sign,
)

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

MEDIA_ID = "900000000000001"  # the media id in fixtures/document_message.json
CS429 = {"code": "CS 429", "name": "Computer Organization", "term": "Fall 2026",
         "instructor": "Ada Lovelace"}  # fmt: skip


def detect(**fields: Any) -> tuple[int, dict[str, Any]]:
    """The model reporting what it found in the PDF (the forced course-detection tool call)."""
    return call_tool("report_course", {**CS429, **fields})


NO_DEADLINES = call_tool("report_syllabus", {"deadlines": []})  # the extraction call after it
GOT_CS429 = "Got the CS 429 (Fall 2026) syllabus. Found no deadlines for CS 429."


async def send_pdf(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    content: bytes,
    wamid: str = "wamid.PDF1",
    media_id: str = MEDIA_ID,
) -> None:
    """The owner sends ``content`` as a document; the job runs."""
    media.serve(media_id, content)
    payload = json.loads(load_fixture("document_message.json"))
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message["id"] = wamid
    message["document"]["id"] = media_id
    body = json.dumps(payload).encode()
    assert (await client.post("/webhook", content=body, headers=sign(body))).status_code == 200
    with db.connect() as conn:
        inbound_id: uuid.UUID = conn.execute(
            text("SELECT id FROM messages WHERE wa_message_id = :w"), {"w": wamid}
        ).scalar_one()
    await process_message(worker_ctx, str(inbound_id))


def count(db: Engine, table: str) -> int:
    with db.connect() as conn:
        return int(conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())  # noqa: S608


@pytest.fixture
def send(graph: Any) -> Any:
    return graph.post(SEND_URL).mock(side_effect=[send_ok(f"wamid.OUT{n}") for n in range(1, 9)])


async def test_a_syllabus_pdf_stores_a_course_and_a_syllabus_and_names_them_in_the_reply(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), NO_DEADLINES])
    pdf = syllabus_bytes("ee306-fall2019.pdf")

    await send_pdf(client, db, worker_ctx, media, pdf)

    assert sent_bodies(send) == [GOT_CS429]
    with db.connect() as conn:
        [course] = conn.execute(
            text("SELECT id, user_id, code, name, term, instructor FROM courses")
        ).all()
        [doc] = conn.execute(
            text(
                "SELECT course_id, user_id, sha256, page_count, raw_text, detected_course "
                "FROM documents"
            )  # fmt: skip
        ).all()
    assert (course.code, course.name, course.term, course.instructor) == (
        "CS 429",
        "Computer Organization",
        "Fall 2026",
        "Ada Lovelace",
    )
    assert doc.course_id == course.id
    assert doc.user_id == course.user_id
    assert len(doc.sha256) == 64
    assert doc.page_count == 8
    assert "LC-3" in doc.raw_text
    assert doc.detected_course["code"] == "CS 429"


async def test_the_course_detection_call_is_an_ingestion_agent_run(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), NO_DEADLINES])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    with db.connect() as conn:
        [run, _extraction] = conn.execute(
            text(
                "SELECT kind, model, input_tokens, output_tokens, error FROM agent_runs "
                "ORDER BY created_at"
            )
        ).all()
    assert (run.kind, run.input_tokens, run.output_tokens, run.error) == ("ingestion", 10, 5, None)
    request = model.requests[0]
    assert request["tool_choice"] == {"type": "auto"}
    assert "LC-3" in json.dumps(request["messages"])  # the model was shown the syllabus text


async def test_an_ingestion_run_records_every_input_token_and_the_cache_share_of_them(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    usage = {"input_tokens": 40, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 3}
    model.script([with_usage(detect(), **usage), NO_DEADLINES])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    with db.connect() as conn:
        run = conn.execute(
            text(
                "SELECT input_tokens, cache_read_tokens, cache_write_tokens FROM agent_runs "
                "ORDER BY created_at LIMIT 1"
            )
        ).one()
    assert tuple(run) == (50, 7, 3)


async def test_sending_the_same_file_again_stores_nothing_new(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(), NO_DEADLINES])
    pdf = syllabus_bytes("ee306-fall2019.pdf")
    await send_pdf(client, db, worker_ctx, media, pdf, wamid="wamid.PDF1")

    await send_pdf(client, db, worker_ctx, media, pdf, wamid="wamid.PDF2")

    assert sent_bodies(send)[1] == "Already have this one."
    assert (count(db, "courses"), count(db, "documents")) == (1, 1)
    assert len(model.requests) == 2  # no model call for a file already known


async def test_another_users_copy_of_the_file_does_not_count_as_already_had(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    pdf = syllabus_bytes("ee306-fall2019.pdf")
    model.script([detect(), NO_DEADLINES, detect(), NO_DEADLINES])
    await send_pdf(client, db, worker_ctx, media, pdf, wamid="wamid.PDF1")
    with db.begin() as conn:  # hand the stored Syllabus to a different user
        other: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES ('15555550999') RETURNING id")
        ).scalar_one()
        conn.execute(text("UPDATE documents SET user_id = :u, course_id = NULL"), {"u": other})
        conn.execute(text("DELETE FROM courses"))

    await send_pdf(client, db, worker_ctx, media, pdf, wamid="wamid.PDF2")

    assert sent_bodies(send)[1] == GOT_CS429
    assert count(db, "documents") == 2


async def test_a_pdf_with_no_course_code_is_not_a_syllabus_and_stores_nothing(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([detect(code=None, name=None, term=None, instructor=None)])

    await send_pdf(client, db, worker_ctx, media, text_pdf([RECEIPT]))

    assert sent_bodies(send) == ["This doesn't look like a syllabus."]
    assert (count(db, "courses"), count(db, "documents")) == (0, 0)


RECEIPT = (
    "Corner Cafe - Receipt 1042\nCoffee, large  $4.50\nBlueberry muffin  $3.25\n"
    "Subtotal  $7.75\nTax  $0.64\nTotal  $8.39\nPaid by card. Thanks for stopping by!"
)


def over_the_page_cap() -> bytes:
    return text_pdf([f"Page {n} of text about the course." for n in range(41)])


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (scanned_pdf(), "no readable text"),
        (encrypted_pdf(), "password"),
        (b"%PDF-1.4\n" + b"0" * (10 * 1024 * 1024 + 1), "too large"),
        (over_the_page_cap(), "too long"),
        (b"just some bytes, not a PDF", "isn't a PDF"),
    ],
    ids=["scanned", "encrypted", "oversized", "over-page-cap", "not-a-pdf"],
)
async def test_an_unreadable_pdf_gets_a_short_reason_and_stores_nothing(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
    content: bytes,
    reason: str,
) -> None:
    await send_pdf(client, db, worker_ctx, media, content)

    [reply] = sent_bodies(send)
    assert reason in reply
    assert len(reply) < 200
    assert (count(db, "courses"), count(db, "documents")) == (0, 0)
    assert model.requests == []  # nothing unreadable reaches the model


async def test_a_failed_course_detection_stores_nothing_and_asks_to_try_again(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script([anthropic_error(500)], then_forever=anthropic_error(500))

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    [reply] = sent_bodies(send)
    assert "try again" in reply
    assert (count(db, "courses"), count(db, "documents")) == (0, 0)
    with db.connect() as conn:
        assert conn.execute(text("SELECT kind, error FROM agent_runs")).one().kind == "ingestion"

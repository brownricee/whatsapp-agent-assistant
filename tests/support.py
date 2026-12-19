import hashlib
import hmac
import json
import os
import uuid
from collections.abc import Callable, Coroutine
from datetime import UTC, date, datetime, time
from itertools import count
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from arq.worker import Worker
from sqlalchemy import Engine, create_engine, func, select, table, text

FIXTURES = Path(__file__).parent / "fixtures"
TEST_APP_SECRET = "test-app-secret"  # matches WHATSAPP_APP_SECRET in tests/conftest.py

# The Graph send endpoint for WHATSAPP_PHONE_NUMBER_ID in tests/conftest.py.
SEND_URL = "https://graph.facebook.com/v21.0/1234567890/messages"
# A real Fernet key (TOKEN_ENCRYPTION_KEY must be one); used only in tests.
TEST_TOKEN_ENCRYPTION_KEY = "Ir4CqGprdHPkb0VX_HEMauTme_3WLmQeHI2Oj0rjo20="
OWNER = "15555550100"  # OWNER_WA_PHONE in tests/conftest.py
FIRST_TEXT = "What is due this week?"  # the body of fixtures/text_message.json
SECOND_TEXT = "And what about next week?"

# Google's token endpoint and a successful answer from it (the OAuth callback's code exchange).
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_ACCESS_TOKEN = "ya29.access-token-from-google"
GOOGLE_REFRESH_TOKEN = "1//refresh-token-from-google"
GOOGLE_SCOPES_GRANTED = (
    "https://www.googleapis.com/auth/calendar.events "
    "https://www.googleapis.com/auth/calendar.readonly"
)

CHICAGO = ZoneInfo("America/Chicago")

Run = Callable[[], Coroutine[Any, Any, Worker]]  # the run_worker fixture in tests/integration


def load_fixture(name: str) -> bytes:
    """Raw bytes of a webhook payload fixture. Never re-serialize: the signature covers bytes."""
    return (FIXTURES / name).read_bytes()


def sign(body: bytes, secret: str = TEST_APP_SECRET) -> dict[str, str]:
    """Headers Meta would send for ``body``."""
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return {"X-Hub-Signature-256": f"sha256={digest}", "Content-Type": "application/json"}


def is_ci() -> bool:
    return os.environ.get("CI", "").lower() == "true"


def require_or_skip(reason: str) -> None:
    """A real service is unreachable: fail in CI, skip on a developer machine."""
    if is_ci():
        pytest.fail(reason)
    pytest.skip(reason)


def send_ok(wamid: str) -> httpx.Response:
    """Graph's answer to a successful send of a message that got ``wamid``."""
    return httpx.Response(
        200,
        json={
            "messaging_product": "whatsapp",
            "contacts": [{"input": OWNER, "wa_id": OWNER}],
            "messages": [{"id": wamid}],
        },
    )


async def receive_text(
    client: httpx.AsyncClient, db: Engine, wamid: str, body_text: str
) -> uuid.UUID:
    """POST a signed text from the owner (the API enqueues its job); the inbound message id."""
    payload = json.loads(load_fixture("text_message.json"))
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message["id"] = wamid
    message["text"]["body"] = body_text
    body = json.dumps(payload).encode()
    response = await client.post("/webhook", content=body, headers=sign(body))
    assert response.status_code == 200
    with db.connect() as conn:
        inbound_id: uuid.UUID = conn.execute(
            text("SELECT id FROM messages WHERE wa_message_id = :w"), {"w": wamid}
        ).scalar_one()
    return inbound_id


def sent_bodies(send: Any) -> list[str]:
    """The text bodies a respx route was called with, in order."""
    return [json.loads(c.request.content)["text"]["body"] for c in send.calls]


def google_granted(**overrides: Any) -> httpx.Response:
    """Google's answer to a successful code exchange; an override of None drops that field."""
    body = {
        "access_token": GOOGLE_ACCESS_TOKEN,
        "refresh_token": GOOGLE_REFRESH_TOKEN,
        "expires_in": 3599,
        "scope": GOOGLE_SCOPES_GRANTED,
        "token_type": "Bearer",
        **overrides,
    }
    return httpx.Response(200, json={k: v for k, v in body.items() if v is not None})


_wamids = count(1)


def next_wamid(prefix: str = "wamid.in") -> str:
    """A WhatsApp message id no other test message in the run has used."""
    return f"{prefix}{next(_wamids)}"


def chicago_clock(day: date, hour: int = 10) -> Callable[[], datetime]:
    """A worker clock (``ctx["clock"]``) fixed at ``hour``:00 on ``day`` in Chicago, as UTC."""
    at = datetime.combine(day, time(hour), CHICAGO).astimezone(UTC)
    return lambda: at


# Every table a Purge must empty for the Course, by the column that names it.
CASCADE = (
    "documents",
    "chunks",
    "deadlines",
    "grading_components",
    "grading_rules",
    "grading_scale",
    "grades",
)


def db_scalar(db: Engine, sql: str, **params: Any) -> Any:
    """The one value ``sql`` returns, in its own committed transaction."""
    with db.begin() as conn:
        return conn.execute(text(sql), params).scalar_one()


def row_count(database_url: str, table_name: str) -> int:
    """How many rows ``table_name`` holds in the database at ``database_url`` (an eval database,
    which the test's own engine does not reach)."""
    engine = create_engine(database_url)
    try:
        with engine.connect() as conn:
            count: int = conn.execute(
                select(func.count()).select_from(table(table_name))
            ).scalar_one()
            return count
    finally:
        engine.dispose()


def add_course(
    db: Engine,
    user_id: uuid.UUID,
    code: str = "CS 429",
    term: str | None = "Fall 2026",
    term_end: date | None = None,
    purge_after: date | None = None,
) -> uuid.UUID:
    """A Course with one of everything stored for it: a Syllabus, a chunk, a Deadline, a Grading
    Component with a Grade, a Grading Rule and a Grading Scale letter."""
    course_id: uuid.UUID = db_scalar(
        db,
        "INSERT INTO courses (user_id, code, term, term_end_date, purge_after) "
        "VALUES (:u, :c, :t, :e, :p) RETURNING id",
        u=user_id,
        c=code,
        t=term,
        e=term_end,
        p=purge_after,
    )
    document_id = db_scalar(
        db,
        "INSERT INTO documents (user_id, course_id, sha256, page_count, raw_text, detected_course)"
        " VALUES (:u, :c, :s, 1, 'syllabus text', '{}') RETURNING id",
        u=user_id,
        c=course_id,
        s=uuid.uuid4().hex,
    )
    db_scalar(
        db,
        "INSERT INTO chunks (user_id, document_id, course_id, page_start, content) "
        "VALUES (:u, :d, :c, 1, 'Office hours') RETURNING id",
        u=user_id,
        d=document_id,
        c=course_id,
    )
    db_scalar(
        db,
        "INSERT INTO deadlines (user_id, course_id, document_id, title, type, due_at, date_text, "
        "source_text, confidence) VALUES (:u, :c, :d, 'Homework 1', 'assignment', "
        "'2026-09-11T23:00:00-05:00', 'Sep 11', 'HW1 due Sep 11', 0.9) RETURNING id",
        u=user_id,
        c=course_id,
        d=document_id,
    )
    component_id = db_scalar(
        db,
        "INSERT INTO grading_components (user_id, course_id, position, name, weight) "
        "VALUES (:u, :c, 0, 'Homework', 100) RETURNING id",
        u=user_id,
        c=course_id,
    )
    db_scalar(
        db,
        "INSERT INTO grades (user_id, course_id, component_id, label, score, max_score) "
        "VALUES (:u, :c, :g, 'HW1', 9, 10) RETURNING id",
        u=user_id,
        c=course_id,
        g=component_id,
    )
    db_scalar(
        db,
        "INSERT INTO grading_rules (user_id, course_id, position, kind) "
        "VALUES (:u, :c, 0, 'uncomputed') RETURNING id",
        u=user_id,
        c=course_id,
    )
    db_scalar(
        db,
        "INSERT INTO grading_scale (user_id, course_id, letter, min_percent) "
        "VALUES (:u, :c, 'A', 93) RETURNING id",
        u=user_id,
        c=course_id,
    )
    return course_id


def rows_left(db: Engine, course_id: uuid.UUID) -> dict[str, int]:
    """How many rows the Course still has: its own and each cascaded table's."""
    with db.connect() as conn:
        counts: dict[str, int] = {
            table: conn.execute(
                text(f"SELECT count(*) FROM {table} WHERE course_id = :c"),  # noqa: S608
                {"c": course_id},
            ).scalar_one()
            for table in CASCADE
        }
        counts["courses"] = conn.execute(
            text("SELECT count(*) FROM courses WHERE id = :c"), {"c": course_id}
        ).scalar_one()
    return counts


def course_kept(db: Engine, course_id: uuid.UUID) -> bool:
    return rows_left(db, course_id) == {"courses": 1, **dict.fromkeys(CASCADE, 1)}


def course_purged(db: Engine, course_id: uuid.UUID) -> bool:
    return rows_left(db, course_id) == {"courses": 0, **dict.fromkeys(CASCADE, 0)}

import hashlib
import hmac
import json
import os
import uuid
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import httpx
import pytest
from arq.worker import Worker
from sqlalchemy import Engine, text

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

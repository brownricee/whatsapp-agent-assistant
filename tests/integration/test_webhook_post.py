import logging

import httpx
import pytest
import respx

from app.api.webhook import SIGNATURE_HEADER
from tests.support import load_fixture, sign

FIXTURE_NAMES = [
    "text_message.json",
    "document_message.json",
    "status_update.json",
    "unsupported_message.json",
    "duplicate_delivery.json",
]


@pytest.mark.parametrize("fixture", FIXTURE_NAMES)
async def test_validly_signed_post_returns_200(client: httpx.AsyncClient, fixture: str) -> None:
    body = load_fixture(fixture)

    response = await client.post("/webhook", content=body, headers=sign(body))

    assert response.status_code == 200


def _bad_headers(body: bytes) -> dict[str, dict[str, str]]:
    good = sign(body)[SIGNATURE_HEADER]
    return {
        "missing": {},
        "empty": {SIGNATURE_HEADER: ""},
        "wrong-prefix": {SIGNATURE_HEADER: good.replace("sha256=", "sha1=")},
        "no-prefix": {SIGNATURE_HEADER: good.removeprefix("sha256=")},
        "wrong-digest": {SIGNATURE_HEADER: "sha256=" + "0" * 64},
        "wrong-secret": sign(body, secret="not-the-app-secret"),
        "signature-for-other-body": sign(b'{"object":"other"}'),
    }


@pytest.mark.parametrize("case", list(_bad_headers(b"").keys()))
async def test_bad_signature_returns_401_and_nothing_else_happens(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    body = load_fixture("text_message.json")
    headers = {"Content-Type": "application/json", **_bad_headers(body)[case]}

    with respx.mock(assert_all_called=False) as outbound, caplog.at_level(logging.WARNING):
        response = await client.post("/webhook", content=body, headers=headers)

    assert response.status_code == 401
    assert len(outbound.calls) == 0
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


async def test_tampered_body_with_original_signature_returns_401(
    client: httpx.AsyncClient,
) -> None:
    original = load_fixture("text_message.json")
    headers = sign(original)
    tampered = original.replace(b"due this week", b"due next week")
    assert tampered != original

    response = await client.post("/webhook", content=tampered, headers=headers)

    assert response.status_code == 401

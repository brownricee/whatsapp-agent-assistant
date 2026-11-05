import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.core.link_token import InvalidLinkToken, sign_token, verify_token

SECRET = "unit-secret"
USER = uuid.UUID("11111111-2222-3333-4444-555555555555")
NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def test_valid_token_returns_its_user() -> None:
    token = sign_token(USER, "link", SECRET, now=NOW)

    assert verify_token(token, "link", SECRET, now=NOW + timedelta(minutes=14)) == USER


def test_token_expires_after_fifteen_minutes() -> None:
    token = sign_token(USER, "link", SECRET, now=NOW)

    with pytest.raises(InvalidLinkToken):
        verify_token(token, "link", SECRET, now=NOW + timedelta(minutes=15, seconds=1))


def test_token_signed_with_another_secret_is_rejected() -> None:
    token = sign_token(USER, "link", "other-secret", now=NOW)

    with pytest.raises(InvalidLinkToken):
        verify_token(token, "link", SECRET, now=NOW)


def test_tampered_payload_is_rejected() -> None:
    token = sign_token(USER, "link", SECRET, now=NOW)
    other = sign_token(uuid.uuid4(), "link", SECRET, now=NOW)
    forged = other.split(".")[0] + "." + token.split(".")[1]

    with pytest.raises(InvalidLinkToken):
        verify_token(forged, "link", SECRET, now=NOW)


def test_tampered_signature_is_rejected() -> None:
    payload, signature = sign_token(USER, "link", SECRET, now=NOW).split(".")
    flipped = ("A" if signature[0] != "A" else "B") + signature[1:]

    with pytest.raises(InvalidLinkToken):
        verify_token(f"{payload}.{flipped}", "link", SECRET, now=NOW)


@pytest.mark.parametrize("token", ["", "garbage", "a.b.c", "abc.", ".abc", "!!!.???", "a.é"])
def test_unsigned_or_malformed_tokens_are_rejected(token: str) -> None:
    with pytest.raises(InvalidLinkToken):
        verify_token(token, "link", SECRET, now=NOW)


def test_token_for_one_purpose_is_rejected_for_another() -> None:
    token = sign_token(USER, "link", SECRET, now=NOW)

    with pytest.raises(InvalidLinkToken):
        verify_token(token, "oauth-state", SECRET, now=NOW)

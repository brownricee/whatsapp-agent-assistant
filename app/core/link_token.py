"""Signed, expiring tokens for the Google link flow (stdlib HMAC, no extra dependency).

A token is ``<payload>.<signature>``, both base64url: the payload is JSON carrying the user ID,
a ``purpose`` and an expiry; the signature is HMAC-SHA256 over the payload with
``LINK_SIGNING_SECRET``. The purpose keeps a link token from being replayed as an OAuth ``state``.
"""

import base64
import binascii
import hashlib
import hmac
import json
import uuid
from datetime import UTC, datetime, timedelta

TOKEN_TTL = timedelta(minutes=15)


class InvalidLinkToken(Exception):  # noqa: N818 - reads better than "...Error" at call sites
    """The token is malformed, unsigned, tampered with, for another purpose, or expired."""


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: str, secret: str) -> str:
    return _b64(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())


def sign_token(
    user_id: uuid.UUID, purpose: str, secret: str, *, now: datetime | None = None
) -> str:
    issued = now or datetime.now(UTC)
    claims = {"uid": str(user_id), "purpose": purpose, "exp": int((issued + TOKEN_TTL).timestamp())}
    payload = _b64(json.dumps(claims, separators=(",", ":")).encode())
    return f"{payload}.{_sign(payload, secret)}"


def verify_token(
    token: str, purpose: str, secret: str, *, now: datetime | None = None
) -> uuid.UUID:
    """The user ID in a valid token; raises ``InvalidLinkToken`` otherwise."""
    parts = token.split(".")
    if len(parts) != 2:
        raise InvalidLinkToken("malformed")
    payload, signature = parts
    # Bytes, not str: compare_digest raises TypeError on a non-ASCII str.
    if not hmac.compare_digest(signature.encode(), _sign(payload, secret).encode()):
        raise InvalidLinkToken("bad signature")
    try:
        claims = json.loads(_unb64(payload))
        user_id = uuid.UUID(claims["uid"])
        token_purpose, expires = claims["purpose"], int(claims["exp"])
    except (ValueError, KeyError, TypeError, binascii.Error) as exc:
        raise InvalidLinkToken("malformed") from exc
    if token_purpose != purpose:
        raise InvalidLinkToken("wrong purpose")
    if (now or datetime.now(UTC)).timestamp() > expires:
        raise InvalidLinkToken("expired")
    return user_id

"""Verification of Meta's ``X-Hub-Signature-256`` webhook header."""

import hashlib
import hmac


def verify_signature(raw_body: bytes, header: str, app_secret: str) -> bool:
    """True when ``header`` is ``sha256=<hex HMAC-SHA256 of raw_body keyed by app_secret>``."""
    expected = "sha256=" + hmac.new(app_secret.encode(), raw_body, hashlib.sha256).hexdigest()
    # Bytes, because compare_digest raises TypeError on non-ASCII str and the header is untrusted.
    return hmac.compare_digest(header.encode(), expected.encode())

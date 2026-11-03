import hashlib
import hmac
import os
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
TEST_APP_SECRET = "test-app-secret"  # matches WHATSAPP_APP_SECRET in tests/conftest.py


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

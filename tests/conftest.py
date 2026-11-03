"""Shared test setup.

Conventions for this repo (set by the scaffold ticket):
- Tests go through the HTTP boundary (ASGI client) with real Postgres and Redis.
- Only external HTTP (WhatsApp, Google) is mocked, with respx.
- Tests that need real services carry the ``services`` marker. They skip when the
  services are unreachable, unless ``CI=true``, where unreachable services are a failure.
"""

import os
from collections.abc import AsyncIterator, Iterator

import httpx
import pytest

from app.core.config import get_settings
from app.main import create_app

TEST_ENV: dict[str, str] = {
    "DATABASE_URL": "postgresql+psycopg://course:course@localhost:5432/course_test",
    "REDIS_URL": "redis://localhost:6379/15",
    "WHATSAPP_ACCESS_TOKEN": "test-access-token",
    "WHATSAPP_PHONE_NUMBER_ID": "1234567890",
    "WHATSAPP_APP_SECRET": "test-app-secret",
    "WHATSAPP_VERIFY_TOKEN": "test-verify-token",
    "OWNER_WA_PHONE": "15555550100",
    "GOOGLE_CLIENT_ID": "test-client-id",
    "GOOGLE_CLIENT_SECRET": "test-client-secret",
    "GOOGLE_REDIRECT_URI": "https://example.test/auth/google/callback",
    "TOKEN_ENCRYPTION_KEY": "test-encryption-key",
    "LINK_SIGNING_SECRET": "test-link-signing-secret",
    "PUBLIC_BASE_URL": "https://example.test",
}


@pytest.fixture(autouse=True)
def app_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give every test a complete, fake environment. Real values never reach tests."""
    for key, value in TEST_ENV.items():
        # CI supplies real service URLs for these two; keep them when present.
        if key in {"DATABASE_URL", "REDIS_URL"} and key in os.environ:
            continue
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c

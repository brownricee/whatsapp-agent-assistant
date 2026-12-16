from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_settings_load_typed_values_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", "987654")
    monkeypatch.setenv("OWNER_WA_PHONE", "15555550199")

    settings = get_settings()

    assert settings.whatsapp_phone_number_id == "987654"
    assert settings.owner_wa_phone == "15555550199"
    assert settings.public_base_url == "https://example.test"


def test_default_timezone_is_america_chicago() -> None:
    assert get_settings().default_timezone == "America/Chicago"


@pytest.mark.parametrize("missing", ["WHATSAPP_APP_SECRET", "DATABASE_URL", "OWNER_WA_PHONE"])
def test_missing_required_variable_fails_naming_it(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.delenv(missing)

    with pytest.raises(ValidationError) as excinfo:
        Settings()

    assert missing.lower() in str(excinfo.value).lower()


def test_secrets_do_not_appear_in_repr() -> None:
    rendered = repr(get_settings())

    for secret in (
        "test-access-token",
        "test-app-secret",
        "test-client-secret",
        "Ir4CqGprdHPkb0VX_HEMauTme_3WLmQeHI2Oj0rjo20=",
        "test-link-signing-secret",
    ):
        assert secret not in rendered


def test_env_example_lists_every_setting() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    listed = {
        line.split("=", 1)[0].strip()
        for line in example.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    expected = {name.upper() for name in Settings.model_fields}

    assert listed == expected


REQUIRED_VARIABLES = [
    "DATABASE_URL",
    "REDIS_URL",
    "PUBLIC_BASE_URL",
    "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_PHONE_NUMBER_ID",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_VERIFY_TOKEN",
    "OWNER_WA_PHONE",
    "GOOGLE_CLIENT_ID",
    "GOOGLE_CLIENT_SECRET",
    "GOOGLE_REDIRECT_URI",
    "TOKEN_ENCRYPTION_KEY",
    "LINK_SIGNING_SECRET",
]


@pytest.mark.parametrize("blank", ["", "   "])
@pytest.mark.parametrize("name", REQUIRED_VARIABLES)
def test_blank_required_variable_fails_naming_it(
    monkeypatch: pytest.MonkeyPatch, name: str, blank: str
) -> None:
    # An unfilled `.env.example` line (`NAME=`) must not boot the app with an empty secret.
    monkeypatch.setenv(name, blank)

    with pytest.raises(ValidationError) as excinfo:
        Settings()

    assert name.lower() in str(excinfo.value).lower()


def test_encryption_key_that_is_not_a_fernet_key_fails_naming_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOKEN_ENCRYPTION_KEY", "not-a-fernet-key")

    with pytest.raises(ValidationError) as excinfo:
        Settings()

    assert "token_encryption_key" in str(excinfo.value).lower()
    assert "not-a-fernet-key" not in str(excinfo.value)


def test_the_voyage_embedding_settings_default_to_voyage_3_5_lite_at_1024(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOYAGE_API_KEY", "test-voyage-key")

    settings = get_settings()

    assert settings.voyage_api_key.get_secret_value() == "test-voyage-key"
    assert "test-voyage-key" not in repr(settings)
    assert (settings.embedding_model, settings.embedding_dim) == ("voyage-3.5-lite", 1024)


def test_the_voyage_key_is_optional() -> None:
    # Without it Syllabi are still stored and searched by keyword (see app.ingestion.embed).
    assert get_settings().voyage_api_key.get_secret_value() == ""


def test_an_embedding_dim_other_than_the_vector_column_fails_naming_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_DIM", "512")

    with pytest.raises(ValidationError) as excinfo:
        Settings()

    assert "embedding_dim" in str(excinfo.value)

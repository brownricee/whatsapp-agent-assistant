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
        "test-encryption-key",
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

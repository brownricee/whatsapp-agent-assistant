from functools import lru_cache

from pydantic import SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.token_cipher import TokenCipher
from app.db.models import EMBEDDING_COLUMN_DIM


class Settings(BaseSettings):
    """All configuration, read from environment variables.

    Required variables have no default so a misconfigured deploy fails at startup
    naming the missing variable. Secrets are ``SecretStr`` so they never leak via repr.
    """

    # The process reads the real environment only. docker-compose injects ``.env`` itself.
    # Validation errors name the variable but never echo its value: most of them are secrets.
    model_config = SettingsConfigDict(extra="ignore", hide_input_in_errors=True)

    # Infrastructure
    database_url: str
    redis_url: str
    public_base_url: str
    log_level: str = "INFO"
    default_timezone: str = "America/Chicago"
    # The agent runs for at most this many messages per user in a rolling window (Test Mode keeps
    # LLM spend bounded; over the limit the user gets a fixed reply and no LLM call is made).
    rate_limit_messages: int = 20
    rate_limit_window_seconds: int = 600

    # WhatsApp Cloud API
    whatsapp_access_token: SecretStr
    whatsapp_phone_number_id: str
    whatsapp_app_secret: SecretStr
    whatsapp_verify_token: SecretStr
    owner_wa_phone: str  # Test Mode: the only number the bot serves

    # Google OAuth
    google_client_id: str
    google_client_secret: SecretStr
    google_redirect_uri: str

    # Secrets owned by this app
    token_encryption_key: SecretStr
    link_signing_secret: SecretStr

    # LLM (the worker, Milestone 2) and Syllabus chunk embeddings (Voyage AI). Without a Voyage
    # key, chunks are stored with no embedding and search_syllabus searches by keyword only.
    anthropic_api_key: SecretStr = SecretStr("")
    llm_model: str = "claude-sonnet-5-5"
    eval_judge_model: str = ""
    voyage_api_key: SecretStr = SecretStr("")
    embedding_model: str = "voyage-3.5-lite"
    embedding_dim: int = EMBEDDING_COLUMN_DIM

    @field_validator("eval_judge_model")
    @classmethod
    def default_judge(cls, value: str, info: ValidationInfo) -> str:
        if value.strip():
            return value.strip()
        return (
            "claude-sonnet-5-5"
            if info.data["llm_model"] == "claude-opus-5-5"
            else "claude-opus-5-5"
        )

    @field_validator(
        "database_url",
        "redis_url",
        "public_base_url",
        "whatsapp_access_token",
        "whatsapp_phone_number_id",
        "whatsapp_app_secret",
        "whatsapp_verify_token",
        "owner_wa_phone",
        "google_client_id",
        "google_client_secret",
        "google_redirect_uri",
        "token_encryption_key",
        "link_signing_secret",
    )
    @classmethod
    def _must_not_be_blank(cls, value: str | SecretStr) -> str | SecretStr:
        """Required means filled in: an unedited `NAME=` line in `.env` must fail startup."""
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        if not raw.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("embedding_dim")
    @classmethod
    def _must_fit_the_vector_column(cls, value: int) -> int:
        """Fail at startup, not at the first Syllabus, when vectors would not fit
        ``chunks.embedding`` (a new size needs a migration)."""
        if value != EMBEDDING_COLUMN_DIM:
            raise ValueError(f"must be {EMBEDDING_COLUMN_DIM}, the size of chunks.embedding")
        return value

    @field_validator("token_encryption_key")
    @classmethod
    def _must_be_a_fernet_key(cls, value: SecretStr) -> SecretStr:
        """Fail at startup, not at the first OAuth callback, when the key is unusable."""
        TokenCipher(value)  # raises ValueError, which never carries the key
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()

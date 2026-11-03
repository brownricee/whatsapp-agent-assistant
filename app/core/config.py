from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration, read from environment variables.

    Required variables have no default so a misconfigured deploy fails at startup
    naming the missing variable. Secrets are ``SecretStr`` so they never leak via repr.
    """

    # The process reads the real environment only. docker-compose injects ``.env`` itself.
    model_config = SettingsConfigDict(extra="ignore")

    # Infrastructure
    database_url: str
    redis_url: str
    public_base_url: str
    log_level: str = "INFO"
    default_timezone: str = "America/Chicago"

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

    # LLM and embeddings (unused until Milestone 2 and 3)
    anthropic_api_key: SecretStr = SecretStr("")
    llm_model: str = "claude-sonnet-5-5"
    embedding_model: str = ""
    embedding_dim: int = 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()

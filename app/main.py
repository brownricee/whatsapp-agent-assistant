from fastapi import FastAPI

from app.api import health, webhook
from app.core.config import get_settings
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    """App factory. Run with ``uvicorn app.main:create_app --factory``.

    No module-level ``app``: importing this module must not require configuration.
    """
    configure_logging(get_settings().log_level)
    app = FastAPI(title="Course Assistant")
    app.include_router(health.router)
    app.include_router(webhook.router)
    return app

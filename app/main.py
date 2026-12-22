from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api import auth, health, webhook
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.queue import create_queue


def create_app() -> FastAPI:
    """App factory. Run with ``uvicorn app.main:create_app --factory``.

    No module-level ``app``: importing this module must not require configuration.
    Database and Redis clients are created here but connect lazily, so building the app (and
    serving ``/healthz``) never needs the services to be up.
    """
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
        hide_parameters=True,  # keep message text and phones out of SQL errors
    )
    queue = create_queue(settings.redis_url)
    http = httpx.AsyncClient(timeout=10.0)  # outbound calls, e.g. Google's token endpoint

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await http.aclose()
        await queue.aclose()
        await engine.dispose()

    app = FastAPI(title="Course Assistant", lifespan=lifespan)
    app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
    app.state.queue = queue
    app.state.http = http
    app.include_router(auth.router)
    app.include_router(health.router)
    app.include_router(webhook.router)
    return app

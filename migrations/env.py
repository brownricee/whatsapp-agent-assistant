"""Alembic environment. Run with ``alembic upgrade head`` (also on every release)."""

from alembic import context
from sqlalchemy import create_engine

from app.core.config import get_settings

config = context.config


def _database_url() -> str:
    # tests/conftest.py injects the URL through the config; otherwise use the app's settings.
    return config.get_main_option("sqlalchemy.url") or get_settings().database_url


def run_migrations_online() -> None:
    engine = create_engine(_database_url())
    with engine.connect() as connection:
        context.configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run_migrations_online()

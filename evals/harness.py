"""What every eval run shares: its own database, rebuilt each run, and the seed fixture.

Evals run on a separate database (``course_assistant_eval`` on the compose Postgres). Each run
drops it, recreates it, runs ``alembic upgrade head`` and seeds it, so runs are repeatable and the
dev database is never touched: a database whose name does not contain ``eval`` is refused.

The seed fixture (``evals/seed.json``, committed) holds invented Courses with their Deadlines,
grading scheme and Grades, and the fake calendar's fixed events. ``seed_owner`` writes one owner
holding all of it; the tool-call runner seeds a fresh owner per item, so no item sees another's
messages, Pending Actions or writes.
"""

import json
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.token_cipher import TokenCipher
from app.db.models import (
    Course,
    Deadline,
    GoogleCredential,
    GradeRow,
    GradingComponent,
    GradingScaleLetter,
    User,
)

ROOT = Path(__file__).parent.parent
EVALS = Path(__file__).parent
SEED = EVALS / "seed.json"
RESULTS = EVALS / "results"  # committed: dated summaries and aggregate JSON
PRIVATE_RESULTS = ROOT / "private" / "results"  # gitignored: per-item detail

# The seeded owner's Google tokens: never sent anywhere but the fake calendar.
EVAL_ACCESS_TOKEN = "eval-access-token"  # noqa: S105
EVAL_REFRESH_TOKEN = "eval-refresh-token"  # noqa: S105
TOKENS_EXPIRE = datetime.fromisoformat("2100-01-01T00:00:00+00:00")  # never refreshed


def check_eval_database(database_url: str) -> str:
    """The database's name; ``ValueError`` unless it is an eval database."""
    name = make_url(database_url).database or ""
    if "eval" not in name:
        raise ValueError(f"refusing to rebuild {name!r}: not an eval database")
    return name


def rebuild_database(database_url: str) -> None:
    """Drop the eval database, create it again and migrate it to head."""
    name = check_eval_database(database_url)
    server = create_engine(
        make_url(database_url).set(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    try:
        with server.connect() as conn:
            quoted = conn.dialect.identifier_preparer.quote(name)
            conn.execute(text(f"DROP DATABASE IF EXISTS {quoted} WITH (FORCE)"))
            conn.execute(text(f"CREATE DATABASE {quoted}"))
    finally:
        server.dispose()
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    command.upgrade(config, "head")


def load_seed(path: Path) -> dict[str, Any]:
    seed: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return seed


async def seed_owner(
    session: AsyncSession, seed: dict[str, Any], *, wa_phone: str, cipher: TokenCipher
) -> uuid.UUID:
    """One owner, linked to Google, holding every Course in ``seed``; the user id. Commits."""
    user = User(wa_phone=wa_phone, timezone=seed.get("timezone", "America/Chicago"))
    session.add(user)
    await session.flush()
    session.add(
        GoogleCredential(
            user_id=user.id,
            refresh_token_enc=cipher.encrypt(EVAL_REFRESH_TOKEN),
            access_token_enc=cipher.encrypt(EVAL_ACCESS_TOKEN),
            expires_at=TOKENS_EXPIRE,
            scopes="calendar",
        )
    )
    for spec in seed.get("courses", []):
        await _seed_course(session, user.id, spec)
    await session.commit()
    return user.id


def _day(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


async def _seed_course(session: AsyncSession, user_id: uuid.UUID, spec: dict[str, Any]) -> None:
    course = Course(
        user_id=user_id,
        code=spec["code"],
        name=spec.get("name"),
        term=spec.get("term"),
        instructor=spec.get("instructor"),
        term_start_date=_day(spec.get("term_start_date")),
        term_end_date=_day(spec.get("term_end_date")),
        term_source="syllabus" if spec.get("term_start_date") else None,
    )
    session.add(course)
    await session.flush()
    for d in spec.get("deadlines", []):
        session.add(
            Deadline(
                user_id=user_id,
                course_id=course.id,
                title=d["title"],
                type=d["type"],
                due_at=datetime.fromisoformat(d["due_at"]),
                time_assumed=d.get("time_assumed", False),
                date_text=d.get("date_text", d["due_at"]),
                source_text=d.get("source_text", d["title"]),
                confidence=1.0,
            )
        )
    grading = spec.get("grading", {})
    components: dict[str, uuid.UUID] = {}
    for position, c in enumerate(grading.get("components", [])):
        component = GradingComponent(
            user_id=user_id,
            course_id=course.id,
            position=position,
            name=c["name"],
            weight=c["weight"],
        )
        session.add(component)
        await session.flush()
        components[c["name"]] = component.id
    for s in grading.get("scale", []):
        session.add(
            GradingScaleLetter(
                user_id=user_id,
                course_id=course.id,
                letter=s["letter"],
                min_percent=s["min_percent"],
            )
        )
    for g in spec.get("grades", []):
        session.add(
            GradeRow(
                user_id=user_id,
                course_id=course.id,
                component_id=components[g["component"]],
                label=g["label"],
                score=g["score"],
                max_score=g["max_score"],
            )
        )
    await session.flush()

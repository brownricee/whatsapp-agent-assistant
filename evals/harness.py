"""What every eval run shares: its own database, rebuilt each run, and the seed fixture.

Evals run on a separate database (``course_assistant_eval`` on the compose Postgres). Each run
drops it, recreates it, runs ``alembic upgrade head`` and seeds it, so runs are repeatable and the
dev database is never touched: a database whose name does not contain ``eval`` is refused.

The seed fixture (``evals/seed.json``, committed) holds invented Courses with their Deadlines,
grading scheme and Grades, and the fake calendar's fixed events. ``seed_owner`` writes one owner
holding all of it; the tool-call runner seeds a fresh owner per item, so no item sees another's
messages, Pending Actions or writes. An item can add to the seed (``merge_seed``) state only it
should see: a Syllabus waiting for the Course question (``syllabi``), or a Course whose Deadlines
are given by week and wait for its term start. ``seeded_refs`` names the seeded rows, whose ids
only exist once written, so a dataset can refer to them.

A Course takes ``code`` and optionally ``name``, ``term``, ``instructor``, ``term_start_date``,
``term_end_date``, ``purge_after``, ``deadlines``, ``grading`` and ``grades``. A Deadline has a
``due_at``, or a ``week_number`` and ``weekday`` (0 is Monday) while it waits for the term start.
A Syllabus has a ``filename``, the ``detected_course`` (``code``, ``term``) it was read as and
optionally its ``raw_text`` (else a short invented one: answering the Course question ingests it,
and the model refuses empty text).
"""

import hashlib
import json
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.token_cipher import TokenCipher
from app.db.models import (
    Course,
    Deadline,
    Document,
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
PRIVATE_DATASETS = ROOT / "private" / "datasets"  # gitignored: syllabus-derived labels
PRIVATE_SYLLABI = ROOT / "private" / "fixtures" / "syllabi"  # gitignored: the syllabus PDFs

# The seeded owner's Google tokens: never sent anywhere but the fake calendar.
EVAL_ACCESS_TOKEN = "eval-access-token"  # noqa: S105
EVAL_REFRESH_TOKEN = "eval-refresh-token"  # noqa: S105
TOKENS_EXPIRE = datetime.fromisoformat("2100-01-01T00:00:00+00:00")  # never refreshed

# How every extraction-eval owner's phone number starts: the latency and cost eval counts their
# ingestion runs, and not the tool-call eval's (an item answering the Course question ingests
# an invented Syllabus).
EXTRACTION_OWNER = "eval-extraction-"
# How every Q&A-eval owner's phone number starts: the latency and cost eval leaves out their
# agent and ingestion runs (it measures the tool-call items and the extraction syllabi).
QA_OWNER = "eval-qa-"


def owner_phone(prefix: str) -> str:
    """A fresh eval owner's phone number: ``prefix`` and a random part, so a run never collides
    with an earlier one left in the database."""
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def check_eval_database(database_url: str) -> str:
    """The database's name; ``ValueError`` unless it is an eval database."""
    name = make_url(database_url).database or ""
    if "eval" not in name:
        raise ValueError(f"refusing to rebuild {name!r}: not an eval database")
    return name


def rebuild_database(database_url: str) -> None:
    """Drop the eval database, create it again and migrate it to head."""
    _create_database(database_url, drop=True)
    _migrate(database_url)


def prepare_database(database_url: str) -> None:
    """Create the eval database if it is missing and migrate it to head, keeping its rows: the
    tool-call eval's agent runs stay there for the latency and cost table."""
    _create_database(database_url, drop=False)
    _migrate(database_url)


def _create_database(database_url: str, *, drop: bool) -> None:
    name = check_eval_database(database_url)
    server = create_engine(
        make_url(database_url).set(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    try:
        with server.connect() as conn:
            quoted = conn.dialect.identifier_preparer.quote(name)
            if drop:
                conn.execute(text(f"DROP DATABASE IF EXISTS {quoted} WITH (FORCE)"))
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
            ).first()
            if exists is None:
                conn.execute(text(f"CREATE DATABASE {quoted}"))
    finally:
        server.dispose()


def _migrate(database_url: str) -> None:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    command.upgrade(config, "head")


def share(n: int, of: int) -> str:
    """``n`` of ``of`` as a summary cell: "50.0% (1/2)"."""
    percent = 100 * n / of if of else 0.0
    return f"{percent:.1f}% ({n}/{of})"


def bracket(low: float, high: float) -> str:
    """An interval of shares as a summary cell: "[9.5, 90.5]"."""
    return f"[{100 * low:.1f}, {100 * high:.1f}]"


def runs(k: int) -> str:
    """ "1 run", "5 runs"."""
    return f"{k} run{'s' if k != 1 else ''}"


def runs_per_item(requested: int | None, *, test_set: bool, report_k: int) -> int:
    """How many times each item runs: ``requested``, else ``report_k`` on the Test Set (a report
    run) and 1 on the Dev Set. ``ValueError`` below 1."""
    k = requested if requested is not None else (report_k if test_set else 1)
    if k < 1:
        raise ValueError(f"k must be at least 1, not {k}")
    return k


class CostCapExceeded(ValueError):
    """A run's estimated cost is over the cap: it refused to start."""


def check_cost_cap(
    *, items: int, k: int, call_estimate: float, cap: float, variants: int = 1
) -> float:
    """A run's estimated dollars: ``items`` x ``k`` x ``variants`` x ``call_estimate`` (dollars per
    item run). ``CostCapExceeded`` above ``cap``: check before touching the database or the API."""
    estimate = items * k * variants * call_estimate
    if estimate > cap:
        raise CostCapExceeded(
            f"estimated ${estimate:.2f} ({items} items x k={k} x {variants} variant(s) x "
            f"${call_estimate:g} a call) is over the ${cap:.2f} cost cap in evals/config.py"
        )
    return estimate


def run_date(now: datetime) -> date:
    """The day results are stamped with: ``now``'s date in ``DEFAULT_TIMEZONE`` (the container
    runs on UTC, so a Chicago-evening run would otherwise be stamped tomorrow)."""
    return now.astimezone(ZoneInfo(get_settings().default_timezone)).date()


def load_seed(path: Path) -> dict[str, Any]:
    seed: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return seed


def merge_seed(base: dict[str, Any], extra: dict[str, Any] | None) -> dict[str, Any]:
    """``base`` with ``extra``'s courses, syllabi and calendar events added after its own."""
    if not extra:
        return base
    merged = dict(base)
    for key in ("courses", "syllabi", "calendar_events"):
        merged[key] = [*base.get(key, []), *extra.get(key, [])]
    return merged


async def seeded_refs(session: AsyncSession, user_id: uuid.UUID) -> dict[str, str]:
    """The owner's seeded rows by reference: ``deadline:<title>``, ``course:<code>`` and
    ``syllabus:<filename>``, each to its id. A name two rows share is left out, so a reference
    to it fails loudly rather than picking one."""
    found: dict[str, list[str]] = {}
    queries = [
        ("deadline", select(Deadline.title, Deadline.id).where(Deadline.user_id == user_id)),
        ("course", select(Course.code, Course.id).where(Course.user_id == user_id)),
        ("syllabus", select(Document.filename, Document.id).where(Document.user_id == user_id)),
    ]
    for kind, query in queries:
        for name, row_id in (await session.execute(query)).all():
            found.setdefault(f"{kind}:{name}", []).append(str(row_id))
    return {ref: ids[0] for ref, ids in found.items() if len(ids) == 1}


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
    for syllabus in seed.get("syllabi", []):
        _seed_waiting_syllabus(session, user.id, syllabus)
    await session.commit()
    return user.id


def _day(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _invented_syllabus_text(detected: dict[str, Any]) -> str:
    course = " ".join(filter(None, [detected.get("code"), detected.get("term")])) or "Course"
    return (
        f"{course} Syllabus\n"
        "Grading: Homework 40%, Exams 60%.\n"
        "Late work loses 10% per day.\n"
        "Exam 1: Thursday, November 12, 7-9 PM.\n"
    )


def _seed_waiting_syllabus(session: AsyncSession, user_id: uuid.UUID, spec: dict[str, Any]) -> None:
    """A Syllabus with no Course yet: waiting for the answer to "Is this for <course>, or a new
    course?"."""
    filename = spec["filename"]
    session.add(
        Document(
            user_id=user_id,
            course_id=None,
            filename=filename,
            sha256=hashlib.sha256(filename.encode()).hexdigest(),
            page_count=1,
            raw_text=spec.get("raw_text") or _invented_syllabus_text(spec["detected_course"]),
            detected_course=spec["detected_course"],
        )
    )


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
        purge_after=_day(spec.get("purge_after")),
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
                due_at=datetime.fromisoformat(d["due_at"]) if d.get("due_at") else None,
                week_number=d.get("week_number"),
                weekday=d.get("weekday"),
                time_assumed=d.get("time_assumed", False),
                date_text=d.get("date_text", d.get("due_at", "")),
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

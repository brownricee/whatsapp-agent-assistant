"""The extraction runner: each private syllabus through ingestion, then scored and written.

Real API calls: never run in CI (the smoke test scripts the model instead). The data is private:
the labels (``private/datasets/extraction.json``) and the PDFs (``private/fixtures/syllabi/``)
are gitignored. Without the labels the run is skipped; a syllabus whose PDF is missing is
skipped and listed.

Labels are a JSON list, one object per syllabus: ``split``, ``id``, ``pdf`` (its file name in the
syllabi folder), ``deadlines`` (each ``title``, ``type`` and ``date``, YYYY-MM-DD, the day it is
due: only Deadlines the syllabus dates to a day, by calendar date or by week and weekday) and
``grading`` (each Grading Component's ``name`` and ``weight``, 0.3 for 30%; empty when no scheme
is stated).

Each syllabus gets a fresh owner (not linked to Google, so no calendar question is asked) and an
inbound document message, then goes through ingestion as a sent PDF does after its download:
``read_syllabus``, ``detect_course`` and ``finish_ingestion``, which creates the Course and
stores its Deadlines (dated from the term, the UT term table's when the syllabus gives none) and
grading scheme. No WhatsApp, Calendar or Voyage call is made, and no chunks are stored (search is
not measured here). The stored Deadlines' days in the User Timezone and the stored Grading
Components are the predictions. A syllabus whose detection or extraction failed has none, so it
counts as predicting nothing. The ingestion ``agent_runs`` rows stay in the eval database for
the latency and cost table, which is why this run keeps the database the tool-call eval rebuilt
(run on its own again, it adds a second set: ``make evals`` rebuilds first).
"""

import asyncio
import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import anthropic
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.db.models import (
    Course,
    Deadline,
    Direction,
    Document,
    GradingComponent,
    Message,
    MessageStatus,
    User,
)
from app.ingestion.deadlines import EXTRACTION_FAILED, user_timezone
from app.ingestion.detect import DetectionFailed, detect_course
from app.ingestion.forced_call import IngestionLLM
from app.ingestion.pdf import UnreadablePdf, read_syllabus
from app.ingestion.pipeline import finish_ingestion, new_course
from app.worker import LLM_TIMEOUT_SECONDS
from evals.extraction.scoring import (
    DeadlineItem,
    DeadlineScore,
    GradingScore,
    Weight,
    score_deadlines,
    score_grading,
)
from evals.harness import (
    EXTRACTION_OWNER,
    PRIVATE_DATASETS,
    check_eval_database,
    prepare_database,
    share,
)
from evals.splits import LOCK, check_split, locked_items, result_stem

EVAL_NAME = "extraction"
LABELS = PRIVATE_DATASETS / "extraction.json"


@dataclass(frozen=True)
class ExtractionResult:
    deadlines: DeadlineScore
    grading: GradingScore
    skipped: list[str]  # syllabi whose PDF is missing


@dataclass(frozen=True)
class _Extracted:
    """What ingestion stored for one syllabus; ``error`` when it stored nothing to score."""

    course: str | None = None  # as detected, "CS 429 (Fall 2026)"
    deadlines: list[DeadlineItem] | None = None
    grading: list[Weight] | None = None
    reply: str | None = None
    error: str | None = None


def load_labels(path: Path) -> list[dict[str, Any]]:
    labels: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    # The five original private labels predate the split.
    if path.name == LABELS.name:
        for item in labels:
            item.setdefault("split", "dev")
    return labels


def _present(
    labels: Path, syllabi: Path, split: str, lock: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    """The labelled syllabi whose PDF is there, and the ids of those whose PDF is not; nothing
    when there are no labels."""
    if not labels.is_file():
        return [], []
    items = locked_items(labels, lock) if split == "test" else load_labels(labels)
    check_split(items, split)
    present = [item for item in items if (syllabi / item["pdf"]).is_file()]
    return present, [str(item["id"]) for item in items if item not in present]


def _labelled_deadlines(item: dict[str, Any]) -> list[DeadlineItem]:
    return [
        DeadlineItem(d["title"], d["type"], date.fromisoformat(d["date"]))
        for d in item.get("deadlines", [])
    ]


def _labelled_weights(item: dict[str, Any]) -> list[Weight]:
    return [Weight(c["name"], float(c["weight"])) for c in item.get("grading", [])]


async def _new_owner(
    sessions: async_sessionmaker[AsyncSession], filename: str
) -> tuple[uuid.UUID, uuid.UUID]:
    """A fresh owner (``DEFAULT_TIMEZONE``) and the inbound document message their syllabus
    arrived in; their ids. The phone number is random, so a run never collides with an earlier
    one left in the database."""
    async with sessions() as session, session.begin():
        user = User(
            wa_phone=f"{EXTRACTION_OWNER}{uuid.uuid4().hex[:12]}",
            timezone=get_settings().default_timezone,
        )
        session.add(user)
        await session.flush()
        message = Message(
            user_id=user.id,
            direction=Direction.IN,
            type="document",
            filename=filename,
            status=MessageStatus.PROCESSING,
        )
        session.add(message)
        await session.flush()
        return user.id, message.id


async def _extract(
    *,
    sessions: async_sessionmaker[AsyncSession],
    llm: anthropic.AsyncAnthropic,
    model: str,
    pdf: Path,
    now: datetime,
) -> _Extracted:
    """Ingest one syllabus as a fresh owner; what was stored."""
    data = await asyncio.to_thread(pdf.read_bytes)
    try:
        pages = await asyncio.to_thread(read_syllabus, data)
    except UnreadablePdf as exc:
        return _Extracted(error=f"unreadable: {exc.reason}")
    raw_text = "\f".join(page.text for page in pages)
    user_id, message_id = await _new_owner(sessions, pdf.name)
    ingestion = IngestionLLM(client=llm, model=model, sessions=sessions, message_id=message_id)
    try:
        detected = await detect_course(llm=ingestion, user_id=user_id, text=raw_text)
    except DetectionFailed:
        return _Extracted(error="course detection failed")
    if detected.code is None:
        return _Extracted(error="not read as a syllabus")

    async def attach(session: AsyncSession) -> tuple[Document, Course]:
        course = await new_course(session, user_id, detected)
        document = Document(
            user_id=user_id,
            course_id=course.id,
            filename=pdf.name,
            sha256=hashlib.sha256(data).hexdigest(),
            page_count=len(pages),
            raw_text=raw_text,
            detected_course=detected.model_dump(),
        )
        session.add(document)
        await session.flush()
        return document, course

    ingested = await finish_ingestion(
        llm=ingestion, user_id=user_id, raw_text=raw_text, attach=attach, now=now
    )
    label = f"{detected.code} ({detected.term})" if detected.term else detected.code
    if EXTRACTION_FAILED in ingested.reply:
        return _Extracted(course=label, reply=ingested.reply, error="extraction failed")
    async with sessions() as session:
        tz = await user_timezone(session, user_id)
        deadlines = (
            await session.execute(select(Deadline).where(Deadline.user_id == user_id))
        ).scalars()
        components = (
            await session.execute(
                select(GradingComponent)
                .where(GradingComponent.user_id == user_id)
                .order_by(GradingComponent.position)
            )
        ).scalars()
        return _Extracted(
            course=label,
            deadlines=[
                DeadlineItem(d.title, d.type, d.due_at.astimezone(tz).date() if d.due_at else None)
                for d in deadlines
            ],
            grading=[Weight(c.name, c.weight) for c in components],
            reply=ingested.reply,
        )


def _counts(score: DeadlineScore) -> dict[str, int]:
    return {
        "labelled": score.labelled,
        "predicted": score.predicted,
        "matched": score.matched,
        "exact": score.exact,
    }


def _summary_markdown(result: ExtractionResult, *, split: str, run_date: date, model: str) -> str:
    d, g = result.deadlines, result.grading
    rows = "".join(
        f"| {course} | {s.labelled} | {s.predicted} | {s.matched} | {s.exact} | "
        f"{'yes' if g.per_course.get(course) else 'no'} |\n"
        for course, s in d.per_course.items()
    )
    skipped = f"\nSkipped (PDF not found): {', '.join(result.skipped)}.\n" if result.skipped else ""
    return (
        f"# Extraction evals, {run_date.isoformat()}\n"
        f"\nSplit: {split}\n\n"
        f"Model `{model}`. {g.courses} private syllabi through ingestion. A predicted Deadline "
        "matches a labelled one with the same type, a date within a day and a fuzzy title "
        "match, one to one (the most matches, then the most on the same day). A course's "
        "grading is right when its extracted Grading Components pair up with the labelled "
        "ones, names matching and every weight equal, none missing or extra.\n"
        "\n"
        "| Metric | Value |\n"
        "|---|---|\n"
        f"| Deadline precision | {share(d.matched, d.predicted)} |\n"
        f"| Deadline recall | {share(d.matched, d.labelled)} |\n"
        f"| Date-exact match | {share(d.exact, d.matched)} |\n"
        f"| Grading weights all correct | {share(g.all_correct, g.courses)} |\n"
        "\n"
        "## By syllabus\n"
        "\n"
        "| Syllabus | Labelled | Predicted | Matched | Same day | Weights all correct |\n"
        "|---|---|---|---|---|---|\n"
        f"{rows}"
        f"{skipped}"
    )


def _write_results(
    result: ExtractionResult,
    details: list[dict[str, Any]],
    *,
    split: str,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    model: str,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    stem = result_stem(EVAL_NAME, run_date, split)
    (results_dir / f"{stem}.md").write_text(
        _summary_markdown(result, split=split, run_date=run_date, model=model), encoding="utf-8"
    )
    d, g = result.deadlines, result.grading
    aggregate = {
        "eval": EVAL_NAME,
        "split": split,
        "date": run_date.isoformat(),
        "model": model,
        "syllabi": g.courses,
        "skipped": result.skipped,
        "deadlines": {
            **_counts(d),
            "precision": d.precision,
            "recall": d.recall,
            "date_exact": d.date_exact,
            "per_syllabus": {course: _counts(s) for course, s in d.per_course.items()},
        },
        "grading": {
            "courses": g.courses,
            "all_correct": g.all_correct,
            "share": g.share,
            "per_syllabus": dict(g.per_course),
        },
    }
    (results_dir / f"{stem}.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    (private_dir / f"{stem}.jsonl").write_text(
        "".join(json.dumps(dict(item, split=split), default=str) + "\n" for item in details),
        encoding="utf-8",
    )


async def run_extraction_eval(
    *,
    database_url: str,
    labels: Path,
    split: str = "dev",
    lock: Path = LOCK,
    syllabi: Path,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    now: datetime,
) -> ExtractionResult | None:
    """Ingest every labelled syllabus found, score the Deadline and grading extraction and write
    the results; None (nothing written, no database touched) when the labels or every PDF are
    missing. ``now`` is when the syllabi count as sent."""
    check_eval_database(database_url)
    present, skipped = _present(labels, syllabi, split, lock)
    if not present:
        return None
    prepare_database(database_url)

    settings = get_settings()
    model = settings.llm_model
    client = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value().strip(),
        timeout=LLM_TIMEOUT_SECONDS,
    )
    engine = create_async_engine(database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    extracted: dict[str, _Extracted] = {}
    try:
        for item in present:
            try:
                extracted[str(item["id"])] = await _extract(
                    sessions=sessions, llm=client, model=model, pdf=syllabi / item["pdf"], now=now
                )
            except Exception as exc:  # one broken syllabus must not end the run
                extracted[str(item["id"])] = _Extracted(error=type(exc).__name__)
    finally:
        await client.close()
        await engine.dispose()

    deadline_labels = {str(item["id"]): _labelled_deadlines(item) for item in present}
    weight_labels = {str(item["id"]): _labelled_weights(item) for item in present}
    deadline_predictions = {
        course: e.deadlines for course, e in extracted.items() if e.deadlines is not None
    }
    weight_predictions = {
        course: e.grading for course, e in extracted.items() if e.grading is not None
    }
    result = ExtractionResult(
        deadlines=score_deadlines(deadline_labels, deadline_predictions),
        grading=score_grading(weight_labels, weight_predictions),
        skipped=skipped,
    )
    details = [
        {
            "id": course,
            "detected_course": e.course,
            "error": e.error,
            "deadlines": {
                "labels": [asdict(x) for x in deadline_labels[course]],
                "extracted": None if e.deadlines is None else [asdict(x) for x in e.deadlines],
                **_counts(result.deadlines.per_course[course]),
            },
            "grading": {
                "labels": [asdict(x) for x in weight_labels[course]],
                "extracted": None if e.grading is None else [asdict(x) for x in e.grading],
                "all_correct": result.grading.per_course[course],
            },
            "reply": e.reply,
        }
        for course, e in extracted.items()
    ]
    _write_results(
        result,
        details,
        split=split,
        results_dir=results_dir,
        private_dir=private_dir,
        run_date=run_date,
        model=model,
    )
    return result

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

With ``k`` above 1 every syllabus is ingested k times (a fresh owner each time, at the production
temperature) and each run is scored on its own. Precision, recall and date-exact are reported
pooled over Deadlines and averaged per syllabus, with 95% intervals bootstrapped over syllabi;
the bootstrap's seed and resample count are recorded (see ``scoring``). Report runs on the Test
Set default to ``REPORT_K``; everyday runs to 1.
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
    DEADLINE_METRICS,
    DeadlineEstimate,
    DeadlineItem,
    DeadlineMetric,
    DeadlineScore,
    GradingScore,
    Weight,
    estimate_deadlines,
    estimate_grading,
    per_syllabus_over_runs,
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
from evals.splits import LOCK, Split, load_split, result_stem
from evals.stats import BOOTSTRAP_SEED, RESAMPLES, Interval

EVAL_NAME = "extraction"
LABELS = PRIVATE_DATASETS / "extraction.json"
REPORT_K = 3  # runs per syllabus in a report run (the Test Set)
METRIC_NAMES: dict[DeadlineMetric, str] = {
    "precision": "Deadline precision",
    "recall": "Deadline recall",
    "date_exact": "Date-exact match",
}


@dataclass(frozen=True)
class ExtractionRun:
    """One run over the syllabi, scored."""

    deadlines: DeadlineScore  # summed, with each syllabus's counts in per_course
    grading: GradingScore


@dataclass(frozen=True)
class ExtractionResult:
    runs: list[ExtractionRun]
    skipped: list[str]  # syllabi whose PDF is missing
    seed: int = BOOTSTRAP_SEED
    resamples: int = RESAMPLES

    @property
    def k(self) -> int:
        return len(self.runs)

    @property
    def per_syllabus(self) -> dict[str, DeadlineScore]:
        """Each syllabus's Deadline counts, summed over the runs."""
        return per_syllabus_over_runs([run.deadlines.per_course for run in self.runs])

    @property
    def deadlines(self) -> DeadlineScore:
        """The Deadline counts summed over every syllabus and run."""
        per_syllabus = self.per_syllabus
        return DeadlineScore(
            labelled=sum(s.labelled for s in per_syllabus.values()),
            predicted=sum(s.predicted for s in per_syllabus.values()),
            matched=sum(s.matched for s in per_syllabus.values()),
            exact=sum(s.exact for s in per_syllabus.values()),
            per_course=per_syllabus,
        )

    @property
    def grading_runs(self) -> dict[str, list[bool]]:
        """Each syllabus's grading, right or not, in each run."""
        return {
            syllabus: [run.grading.per_course[syllabus] for run in self.runs]
            for syllabus in self.runs[0].grading.per_course
        }

    def estimates(self) -> dict[DeadlineMetric, DeadlineEstimate]:
        return {
            m: estimate_deadlines(self.per_syllabus, m, seed=self.seed, resamples=self.resamples)
            for m in DEADLINE_METRICS
        }

    def grading_estimate(self) -> tuple[float, Interval | None]:
        return estimate_grading(self.grading_runs, seed=self.seed, resamples=self.resamples)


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
    return labels


def _present(
    labels: Path, syllabi: Path, split: Split, lock: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    """The labelled syllabi whose PDF is there, and the ids of those whose PDF is not; nothing
    when there are no labels."""
    if not labels.is_file():
        return [], []
    items = load_split(labels, split, load_labels, lock)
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


def _percent(value: float | None, interval: Interval | None) -> str:
    """ "50.0% [9.5, 90.5]"; "n/a" for an undefined value."""
    if value is None:
        return "n/a"
    bounds = f" [{100 * interval.low:.1f}, {100 * interval.high:.1f}]" if interval else ""
    return f"{100 * value:.1f}%{bounds}"


def _interval_json(interval: Interval | None) -> dict[str, float] | None:
    return None if interval is None else asdict(interval)


def _summary_markdown(result: ExtractionResult, *, split: Split, run_date: date, model: str) -> str:
    d, k = result.deadlines, result.k
    numerators = {"precision": (d.matched, d.predicted), "recall": (d.matched, d.labelled)}
    numerators["date_exact"] = (d.exact, d.matched)
    metric_rows = "".join(
        f"| {METRIC_NAMES[m]} | {share(*numerators[m])} | "
        f"{_percent(e.pooled, e.pooled_interval)} | "
        f"{_percent(e.per_syllabus_mean, e.mean_interval)} |\n"
        for m, e in result.estimates().items()
    )
    grading, grading_interval = result.grading_estimate()
    grading_runs = result.grading_runs
    right = sum(sum(runs) for runs in grading_runs.values())
    rows = "".join(
        f"| {course} | {s.labelled} | {s.predicted} | {s.matched} | {s.exact} | "
        f"{sum(grading_runs[course])}/{k} |\n"
        for course, s in d.per_course.items()
    )
    skipped = f"\nSkipped (PDF not found): {', '.join(result.skipped)}.\n" if result.skipped else ""
    return (
        f"# Extraction evals, {run_date.isoformat()}\n"
        f"\nSplit: {split}\n\n"
        f"Model `{model}`. {len(grading_runs)} private syllabi through ingestion, "
        f"k = {k} run{'s' if k != 1 else ''} each. A predicted Deadline "
        "matches a labelled one with the same type, a date within a day and a fuzzy title "
        "match, one to one (the most matches, then the most on the same day). A course's "
        "grading is right when its extracted Grading Components pair up with the labelled "
        "ones, names matching and every weight equal, none missing or extra.\n"
        "\n"
        "Pooled counts every Deadline of every run together; per syllabus averages each "
        "syllabus's own score (one leaving the metric undefined is left out). The 95% "
        f"intervals are bootstrapped over syllabi (seed {result.seed}, {result.resamples} "
        "resamples).\n"
        "\n"
        "| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |\n"
        "|---|---|---|---|\n"
        f"{metric_rows}"
        f"| Grading weights all correct | {share(right, k * len(grading_runs))} | "
        f"{_percent(grading, grading_interval)} | {_percent(grading, grading_interval)} |\n"
        "\n"
        f"## By syllabus (counts summed over the {k} run{'s' if k != 1 else ''})\n"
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
    split: Split,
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
    d = result.deadlines
    estimates = result.estimates()
    grading, grading_interval = result.grading_estimate()
    grading_runs = result.grading_runs
    aggregate = {
        "eval": EVAL_NAME,
        "split": split,
        "date": run_date.isoformat(),
        "model": model,
        "k": result.k,
        "bootstrap": {"unit": "syllabus", "seed": result.seed, "resamples": result.resamples},
        "syllabi": len(grading_runs),
        "skipped": result.skipped,
        "deadlines": {
            **_counts(d),
            "precision": estimates["precision"].pooled,
            "recall": estimates["recall"].pooled,
            "date_exact": estimates["date_exact"].pooled,
            "pooled": {
                m: {"value": e.pooled, "interval": _interval_json(e.pooled_interval)}
                for m, e in estimates.items()
            },
            "per_syllabus_mean": {
                m: {"value": e.per_syllabus_mean, "interval": _interval_json(e.mean_interval)}
                for m, e in estimates.items()
            },
            # Each syllabus's counts summed, and in each run, for paired comparisons.
            "per_syllabus": {
                course: {
                    **_counts(s),
                    "runs": [_counts(run.deadlines.per_course[course]) for run in result.runs],
                }
                for course, s in d.per_course.items()
            },
        },
        "grading": {
            "share": grading,
            "interval": _interval_json(grading_interval),
            "per_syllabus": grading_runs,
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
    split: Split = "dev",
    lock: Path = LOCK,
    syllabi: Path,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    now: datetime,
    k: int = 1,
) -> ExtractionResult | None:
    """Ingest every labelled syllabus found ``k`` times, score the Deadline and grading
    extraction of each run and write the results; None (nothing written, no database touched)
    when the labels or every PDF are missing. ``now`` is when the syllabi count as sent."""
    if k < 1:
        raise ValueError(f"k must be at least 1, not {k}")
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
    runs: list[dict[str, _Extracted]] = [{} for _ in range(k)]
    try:
        for extracted in runs:
            for item in present:
                try:
                    extracted[str(item["id"])] = await _extract(
                        sessions=sessions,
                        llm=client,
                        model=model,
                        pdf=syllabi / item["pdf"],
                        now=now,
                    )
                except Exception as exc:  # one broken syllabus must not end the run
                    extracted[str(item["id"])] = _Extracted(error=type(exc).__name__)
    finally:
        await client.close()
        await engine.dispose()

    deadline_labels = {str(item["id"]): _labelled_deadlines(item) for item in present}
    weight_labels = {str(item["id"]): _labelled_weights(item) for item in present}
    scored = [
        ExtractionRun(
            deadlines=score_deadlines(
                deadline_labels,
                {c: e.deadlines for c, e in extracted.items() if e.deadlines is not None},
            ),
            grading=score_grading(
                weight_labels,
                {c: e.grading for c, e in extracted.items() if e.grading is not None},
            ),
        )
        for extracted in runs
    ]
    result = ExtractionResult(runs=scored, skipped=skipped)
    details = [
        {
            "id": course,
            "repeat": repeat,
            "detected_course": e.course,
            "error": e.error,
            "deadlines": {
                "labels": [asdict(x) for x in deadline_labels[course]],
                "extracted": None if e.deadlines is None else [asdict(x) for x in e.deadlines],
                **_counts(run.deadlines.per_course[course]),
            },
            "grading": {
                "labels": [asdict(x) for x in weight_labels[course]],
                "extracted": None if e.grading is None else [asdict(x) for x in e.grading],
                "all_correct": run.grading.per_course[course],
            },
            "reply": e.reply,
        }
        for repeat, (extracted, run) in enumerate(zip(runs, scored, strict=True))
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

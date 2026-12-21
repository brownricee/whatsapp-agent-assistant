"""The extraction runner: each private syllabus through ingestion, then scored and written.

Real API calls: never run in CI (the smoke test scripts the model instead). The data is private:
the labels (``private/datasets/extraction.json``) and the PDFs (``private/fixtures/syllabi/``)
are gitignored. On the Dev Set, without the labels the run is skipped, and a syllabus whose PDF
is missing is skipped and listed. On the Test Set (a report run) either stops the run with
``MissingPrivateData``: published numbers never come from a subset.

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

Before touching the database or the API, a run checks its estimated cost against the cost
policy (``evals.cost``: syllabi found x k x the estimated dollars per item run, under
``COST_CAP_USD``). Its summary states what it did cost: its owners' ingestion ``agent_runs``
rows at the price table's rates.
"""

import asyncio
import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass, replace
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
from evals.cost import COST_POLICY, CostPolicy, PlannedRun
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
    failure_category,
    fraction,
    per_syllabus_over_runs,
    score_deadlines,
    score_grading,
    summed,
)
from evals.failures import failure_counts, failure_table, require_valid_run
from evals.harness import (
    EXTRACTION_OWNER,
    PRIVATE_DATASETS,
    bracket,
    check_eval_database,
    owner_phone,
    prepare_database,
    runs,
    runs_per_item,
    share,
)
from evals.latency_cost.runner import cost_line, owners_cost
from evals.splits import LOCK, Split, locked_digest, result_stem, with_pdfs
from evals.stages import EXTRACTION as STAGE
from evals.stats import BOOTSTRAP_SEED, RESAMPLES, Interval

ABLATIONS = STAGE.ablations
VARIANTS = STAGE.variants
EVAL_NAME = STAGE.name
LABELS = PRIVATE_DATASETS / "extraction.json"
REPORT_K = STAGE.k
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
        return replace(summed(per_syllabus.values()), per_course=per_syllabus)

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
    model_error: bool = False


def load_labels(path: Path) -> list[dict[str, Any]]:
    labels: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return labels


def _labelled_deadlines(item: dict[str, Any]) -> list[DeadlineItem]:
    return [
        DeadlineItem(d["title"], d["type"], date.fromisoformat(d["date"]))
        for d in item.get("deadlines", [])
    ]


def _labelled_weights(item: dict[str, Any]) -> list[Weight]:
    return [Weight(c["name"], float(c["weight"])) for c in item.get("grading", [])]


async def _new_owner(
    sessions: async_sessionmaker[AsyncSession], filename: str, owners: list[uuid.UUID]
) -> tuple[uuid.UUID, uuid.UUID]:
    """A fresh owner (``DEFAULT_TIMEZONE``) and the inbound document message their syllabus
    arrived in; their ids. The phone number is random, so a run never collides with an earlier
    one left in the database. The owner is added to ``owners``."""
    async with sessions() as session, session.begin():
        user = User(
            wa_phone=owner_phone(EXTRACTION_OWNER),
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
        owners.append(user.id)
        return user.id, message.id


async def _extract(
    *,
    sessions: async_sessionmaker[AsyncSession],
    llm: anthropic.AsyncAnthropic,
    model: str,
    pdf: Path,
    now: datetime,
    owners: list[uuid.UUID],
    term_dating: bool,
) -> _Extracted:
    """Ingest one syllabus as a fresh owner, added to ``owners``; what was stored."""
    data = await asyncio.to_thread(pdf.read_bytes)
    try:
        pages = await asyncio.to_thread(read_syllabus, data)
    except UnreadablePdf as exc:
        return _Extracted(error=f"unreadable: {exc.reason}")
    raw_text = "\f".join(page.text for page in pages)
    user_id, message_id = await _new_owner(sessions, pdf.name, owners)
    ingestion = IngestionLLM(client=llm, model=model, sessions=sessions, message_id=message_id)
    try:
        detected = await detect_course(llm=ingestion, user_id=user_id, text=raw_text)
    except DetectionFailed:
        return _Extracted(model_error=True, error="course detection failed")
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
        llm=ingestion,
        user_id=user_id,
        raw_text=raw_text,
        attach=attach,
        now=now,
        term_dating=term_dating,
    )
    label = f"{detected.code} ({detected.term})" if detected.term else detected.code
    if EXTRACTION_FAILED in ingested.reply:
        return _Extracted(
            course=label, reply=ingested.reply, model_error=True, error="extraction failed"
        )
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
    bounds = f" {bracket(interval.low, interval.high)}" if interval else ""
    return f"{100 * value:.1f}%{bounds}"


def _count_cell(n: int, of: int) -> str:
    """ "50.0% (1/2)"; "n/a (0/0)" when nothing was counted, as the other columns show it."""
    return share(n, of) if of else f"n/a ({n}/{of})"


def _interval_json(interval: Interval | None) -> dict[str, float] | None:
    return None if interval is None else asdict(interval)


def _astra_agreement(path: Path, owners: dict[str, list[DeadlineItem]]) -> DeadlineScore | None:
    if not path.is_file():
        return None
    items = load_labels(path)
    if len(items) != 2 or any(not isinstance(item.get("deadlines"), list) for item in items):
        raise ValueError("Expected two Astra deadline lists")
    blind = {item["id"]: _labelled_deadlines(item) for item in items}
    if len(blind) != 2 or not blind.keys() <= owners.keys():
        raise ValueError("Expected two distinct Test Set syllabus IDs for Astra")
    return score_deadlines({key: owners[key] for key in blind}, blind)


def _metric_json(estimates: dict[DeadlineMetric, DeadlineEstimate]) -> dict[str, Any]:
    return {
        "pooled": {
            m: {"value": e.pooled, "interval": _interval_json(e.pooled_interval)}
            for m, e in estimates.items()
        },
        "per_syllabus_mean": {
            m: {"value": e.per_syllabus_mean, "interval": _interval_json(e.mean_interval)}
            for m, e in estimates.items()
        },
    }


def _metric_rows(d: DeadlineScore, estimates: dict[DeadlineMetric, DeadlineEstimate]) -> str:
    return "".join(
        f"| {METRIC_NAMES[m]} | {_count_cell(*fraction(d, m))} | "
        f"{_percent(e.pooled, e.pooled_interval)} | "
        f"{_percent(e.per_syllabus_mean, e.mean_interval)} |\n"
        for m, e in estimates.items()
    )


def _summary_markdown(
    result: ExtractionResult, *, split: Split, run_date: date, model: str, cost: float
) -> str:
    d, k = result.deadlines, result.k
    metric_rows = _metric_rows(d, result.estimates())
    grading_share, grading_interval = result.grading_estimate()
    grading_runs = result.grading_runs
    right = sum(sum(outcomes) for outcomes in grading_runs.values())
    rows = "".join(
        f"| {course} | {s.labelled} | {s.predicted} | {s.matched} | {s.exact} | "
        f"{sum(grading_runs[course])}/{k} |\n"
        for course, s in d.per_course.items()
    )
    skipped = f"\nSkipped (PDF not found): {', '.join(result.skipped)}.\n" if result.skipped else ""
    return (
        f"# Extraction evals, {run_date.isoformat()}\n"
        f"\nSplit: {split}\n\n"
        f"Model `{model}`. {len(grading_runs)} private syllabi, "
        f"k = {runs(k)} each. A predicted Deadline "
        "matches a labelled one with the same type, a date within a day and a fuzzy title "
        "match, one to one (the most matches, then the most on the same day). A course's "
        "grading is right when its extracted Grading Components pair up with the labelled "
        "ones, names matching and every weight equal, none missing or extra.\n"
        "\n"
        "Pooled counts every Deadline of every run together; per syllabus averages each "
        "syllabus's own score (one leaving the metric undefined is left out); grading is "
        "only per syllabus, each one's share of runs right. The 95% "
        f"intervals are bootstrapped over syllabi (seed {result.seed}, {result.resamples} "
        "resamples).\n"
        "\n"
        f"{cost_line(cost)}"
        "\n"
        "| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |\n"
        "|---|---|---|---|\n"
        f"{metric_rows}"
        f"| Grading weights all correct | {share(right, k * len(grading_runs))} | - | "
        f"{_percent(grading_share, grading_interval)} |\n"
        "\n"
        f"## By syllabus (counts summed over the {runs(k)})\n"
        "\n"
        "| Syllabus | Labelled | Predicted | Matched | Same day | Weights all correct |\n"
        "|---|---|---|---|---|---|\n"
        f"{rows}"
        f"{skipped}"
    )


def _write_results(
    result: ExtractionResult,
    details: list[dict[str, Any]],
    model_errors: int,
    agreement: DeadlineScore | None,
    *,
    split: Split,
    variant: str,
    dataset_sha256: str | None,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    model: str,
    cost: float,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    stem = result_stem(EVAL_NAME, run_date, split, variant)
    counts = failure_counts(d["category"] for d in details)
    agreement_md = ""
    agreement_data = {}
    if agreement is not None:
        estimates = {
            m: estimate_deadlines(
                agreement.per_course, m, seed=result.seed, resamples=result.resamples
            )
            for m in DEADLINE_METRICS
        }
        agreement_data = {
            "astra_agreement": {
                "syllabi": list(agreement.per_course),
                "k": 1,
                **_counts(agreement),
                **_metric_json(estimates),
            }
        }
        agreement_md = (
            "\n## Blind Astra agreement with owner labels\n\n"
            "AI labels scored once against the locked owner reference on two Test Set syllabi. "
            "This does not measure agreement between two people. With only two syllabi, "
            "bootstrap intervals are descriptive.\n\n"
            "| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |\n"
            "|---|---|---|---|\n" + _metric_rows(agreement, estimates)
        )
    elif split == "test":
        agreement_md = "\nAstra agreement unavailable (private labels missing).\n"
    (results_dir / f"{stem}.md").write_text(
        _summary_markdown(result, split=split, run_date=run_date, model=model, cost=cost)
        + f"\nVariant: {variant}\nModel errors: {model_errors}\n"
        + failure_table(counts)
        + agreement_md,
        encoding="utf-8",
    )
    d = result.deadlines
    estimates = result.estimates()
    grading_share, grading_interval = result.grading_estimate()
    grading_runs = result.grading_runs
    aggregate = {
        **agreement_data,
        "eval": EVAL_NAME,
        "variant": variant,
        "failure_categories": counts,
        "split": split,
        **({"dataset_sha256": dataset_sha256} if dataset_sha256 else {}),
        "date": run_date.isoformat(),
        "model": model,
        "k": result.k,
        "cost_usd": cost,
        "model_errors": model_errors,
        "bootstrap": {"unit": "syllabus", "seed": result.seed, "resamples": result.resamples},
        "syllabi": len(grading_runs),
        "skipped": result.skipped,
        "deadlines": {
            **_counts(d),
            "precision": estimates["precision"].pooled,
            "recall": estimates["recall"].pooled,
            "date_exact": estimates["date_exact"].pooled,
            **_metric_json(estimates),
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
            "share": grading_share,
            "interval": _interval_json(grading_interval),
            "per_syllabus": grading_runs,
        },
    }
    (results_dir / f"{stem}.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    (private_dir / f"{stem}.jsonl").write_text(
        "".join(
            json.dumps(dict(item, split=split, variant=variant), default=str) + "\n"
            for item in details
        ),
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
    variant: str = "production",
    cost: CostPolicy = COST_POLICY,
) -> ExtractionResult | None:
    """Ingest every labelled syllabus found ``k`` times, score the Deadline and grading
    extraction of each run and write the results; None (nothing written, no database touched)
    when the Dev Set's labels or every PDF are missing (``MissingPrivateData`` on the Test Set,
    when any is). ``now`` is when the syllabi count as sent.
    ``CostCapExceeded``, with nothing touched, when the estimated cost is over the cost
    policy's cap."""
    runs_per_item(k, test_set=False, report_k=REPORT_K)  # validates k
    check_eval_database(database_url)
    settings = get_settings()
    model = STAGE.model(variant, split, settings.llm_model)
    offline = variant == STAGE.offline
    present, skipped = with_pdfs(labels, syllabi, split, load_labels, lock)
    digest = locked_digest(labels, lock) if split == "test" else None
    if not present:
        return None
    deadline_labels = {str(item["id"]): _labelled_deadlines(item) for item in present}
    agreement = (
        _astra_agreement(labels.with_name("extraction.astra.json"), deadline_labels)
        if split == "test"
        else None
    )
    if not offline:
        cost.check([PlannedRun(EVAL_NAME, len(present), k, variant=variant)], model=model)
    syllabus_runs: list[dict[str, _Extracted]] = [{} for _ in range(k)]
    if offline:
        for item in present:
            try:
                prediction = await asyncio.to_thread(
                    _regex_extract, syllabi / item["pdf"], now.year
                )
            except Exception as exc:
                prediction = _Extracted(error=type(exc).__name__)
            for extracted in syllabus_runs:
                extracted[str(item["id"])] = prediction
        spent = 0.0
    else:
        prepare_database(database_url)

        client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value().strip(),
            timeout=LLM_TIMEOUT_SECONDS,
        )
        engine = create_async_engine(database_url)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        owners: list[uuid.UUID] = []
        try:
            for extracted in syllabus_runs:
                for item in present:
                    try:
                        extracted[str(item["id"])] = await _extract(
                            sessions=sessions,
                            llm=client,
                            model=model,
                            pdf=syllabi / item["pdf"],
                            now=now,
                            owners=owners,
                            term_dating=variant != "no-term-dating",
                        )
                    except Exception as exc:  # one broken syllabus must not end the run
                        extracted[str(item["id"])] = _Extracted(
                            model_error=True, error=type(exc).__name__
                        )
        finally:
            await client.close()
            await engine.dispose()
        spent = await owners_cost(database_url, owners, cost.prices)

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
        for extracted in syllabus_runs
    ]
    result = ExtractionResult(runs=scored, skipped=skipped)
    details = [
        {
            "id": course,
            "repeat": repeat,
            "category": failure_category(
                run.deadlines.per_course[course], run.grading.per_course[course]
            ),
            "detected_course": e.course,
            "error": e.error,
            "model_error": e.model_error,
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
        for repeat, (extracted, run) in enumerate(zip(syllabus_runs, scored, strict=True))
        for course, e in extracted.items()
    ]
    model_errors = sum(e.model_error for run in syllabus_runs for e in run.values())
    _write_results(
        result,
        details,
        model_errors,
        agreement,
        split=split,
        variant=variant,
        dataset_sha256=digest,
        results_dir=results_dir,
        private_dir=private_dir,
        run_date=run_date,
        model=model,
        cost=spent,
    )
    require_valid_run(variant, model_errors)
    return result


_ASSESSMENT = re.compile(
    r"\b(?P<kind>midterm|final(?: exam)?|exam|quiz|hw|homework|assignment|lab|project|paper)"
    r"(?:\s*#?\d+)?\b",
    re.I,
)
_DATE = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}(?:/\d{4})?|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? +\d{1,2}(?:,? +\d{4})?)\b",
    re.I,
)


def _parse_day(value: str, year: int) -> date | None:
    value = value.replace(",", "").replace(".", "")
    if not re.search(r"\d{4}", value):
        value += f"/{year}" if "/" in value else f" {year}"
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def _regex_extract(pdf: Path, year: int) -> _Extracted:
    text = "\n".join(page.text for page in read_syllabus(pdf.read_bytes()))
    if term := re.search(r"\b(?:spring|summer|fall|winter)\s+(20\d\d)\b", text, re.I):
        year = int(term[1])
    deadlines = []
    grading = []
    grading_lines = 0
    for line in text.splitlines():
        if heading := re.match(
            r"\s*(?:grading(?: scheme| breakdown)?|grade weights|evaluation)\s*:?", line, re.I
        ):
            grading_lines = 10
            line = line[heading.end() :]
        if grading_lines:
            grading_lines -= 1
            for name, percent in re.findall(
                r"([A-Za-z][\w &-]*?)\s*:?\s*(\d+(?:\.\d+)?)\s*%", line
            ):
                grading.append(Weight(name.strip(), float(percent) / 100))
        if (assessment := _ASSESSMENT.search(line)) and (day := _DATE.search(line)):
            if abs(day.start() - assessment.start()) > 60:
                continue
            word = assessment["kind"].lower()
            kind = (
                "exam"
                if word in {"midterm", "exam", "final", "final exam"}
                else ("quiz" if word == "quiz" else "assignment")
            )
            if due := _parse_day(day[0], year):
                deadlines.append(DeadlineItem(assessment[0], kind, due))
    return _Extracted(deadlines=deadlines, grading=grading)

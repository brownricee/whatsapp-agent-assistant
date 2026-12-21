"""The syllabus Q&A runner: hit rate at 5 for each search mode, and judged hybrid answers.

Real API calls (Anthropic, and Voyage for the embeddings): never run in CI (the integration test
scripts both). The data is private: the questions (``private/datasets/qa.json``) and the PDFs
(``private/fixtures/syllabi/``) are gitignored. Without the questions, or any of their PDFs, the
run is skipped; a question whose PDF is missing is skipped and listed.

Questions are a JSON list: ``split`` (dev or test), ``source`` (owner or claude), ``id``,
``pdf`` (its file name in the syllabi folder), ``question``, ``answer`` (the reference answer)
and ``reference`` (``section``, null for text under no heading, and ``page``: where the answer
is).

Each syllabus is ingested once, as one owner (``QA_OWNER``), the way a sent PDF is: read and
chunked, its Course detected (one model call), its chunks embedded, then the Course, Syllabus and
chunks stored, with the Deadlines and grading scheme extracted from it (``finish_ingestion``),
so questions about grading and Deadlines find them as a student's would. Then, per question:

- **Retrieval**: the question's own words searched in each mode (``hybrid``, ``vector``,
  ``keyword``: ``hybrid_search``'s internal mode) within its syllabus's Course; a hit at 5 is
  scored by ``scoring.is_hit``. The agent would write its own query; the question is used as is
  so the three modes see the same input.
- **Answer** (hybrid only, the agent's own search): the question goes through ``agent_reply`` as
  a fresh owner holding a copy of every ingested Course, Syllabus and chunk (so no question sees
  another's conversation), at ``now``. The reply is the answer.
- **Judgement**: ``EVAL_JUDGE_MODEL`` grades the answer correct, partial or wrong against the
  reference answer and section (``judge.RUBRIC``). A question with no reply is wrong, not judged.

Every results file carries the judge's agreement with the owner (``judge.Judge``): measured
afresh on every run when the owner's grades (``private/datasets/qa-owner.json``, #97) are there,
otherwise recorded as not measured with κ null. Writes ``qa-<date>.md`` and ``.json`` to the
committed results and each question's detail (it quotes the syllabus) to the private results.
"""

import asyncio
import hashlib
import json
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import anthropic
import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agent.search_tools import SearchMode, hybrid_search
from app.agent.service import agent_reply
from app.core.config import get_settings
from app.core.token_cipher import TokenCipher
from app.db.models import (
    Chunk,
    Course,
    Deadline,
    Direction,
    Document,
    GradingComponent,
    GradingRuleRow,
    GradingScaleLetter,
    Message,
    MessageStatus,
    User,
)
from app.ingestion.chunk import chunk_syllabus
from app.ingestion.deadlines import EXTRACTION_FAILED
from app.ingestion.detect import DetectionFailed, detect_course
from app.ingestion.embed import embed_chunks
from app.ingestion.forced_call import IngestionLLM
from app.ingestion.pdf import UnreadablePdf, read_syllabus
from app.ingestion.pipeline import finish_ingestion, new_course
from app.integrations.voyage import Embedded, EmbeddingFailed, InputType, VoyageClient
from app.worker import LLM_TIMEOUT_SECONDS
from evals.fake_calendar import FakeCalendar
from evals.harness import (
    PRIVATE_DATASETS,
    QA_OWNER,
    bracket,
    check_eval_database,
    owner_phone,
    prepare_database,
    runs,
    seed_owner,
    share,
)
from evals.qa.judge import RUBRIC, Answer, Judge, Validation, anthropic_complete
from evals.qa.scoring import Found, Grade, HitRate, Reference, hit_rate, is_hit
from evals.splits import LOCK, Split, result_stem, with_pdfs
from evals.stats import Interval, wilson

EVAL_NAME = "qa"
QUESTIONS = PRIVATE_DATASETS / "qa.json"
OWNER_GRADES = PRIVATE_DATASETS / "qa-owner.json"
MODES: tuple[SearchMode, ...] = ("hybrid", "vector", "keyword")
QA_K = 1  # runs per question: no report run repeats this eval yet
NO_OWNER_GRADES = "no owner grades yet (private/datasets/qa-owner.json, #97)"


@dataclass(frozen=True)
class _StrictVoyage(VoyageClient):
    """A ``VoyageClient`` whose failure stops the eval. ``hybrid_search`` falls back to keyword
    search when a question cannot be embedded, which would score a Voyage outage as misses."""

    async def embed(self, texts: list[str], input_type: InputType) -> Embedded:
        try:
            return await super().embed(texts, input_type)
        except EmbeddingFailed as exc:
            raise RuntimeError(f"Voyage did not embed a question: {exc}") from exc


@dataclass(frozen=True)
class QAResult:
    hits: dict[SearchMode, HitRate]
    grades: dict[str, Grade]  # each question's hybrid answer, by id
    validation: Validation | None  # None when there are no owner grades to measure against
    skipped: list[str]  # questions whose PDF is missing

    @property
    def grade_counts(self) -> dict[Grade, int]:
        counts = Counter(self.grades.values())
        return {grade: counts[grade] for grade in Grade}


@dataclass
class _Syllabus:
    """An ingested syllabus: its Course in the ingesting owner's rows, and what to copy."""

    course_id: uuid.UUID
    course: dict[str, Any]
    document: dict[str, Any]
    chunks: list[dict[str, Any]] = field(default_factory=list)
    extras: list[tuple[type[Any], dict[str, Any]]] = field(default_factory=list)


def load_questions(path: Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return questions


def _reference(item: dict[str, Any]) -> Reference:
    return Reference(item["reference"].get("section"), int(item["reference"]["page"]))


def _cited(reference: Reference) -> str:
    return reference.section if reference.section is not None else f"p. {reference.page}"


def judge_reference(item: dict[str, Any]) -> str:
    """The reference the judge grades against: the question's answer and where it is."""
    return f"{item['answer']} (Syllabus section: {_cited(_reference(item))})"


async def _new_owner(sessions: async_sessionmaker[AsyncSession]) -> uuid.UUID:
    async with sessions() as session, session.begin():
        user = User(
            wa_phone=owner_phone(QA_OWNER),
            timezone=get_settings().default_timezone,
        )
        session.add(user)
        await session.flush()
        return user.id


async def _ingest(
    *,
    sessions: async_sessionmaker[AsyncSession],
    llm: anthropic.AsyncAnthropic,
    voyage: VoyageClient,
    model: str,
    user_id: uuid.UUID,
    pdf: Path,
    now: datetime,
) -> _Syllabus | None:
    """One syllabus ingested for ``user_id`` as a sent PDF is: read, chunked, detected and
    embedded, then stored with its Deadlines and grading scheme (``finish_ingestion``); None when
    it cannot be read or detected. A failed extraction stops the run: the questions about grading
    and Deadlines would be answered from nothing, and look like the agent's misses."""
    data = await asyncio.to_thread(pdf.read_bytes)
    try:
        pages = await asyncio.to_thread(read_syllabus, data)
    except UnreadablePdf:
        return None
    raw_text = "\f".join(page.text for page in pages)
    chunks = chunk_syllabus(pages)
    async with sessions() as session, session.begin():
        message = Message(
            user_id=user_id,
            direction=Direction.IN,
            type="document",
            filename=pdf.name,
            status=MessageStatus.PROCESSING,
        )
        session.add(message)
        await session.flush()
        message_id = message.id
    ingestion = IngestionLLM(client=llm, model=model, sessions=sessions, message_id=message_id)
    try:
        detected = await detect_course(llm=ingestion, user_id=user_id, text=raw_text)
    except DetectionFailed:
        return None
    if detected.code is None:
        return None
    embeddings = await embed_chunks(voyage, user_id, detected.code, chunks)
    copied = [
        {"section": c.section, "page_start": c.page_start, "content": c.content, "embedding": e}
        for c, e in zip(chunks, embeddings, strict=True)
    ]
    document = {
        "filename": pdf.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "page_count": len(pages),
        "raw_text": raw_text,
        "detected_course": detected.model_dump(),
    }
    stored: list[uuid.UUID] = []

    async def attach(session: AsyncSession) -> tuple[Document, Course]:
        course = await new_course(session, user_id, detected)
        syllabus = Document(user_id=user_id, course_id=course.id, **document)
        session.add(syllabus)
        await session.flush()
        session.add_all(
            Chunk(user_id=user_id, document_id=syllabus.id, course_id=course.id, **chunk)
            for chunk in copied
        )
        await session.flush()
        stored.append(course.id)
        return syllabus, course

    ingested = await finish_ingestion(
        llm=ingestion, user_id=user_id, raw_text=raw_text, attach=attach, now=now
    )
    if EXTRACTION_FAILED in ingested.reply:
        raise RuntimeError(f"Extraction failed for {pdf.name}; see the log")
    [course_id] = stored
    async with sessions() as session:
        course_row = await session.get_one(Course, course_id)
        extras: list[tuple[type[Any], dict[str, Any]]] = []
        for model_class in COPIED_WITH_COURSE:
            rows: list[Any] = list(
                (
                    await session.execute(
                        select(model_class).where(model_class.course_id == course_id)
                    )
                ).scalars()
            )
            extras.extend((model_class, _columns(row)) for row in rows)
    return _Syllabus(course_id, _columns(course_row), document, copied, extras)


# What a Course brings from its Syllabus besides the chunks, copied to each question's owner.
# None of these rows points at another (Grades point at components, but a new Course has none).
COPIED_WITH_COURSE: tuple[type[Any], ...] = (
    Deadline,
    GradingComponent,
    GradingRuleRow,
    GradingScaleLetter,
)
_NOT_COPIED = {"id", "created_at", "updated_at", "user_id", "course_id", "document_id"}


def _columns(row: Any) -> dict[str, Any]:
    """A row's own values, without its ids, timestamps, owner, Course or Syllabus."""
    return {
        column.key: getattr(row, column.key)
        for column in row.__table__.columns
        if column.key not in _NOT_COPIED and column.computed is None
    }


async def _store(session: AsyncSession, user_id: uuid.UUID, syllabus: _Syllabus) -> uuid.UUID:
    """A copy of ``syllabus``'s Course, Syllabus, chunks, Deadlines and grading scheme for
    ``user_id``; the new Course's id."""
    row = Course(user_id=user_id, **syllabus.course)
    session.add(row)
    await session.flush()
    document = Document(user_id=user_id, course_id=row.id, **syllabus.document)
    session.add(document)
    await session.flush()
    session.add_all(
        Chunk(user_id=user_id, document_id=document.id, course_id=row.id, **chunk)
        for chunk in syllabus.chunks
    )
    for model_class, values in syllabus.extras:
        linked = {"document_id": document.id} if model_class is Deadline else {}
        session.add(model_class(user_id=user_id, course_id=row.id, **linked, **values))
    await session.flush()
    return row.id


async def _answer(
    *,
    sessions: async_sessionmaker[AsyncSession],
    llm: anthropic.AsyncAnthropic,
    voyage: VoyageClient,
    cipher: TokenCipher,
    syllabi: list[_Syllabus],
    question: str,
    now: datetime,
) -> tuple[str | None, str | None]:
    """The agent's reply to ``question`` from a fresh owner holding every syllabus, and the
    error when there is none."""
    async with sessions() as session:
        user_id = await seed_owner(
            session,
            {"timezone": get_settings().default_timezone},
            wa_phone=owner_phone(QA_OWNER),
            cipher=cipher,
        )
    async with sessions() as session, session.begin():
        for syllabus in syllabi:
            await _store(session, user_id, syllabus)
        inbound = Message(
            user_id=user_id,
            direction=Direction.IN,
            type="text",
            body=question,
            status=MessageStatus.PROCESSING,
            created_at=now,
        )
        session.add(inbound)
        await session.flush()
        inbound_id = inbound.id
    calendar = FakeCalendar([], time_zone=get_settings().default_timezone)
    async with httpx.AsyncClient(transport=calendar.transport()) as http:
        try:
            reply = await agent_reply(
                sessions=sessions,
                http=http,
                llm=llm,
                voyage=voyage,
                cipher=cipher,
                user_id=user_id,
                inbound_message_id=inbound_id,
                text=question,
                now=now,
            )
        except Exception as exc:  # one broken question must not end the run
            return None, type(exc).__name__
    return reply, None


def _summary_markdown(
    result: QAResult, *, split: Split, run_date: date, model: str, judge_model: str
) -> str:
    rows = "".join(
        f"| {mode} | {share(rate.hits, rate.questions)} "
        f"{bracket(rate.interval.low, rate.interval.high)} |\n"
        for mode, rate in result.hits.items()
    )
    counts, n = result.grade_counts, len(result.grades)
    grade_rows = "".join(
        f"| {grade} | {share(counts[grade], n)} {bracket(i.low, i.high)} |\n"
        for grade, i in _grade_intervals(result).items()
    )
    skipped = f"\nSkipped (PDF not found): {', '.join(result.skipped)}.\n" if result.skipped else ""
    return (
        f"# Syllabus Q&A eval, {run_date.isoformat()}\n"
        f"\nSplit: {split}\n\n"
        f"Agent model `{model}`, judge model `{judge_model}`. {n} private questions, k = "
        f"{runs(QA_K)} per question. A question "
        "is a hit at 5 when any of the top 5 results searched with its own words has the "
        "reference's section (or page, for text under no heading). Wilson 95% intervals over "
        "the questions in brackets. Answers come from the agent (hybrid search) and are judged "
        "against the reference answer. A result's page is the page its chunk starts on.\n"
        "\n"
        "## Hit rate at 5\n"
        "\n"
        "| Mode | Hit rate at 5 [95% CI] |\n"
        "|---|---|\n"
        f"{rows}"
        "\n"
        "## Hybrid answers, judged\n"
        "\n"
        "| Grade | Share [95% CI] |\n"
        "|---|---|\n"
        f"{grade_rows}"
        f"{skipped}"
    )


def _metrics(
    result: QAResult, *, split: Split, run_date: date, model: str, judge_model: str
) -> dict[str, object]:
    return {
        "eval": EVAL_NAME,
        "split": split,
        "date": run_date.isoformat(),
        "model": model,
        "judge_model": judge_model,
        "k": QA_K,
        "questions": len(result.grades),
        "skipped": result.skipped,
        "hit_rate_at_5": {mode: asdict(rate) for mode, rate in result.hits.items()},
        "answers": {str(grade): count for grade, count in result.grade_counts.items()},
        "answer_intervals": {str(g): asdict(i) for g, i in _grade_intervals(result).items()},
    }


def _grade_intervals(result: QAResult) -> dict[Grade, Interval]:
    """Each grade's Wilson 95% interval over the judged questions."""
    n = len(result.grades)
    return {g: wilson(result.grade_counts[g] / n if n else 0.0, n) for g in Grade}


async def run_qa_eval(
    *,
    database_url: str,
    questions: Path,
    split: Split = "dev",
    lock: Path = LOCK,
    syllabi: Path,
    owner_grades: Path = OWNER_GRADES,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    now: datetime,
) -> QAResult | None:
    """Ingest the questions' syllabi, score retrieval in every mode, answer and judge every
    question and write the results; None (nothing written, no database touched) when the
    questions or every PDF are missing. ``ValueError`` without a ``VOYAGE_API_KEY``: the vector
    and hybrid modes need embeddings."""
    check_eval_database(database_url)
    present, skipped = with_pdfs(questions, syllabi, split, load_questions, lock)
    if not present:
        return None
    settings = get_settings()
    if not settings.voyage_api_key.get_secret_value().strip():
        raise ValueError("The Q&A eval needs VOYAGE_API_KEY: vector search embeds")
    llm = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value().strip(),
        timeout=LLM_TIMEOUT_SECONDS,
    )
    try:  # refuses a judge model that is the agent's before anything is touched
        judge = Judge(
            settings.eval_judge_model,
            RUBRIC,
            anthropic_complete(llm),
            agent_model=settings.llm_model,
        )
    except ValueError:
        await llm.close()
        raise
    prepare_database(database_url)

    model = settings.llm_model
    cipher = TokenCipher(settings.token_encryption_key)
    engine = create_async_engine(database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    details: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=30.0) as voyage_http:
            voyage = VoyageClient.from_settings(voyage_http, settings)
            if voyage is None:  # checked above; for the type checker
                raise ValueError("The Q&A eval needs VOYAGE_API_KEY")
            ingester = await _new_owner(sessions)
            ingested: dict[str, _Syllabus | None] = {}
            for pdf in dict.fromkeys(item["pdf"] for item in present):
                ingested[pdf] = await _ingest(
                    sessions=sessions,
                    llm=llm,
                    voyage=voyage,
                    model=model,
                    user_id=ingester,
                    pdf=syllabi / pdf,
                    now=now,
                )
            stored = [s for s in ingested.values() if s is not None]
            if any(all(c["embedding"] is None for c in s.chunks) for s in stored):
                # Vector search would find nothing and every vector-mode question would miss.
                raise RuntimeError("Voyage did not embed a syllabus; see the log")
            strict = _StrictVoyage(voyage.http, voyage.api_key, voyage.model, voyage.dim)
            hits: dict[SearchMode, list[bool]] = {mode: [] for mode in MODES}
            grades: dict[str, Grade] = {}
            for item in present:
                reference, syllabus = _reference(item), ingested[item["pdf"]]
                found: dict[str, list[dict[str, Any]]] = {}
                for mode in MODES:
                    results = (
                        []
                        if syllabus is None
                        else await hybrid_search(
                            sessions,
                            strict,
                            ingester,
                            item["question"],
                            [syllabus.course_id],
                            mode=mode,
                        )
                    )
                    top = [Found(r.section, r.page) for r in results]
                    hits[mode].append(is_hit(reference, top))
                    found[mode] = [asdict(f) for f in top]
                reply, error = await _answer(
                    sessions=sessions,
                    llm=llm,
                    voyage=voyage,
                    cipher=cipher,
                    syllabi=stored,
                    question=item["question"],
                    now=now,
                )
                answer = Answer(
                    item["question"],
                    judge_reference(item),
                    reply or "",
                )
                grades[str(item["id"])] = (
                    Grade.WRONG if reply is None else await judge.grade(answer)
                )
                details.append(
                    {
                        "id": item["id"],
                        "question": item["question"],
                        "reference": asdict(reference),
                        "found": found,
                        "hits": {mode: hits[mode][-1] for mode in MODES},
                        "answer": reply,
                        "error": error if syllabus is not None else "syllabus not ingested",
                        "grade": str(grades[str(item["id"])]),
                    }
                )
        # Inside the client's lifetime: measuring the judge against the owner's grades calls it.
        result = QAResult(
            hits={mode: hit_rate(outcomes) for mode, outcomes in hits.items()},
            grades=grades,
            validation=None,
            skipped=skipped,
        )
        stem = result_stem(EVAL_NAME, run_date, split)
        metrics = _metrics(
            result, split=split, run_date=run_date, model=model, judge_model=judge.model
        )
        summary = _summary_markdown(
            result, split=split, run_date=run_date, model=model, judge_model=judge.model
        )
        base = results_dir / stem
        await asyncio.to_thread(_write_details, private_dir / f"{stem}.jsonl", details, split)
        if await asyncio.to_thread(owner_grades.is_file):
            validation = await judge.write_results(
                panel=owner_grades, base=base, metrics=metrics, summary=summary
            )
            result = QAResult(result.hits, result.grades, validation, result.skipped)
        else:
            await asyncio.to_thread(
                judge.write_unmeasured,
                base=base,
                metrics=metrics,
                summary=summary,
                reason=NO_OWNER_GRADES,
            )
    finally:
        await llm.close()
        await engine.dispose()
    return result


def _write_details(path: Path, details: list[dict[str, Any]], split: Split) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(dict(d, split=split)) + "\n" for d in details), encoding="utf-8"
    )

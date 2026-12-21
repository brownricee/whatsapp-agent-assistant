"""The extraction eval runner end to end (#74), on its own eval database, with the scripted
Anthropic fake standing in for the model and a built PDF standing in for a private syllabus.

It checks what a run promises: each labelled syllabus goes through ingestion (course detection,
then the Deadlines and grading extraction) as a fresh owner, what ingestion stored is scored
against the labels, the summary, aggregate and per-syllabus detail are written, and the
ingestion runs stay in the eval database. Without the private labels or PDFs the run is skipped
and nothing is written.
"""

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, text

from evals.cost import CostCapExceeded, CostPolicy
from evals.extraction.runner import run_extraction_eval
from evals.splits import MissingPrivateData, Split
from tests.fakes import ScriptedAnthropic, call_tool
from tests.pdfs import text_pdf
from tests.support import row_count

pytestmark = pytest.mark.services

RUN_DATE = date(2026, 12, 19)
NOW = datetime(2026, 12, 19, 16, 0, tzinfo=UTC)

LABELS: list[dict[str, Any]] = [
    {
        "id": "cs429-fall2026",
        "pdf": "cs429.pdf",
        "deadlines": [
            {"title": "Homework 1", "type": "assignment", "date": "2026-09-11"},
            {"title": "Midterm 1", "type": "exam", "date": "2026-10-08"},
        ],
        "grading": [{"name": "Homework", "weight": 0.4}, {"name": "Exams", "weight": 0.6}],
    },
    {"id": "gone", "pdf": "not-here.pdf", "deadlines": [], "grading": []},
]


def _deadline(title: str, kind: str, day: str, time: str | None = None) -> dict[str, Any]:
    return {
        "title": title,
        "type": kind,
        "date_text": day,
        "resolved_date": day,
        "time": time,
        "confidence": 0.95,
        "source_text": f"{title}: {day}",
    }


DETECT = call_tool("report_course", {"code": "CS 429", "term": "Fall 2026"})
# Homework 1 as "HW 1" a day late (a match, not same-day); the midterm missed; a quiz not labelled.
# The weights are right.
EXTRACT = call_tool(
    "report_syllabus",
    {
        "deadlines": [
            _deadline("HW 1", "assignment", "2026-09-12", time="23:00"),
            _deadline("Quiz 1", "quiz", "2026-09-18"),
        ],
        "grading_components": [
            {"name": "Exams", "weight": 0.6},
            {"name": "Homework", "weight": 0.4},
        ],
    },
)


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    labels = tmp_path / "extraction.json"
    labels.write_text(json.dumps([dict(item, split="dev") for item in LABELS]), encoding="utf-8")
    syllabi = tmp_path / "syllabi"
    syllabi.mkdir()
    (syllabi / "cs429.pdf").write_bytes(
        text_pdf(
            [
                "CS 429 Computer Organization and Architecture, Fall 2026\n"
                "Grading: Homework 40%, Exams 60%.\n"
                "HW 1 due Sep 12.\nQuiz 1 Sep 18."
            ]
        )
    )
    return labels, syllabi


@pytest.mark.parametrize("split", ["dev", "test"])
async def test_a_run_ingests_each_syllabus_scores_it_and_writes_results(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path, split: Split
) -> None:
    labels, syllabi = _inputs(tmp_path)
    lock = tmp_path / "lock.json"
    if split == "test":  # a report run needs every PDF: the Test Set has none missing
        _lock_as_test_set(labels, lock, [item for item in LABELS if item["id"] != "gone"])
    results, private = tmp_path / "results", tmp_path / "private"
    model.script([DETECT, EXTRACT])

    result = await run_extraction_eval(
        database_url=eval_database_url,
        labels=labels,
        split=split,
        lock=lock,
        syllabi=syllabi,
        results_dir=results,
        private_dir=private,
        run_date=RUN_DATE,
        now=NOW,
    )

    assert result is not None
    d = result.deadlines
    assert (d.labelled, d.predicted, d.matched, d.exact) == (2, 2, 1, 0)
    assert result.k == 1
    assert result.grading_runs == {"cs429-fall2026": [True]}
    assert result.skipped == ([] if split == "test" else ["gone"])
    # The PDF's text reached the model, and the run's ingestion calls are in the eval database.
    assert "HW 1 due Sep 12." in json.dumps(model.requests[1]["messages"])
    engine = create_engine(eval_database_url)
    try:
        with engine.connect() as conn:
            kinds = [
                row.kind
                for row in conn.execute(
                    text(
                        "SELECT kind FROM agent_runs WHERE message_id = (SELECT id FROM messages "
                        "WHERE filename = 'cs429.pdf' ORDER BY created_at DESC LIMIT 1)"
                    )
                )
            ]
            assert kinds == ["ingestion", "ingestion"]  # detection, then extraction
    finally:
        engine.dispose()

    stem = "extraction-2026-12-19-test" if split == "test" else "extraction-2026-12-19"
    summary = (results / f"{stem}.md").read_text(encoding="utf-8")
    assert f"Split: {split}" in summary
    # One syllabus: every bootstrap resample is the same, so the intervals have no width.
    assert "| Deadline precision | 50.0% (1/2) | 50.0% [50.0, 50.0] | 50.0% [50.0, 50.0] |" in (
        summary
    )
    assert "| Deadline recall | 50.0% (1/2) |" in summary
    assert "| Date-exact match | 0.0% (0/1) | 0.0% [0.0, 0.0] |" in summary
    assert "| Grading weights all correct | 100.0% (1/1) | - | 100.0% [100.0, 100.0] |" in summary
    assert "| cs429-fall2026 | 2 | 2 | 1 | 0 | 1/1 |" in summary
    assert "seed 80, 10000 resamples" in summary
    assert ("Skipped (PDF not found): gone." in summary) == (split == "dev")
    aggregate = json.loads((results / f"{stem}.json").read_text(encoding="utf-8"))
    assert aggregate["split"] == split
    if split == "test":
        assert aggregate["dataset_sha256"] == hashlib.sha256(labels.read_bytes()).hexdigest()
    assert aggregate["deadlines"]["precision"] == 0.5
    assert aggregate["grading"]["share"] == 1.0
    assert aggregate["k"] == 1
    assert aggregate["bootstrap"] == {"unit": "syllabus", "seed": 80, "resamples": 10000}
    assert aggregate["deadlines"]["per_syllabus_mean"]["recall"]["value"] == 0.5
    assert aggregate["deadlines"]["per_syllabus"]["cs429-fall2026"]["runs"] == [
        {"labelled": 2, "predicted": 2, "matched": 1, "exact": 0}
    ]
    (detail,) = [
        json.loads(line) for line in (private / f"{stem}.jsonl").read_text("utf-8").splitlines()
    ]
    assert (detail["split"], detail["repeat"]) == (split, 0)
    assert detail["detected_course"] == "CS 429 (Fall 2026)"
    # Miss, extra and date mismatch on one syllabus still contribute just one failure.
    assert detail["category"] == "extraction-miss"
    assert aggregate["failure_categories"]["extraction-miss"] == 1
    assert sum(aggregate["failure_categories"].values()) == 1
    assert "| extraction-miss | 1 |" in summary
    assert detail["error"] is None
    assert detail["deadlines"]["matched"] == 1
    assert {(x["title"], x["day"]) for x in detail["deadlines"]["extracted"]} == {
        ("HW 1", "2026-09-12"),
        ("Quiz 1", "2026-09-18"),
    }


@pytest.mark.parametrize("missing", ["labels", "pdfs"])
async def test_without_the_private_files_the_run_is_skipped(missing: str, tmp_path: Path) -> None:
    labels, syllabi = _inputs(tmp_path)
    if missing == "labels":
        labels.unlink()
    else:
        (syllabi / "cs429.pdf").unlink()
    results = tmp_path / "results"

    result = await run_extraction_eval(
        database_url="postgresql+psycopg://course:course@nowhere.invalid:5432/course_eval",
        labels=labels,
        syllabi=syllabi,
        results_dir=results,
        private_dir=tmp_path / "private",
        run_date=RUN_DATE,
        now=NOW,
    )

    assert result is None
    assert not results.exists()


@pytest.mark.parametrize("missing", ["labels", "pdfs"])
async def test_a_report_run_fails_loudly_without_every_private_file(
    missing: str, tmp_path: Path
) -> None:
    """The Test Set is for published numbers: a missing label file or PDF stops the run
    (non-zero exit), never a skip or a score over the syllabi that happen to be present."""
    labels, syllabi = _inputs(tmp_path)
    lock = tmp_path / "lock.json"
    _lock_as_test_set(labels, lock, LABELS[:1])
    if missing == "labels":
        labels.unlink()
    else:
        (syllabi / "cs429.pdf").unlink()
    results = tmp_path / "results"

    with pytest.raises(MissingPrivateData, match="cs429.pdf" if missing == "pdfs" else "labels"):
        await run_extraction_eval(
            database_url="postgresql+psycopg://course:course@nowhere.invalid:5432/course_eval",
            labels=labels,
            split="test",
            lock=lock,
            syllabi=syllabi,
            results_dir=results,
            private_dir=tmp_path / "private",
            run_date=RUN_DATE,
            now=NOW,
        )

    assert not results.exists()


def _lock_as_test_set(labels: Path, lock: Path, items: list[dict[str, Any]]) -> None:
    """Write ``items`` to ``labels`` as Test Set labels, locked in ``lock``."""
    labels.write_text(json.dumps([dict(item, split="test") for item in items]), encoding="utf-8")
    digest = hashlib.sha256(labels.read_bytes()).hexdigest()
    lock.write_text(json.dumps({labels.name: {"sha256": digest, "errata": []}}))


async def test_k_runs_ingest_each_syllabus_k_times(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    """#85: with k = 2 each syllabus is ingested twice, as a fresh owner each time, and each
    run's counts are kept per syllabus."""
    labels, syllabi = _inputs(tmp_path)
    results, private = tmp_path / "results", tmp_path / "private"
    # Run two extracts both Deadlines on the day, but one weight wrong.
    second = call_tool(
        "report_syllabus",
        {
            "deadlines": [
                _deadline("Homework 1", "assignment", "2026-09-11"),
                _deadline("Midterm 1", "exam", "2026-10-08"),
            ],
            "grading_components": [
                {"name": "Exams", "weight": 0.5},
                {"name": "Homework", "weight": 0.5},
            ],
        },
    )
    model.script([DETECT, EXTRACT, DETECT, second])

    result = await run_extraction_eval(
        database_url=eval_database_url,
        labels=labels,
        syllabi=syllabi,
        results_dir=results,
        private_dir=private,
        run_date=RUN_DATE,
        now=NOW,
        k=2,
    )

    assert result is not None and result.k == 2
    d = result.deadlines
    assert (d.labelled, d.predicted, d.matched, d.exact) == (4, 4, 3, 2)
    assert result.grading_runs == {"cs429-fall2026": [True, False]}
    summary = (results / "extraction-2026-12-19.md").read_text(encoding="utf-8")
    assert "k = 2 runs each" in summary
    # #87: the run states its own cost. Four ingestion calls of 10 input and 5 output tokens at
    # claude-sonnet-5-5's $2 and $10 per million: 4 x $0.00007 = $0.00028.
    assert "Cost: $0.0003, from this run's `agent_runs` rows" in summary
    assert "| Deadline recall | 75.0% (3/4) |" in summary
    assert "| cs429-fall2026 | 4 | 4 | 3 | 2 | 1/2 |" in summary
    aggregate = json.loads((results / "extraction-2026-12-19.json").read_text(encoding="utf-8"))
    assert aggregate["k"] == 2
    assert aggregate["cost_usd"] == pytest.approx(0.00028)
    runs = aggregate["deadlines"]["per_syllabus"]["cs429-fall2026"]["runs"]
    assert [r["matched"] for r in runs] == [1, 2]
    assert aggregate["grading"]["share"] == 0.5
    detail = [
        json.loads(line)
        for line in (private / "extraction-2026-12-19.jsonl").read_text("utf-8").splitlines()
    ]
    assert [d["repeat"] for d in detail] == [0, 1]


async def test_the_cost_cap_refuses_a_run_that_would_exceed_it_and_touches_nothing(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    """#87: the one syllabus found x k = 2 x $0.03 an item run is an estimated $0.06, over a $0.05
    cap: the run refuses before any API call, adds nothing to the eval database and writes no
    results."""
    labels, syllabi = _inputs(tmp_path)
    model.script([DETECT, EXTRACT])
    await run_extraction_eval(
        database_url=eval_database_url,
        labels=labels,
        syllabi=syllabi,
        results_dir=tmp_path / "earlier",
        private_dir=tmp_path / "earlier-private",
        run_date=RUN_DATE,
        now=NOW,
    )
    requests_before = len(model.requests)
    runs_before = row_count(eval_database_url, "agent_runs")
    results, private = tmp_path / "results", tmp_path / "private"

    with pytest.raises(CostCapExceeded, match=r"\$0\.06.*\$0\.05"):
        await run_extraction_eval(
            database_url=eval_database_url,
            labels=labels,
            syllabi=syllabi,
            results_dir=results,
            private_dir=private,
            run_date=RUN_DATE,
            now=NOW,
            k=2,
            cost=CostPolicy(cap_usd=0.05, estimated_usd_per_item={"extraction": 0.03}),
        )

    assert len(model.requests) == requests_before
    assert row_count(eval_database_url, "agent_runs") == runs_before
    assert not results.exists() and not private.exists()


async def test_regex_baseline_reads_dates_and_grading_without_a_model(
    eval_database_url: str,
    model: ScriptedAnthropic,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    labels, syllabi = _inputs(tmp_path)
    result = await run_extraction_eval(
        database_url=eval_database_url,
        labels=labels,
        syllabi=syllabi,
        results_dir=tmp_path,
        private_dir=tmp_path / "private",
        run_date=RUN_DATE,
        now=NOW,
        variant="regex",
        cost=CostPolicy(cap_usd=0, prices={}),
    )
    assert model.requests == []
    assert result is not None
    d = result.deadlines
    assert (d.predicted, d.matched, d.exact) == (2, 1, 0)
    assert result.grading_runs == {"cs429-fall2026": [True]}
    data = json.loads((tmp_path / "extraction-2026-12-19-regex.json").read_text())
    assert data["variant"] == "regex"
    assert data["cost_usd"] == 0


async def test_haiku_baseline_sends_override_on_every_request(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    labels, syllabi = _inputs(tmp_path)
    model.script([DETECT, EXTRACT])
    await run_extraction_eval(
        database_url=eval_database_url,
        labels=labels,
        syllabi=syllabi,
        now=NOW,
        results_dir=tmp_path,
        private_dir=tmp_path / "private",
        run_date=RUN_DATE,
        variant="haiku",
    )
    assert [r["model"] for r in model.requests] == ["claude-haiku-5-5"] * 2
    data = json.loads((tmp_path / f"extraction-{RUN_DATE}-haiku.json").read_text())
    assert (data["variant"], data["model"]) == ("haiku", "claude-haiku-5-5")


async def test_report_compares_baselines_in_production_summary(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    from evals.report import summarize_report

    labels, syllabi = _inputs(tmp_path)
    model.script([DETECT, EXTRACT] * 2)
    for variant in ("production", "haiku", "regex"):
        await run_extraction_eval(
            database_url=eval_database_url,
            labels=labels,
            syllabi=syllabi,
            now=NOW,
            results_dir=tmp_path,
            private_dir=tmp_path / "private",
            run_date=RUN_DATE,
            variant=variant,
        )
    summarize_report(tmp_path, "extraction", RUN_DATE, "dev")
    summary = (tmp_path / f"extraction-{RUN_DATE}.md").read_text()
    assert "| Metric | production | haiku | regex |" in summary
    assert "| Grading | 100.0% | 100.0% | 100.0% |" in summary


async def test_no_term_dating_leaves_week_dates_unresolved(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    labels, syllabi = _inputs(tmp_path)
    week = dict(
        _deadline("Homework 1", "assignment", "Week 3, Friday"),
        resolved_date=None,
        week_number=3,
        weekday="Friday",
    )
    model.script(
        [
            DETECT,
            call_tool(
                "report_syllabus",
                {
                    "deadlines": [week, _deadline("Midterm 1", "exam", "2026-10-08")],
                    "term_start_date": "2026-08-24",
                },
            ),
        ]
    )
    result = await run_extraction_eval(
        database_url=eval_database_url,
        labels=labels,
        syllabi=syllabi,
        now=NOW,
        variant="no-term-dating",
        results_dir=tmp_path,
        private_dir=tmp_path,
        run_date=RUN_DATE,
    )
    assert result is not None
    assert "week_number" not in json.dumps(model.requests[1])
    assert "term_start_date" not in json.dumps(model.requests[1])
    assert result.deadlines.exact == 1
    with create_engine(eval_database_url).connect() as conn:
        assert (
            conn.scalar(
                text("SELECT term_start_date FROM courses ORDER BY created_at DESC LIMIT 1")
            )
            is None
        )
    with pytest.raises(ValueError, match="Dev Set"):
        await run_extraction_eval(
            database_url=eval_database_url,
            labels=tmp_path / "absent",
            syllabi=syllabi,
            now=NOW,
            split="test",
            variant="no-term-dating",
            results_dir=tmp_path,
            private_dir=tmp_path,
            run_date=RUN_DATE,
        )


async def test_failed_model_call_preserves_diagnostics_and_refuses_scores(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    from tests.fakes import anthropic_error

    labels, syllabi = _inputs(tmp_path)
    model.script([DETECT, anthropic_error(400), anthropic_error(400)])
    with pytest.raises(RuntimeError, match="2 model errors"):
        await run_extraction_eval(
            database_url=eval_database_url,
            labels=labels,
            syllabi=syllabi,
            now=NOW,
            k=2,
            results_dir=tmp_path,
            private_dir=tmp_path / "private",
            run_date=RUN_DATE,
        )
    stem = f"extraction-{RUN_DATE}"
    assert json.loads((tmp_path / f"{stem}.json").read_text())["model_errors"] == 2
    assert "Model errors: 2" in (tmp_path / f"{stem}.md").read_text()


async def test_astra_agreement_scores_only_two_blind_syllabi_once(tmp_path: Path) -> None:
    labels, syllabi = _inputs(tmp_path)
    lock = tmp_path / "lock.json"
    first = LABELS[0]
    second = dict(first, id="second", deadlines=first["deadlines"][:1])
    _lock_as_test_set(labels, lock, [first, second, dict(first, id="third")])
    blind = [
        {"id": "second", "deadlines": [dict(second["deadlines"][0], date="2026-09-12")]},
        {"id": first["id"], "deadlines": first["deadlines"][:1]},
    ]
    (tmp_path / "extraction.astra.json").write_text(json.dumps(blind))
    await run_extraction_eval(
        database_url="postgresql://localhost/offline_eval",
        labels=labels,
        split="test",
        lock=lock,
        syllabi=syllabi,
        results_dir=tmp_path,
        private_dir=tmp_path / "private",
        run_date=RUN_DATE,
        now=NOW,
        variant="regex",
        k=3,
    )
    stem = tmp_path / f"extraction-{RUN_DATE}-test-regex"
    agreement = json.loads(stem.with_suffix(".json").read_text())["astra_agreement"]
    assert agreement["k"] == 1
    assert agreement["predicted"] == 2
    assert agreement["pooled"]["precision"]["value"] == 1
    assert agreement["pooled"]["recall"]["value"] == 2 / 3
    assert agreement["pooled"]["date_exact"]["value"] == 0.5
    assert agreement["per_syllabus_mean"]["recall"]["value"] == 0.75
    summary = stem.with_suffix(".md").read_text(encoding="utf-8")
    assert "Astra" in summary and "66.7% (2/3)" in summary
    assert "Homework" not in summary


@pytest.mark.parametrize("other", ["cs429-fall2026", "unknown"])
async def test_astra_agreement_requires_two_distinct_test_ids(tmp_path: Path, other: str) -> None:
    labels, syllabi = _inputs(tmp_path)
    lock = tmp_path / "lock.json"
    _lock_as_test_set(labels, lock, LABELS[:1])
    blind = [LABELS[0], dict(LABELS[0], id=other)]
    (tmp_path / "extraction.astra.json").write_text(json.dumps(blind))
    with pytest.raises(ValueError, match="two distinct Test Set"):
        await run_extraction_eval(
            database_url="postgresql://localhost/offline_eval",
            labels=labels,
            split="test",
            lock=lock,
            syllabi=syllabi,
            results_dir=tmp_path,
            private_dir=tmp_path / "private",
            run_date=RUN_DATE,
            now=NOW,
            variant="regex",
        )

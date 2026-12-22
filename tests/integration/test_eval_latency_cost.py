"""The latency and cost runner end to end (#76), on its own eval database.

It checks what a run promises: the ``agent_runs`` rows already in the eval database (the
tool-call eval's agent runs and the extraction evals' ingestion runs, not the tool-call eval's
own ingestion) are read, priced from the eval config's price table, and the dated summary and
aggregate JSON are written, agent and ingestion apart. No API is called.
"""

import json
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from evals.harness import EXTRACTION_OWNER, QA_OWNER, rebuild_database
from evals.latency_cost.runner import run_latency_cost_eval
from evals.latency_cost.scoring import Price

pytestmark = pytest.mark.services

RUN_DATE = date(2026, 12, 19)
PRICES = {"m": Price(input=2.00, cache_read=0.10, cache_write=2.50, output=10.00)}


def _seed_runs(database_url: str) -> None:
    """A tool-call owner's two agent messages and the Syllabus their Course answer ingested, and
    an extraction owner's Syllabus ingested in two calls. Only the extraction eval's ingestion
    counts: the tool-call eval's is an invented three-line syllabus."""
    engine = create_engine(database_url)
    try:
        with engine.begin() as conn:

            def owner(phone: str) -> object:
                return conn.execute(
                    text("INSERT INTO users (wa_phone) VALUES (:p) RETURNING id"), {"p": phone}
                ).scalar_one()

            def message(user: object) -> object:
                return conn.execute(
                    text(
                        "INSERT INTO messages (user_id, direction, type, status) "
                        "VALUES (:u, 'in', 'text', 'replied') RETURNING id"
                    ),
                    {"u": user},
                ).scalar_one()

            tool_calls, extraction = owner("15550000001"), owner(f"{EXTRACTION_OWNER}abc123")
            qa = owner(f"{QA_OWNER}def456")
            a1, a2 = message(tool_calls), message(tool_calls)
            syllabus = message(extraction)
            question = message(qa)
            rows = [
                # owner, kind, message, input, cache read, cache write, output, latency
                (tool_calls, "agent", a1, 13_500, 12_000, 0, 400, 2000),
                (tool_calls, "agent", a2, 20_000, 0, 15_000, 600, 6000),
                (tool_calls, "ingestion", a2, 900_000, 0, 0, 90_000, 99_000),  # not counted
                (extraction, "ingestion", syllabus, 4000, 0, 0, 100, 1500),
                (extraction, "ingestion", syllabus, 20_000, 0, 0, 3000, 25_000),
                (
                    qa,
                    "agent",
                    question,
                    700_000,
                    0,
                    0,
                    70_000,
                    77_000,
                ),  # the Q&A eval's: not counted
                (qa, "ingestion", question, 800_000, 0, 0, 80_000, 88_000),  # nor this
            ]
            for user, kind, msg, inp, read, write, out, latency in rows:
                conn.execute(
                    text(
                        "INSERT INTO agent_runs (user_id, message_id, kind, model, iterations, "
                        "input_tokens, cache_read_tokens, cache_write_tokens, output_tokens, "
                        "latency_ms) VALUES (:u, :m, :k, 'm', 1, :i, :r, :w, :o, :l)"
                    ),
                    {
                        "u": user,
                        "m": msg,
                        "k": kind,
                        "i": inp,
                        "r": read,
                        "w": write,
                        "o": out,
                        "l": latency,
                    },
                )
    finally:
        engine.dispose()


async def test_a_run_prices_the_stored_runs_and_writes_the_table(
    eval_database_url: str, tmp_path: Path
) -> None:
    rebuild_database(eval_database_url)
    _seed_runs(eval_database_url)
    results = tmp_path / "results"

    result = await run_latency_cost_eval(
        database_url=eval_database_url, results_dir=results, run_date=RUN_DATE, prices=PRICES
    )

    # Agent: $0.0082 (1,500 x 2 + 12,000 x 0.10 + 400 x 10) and
    # $0.0535 (5,000 x 2 + 15,000 x 2.50 + 600 x 10 = 10,000 + 37,500 + 6,000), per million.
    assert result.agent.messages == 2
    assert result.agent.latency_ms.median == 4000
    assert result.agent.dollars.median == pytest.approx((0.0082 + 0.0535) / 2)
    # Ingestion: one Syllabus, its two calls summed.
    assert result.ingestion.messages == 1
    assert result.ingestion.latency_ms.median == 26_500
    assert result.ingestion.tokens.median == 27_100

    aggregate = json.loads((results / "latency_cost-2026-12-19.json").read_text(encoding="utf-8"))
    assert aggregate["eval"] == "latency_cost"
    assert aggregate["date"] == "2026-12-19"
    assert aggregate["agent"]["messages"] == 2
    assert aggregate["agent"]["latency_ms"]["p95"] == 6000
    assert aggregate["agent"]["dollars"]["total"] == pytest.approx(0.0617)
    assert aggregate["ingestion"]["tokens"]["median"] == 27_100
    assert aggregate["prices"]["m"] == {
        "input": 2.0,
        "cache_read": 0.1,
        "cache_write": 2.5,
        "output": 10.0,
    }

    summary = (results / "latency_cost-2026-12-19.md").read_text(encoding="utf-8")
    assert "| Metric | Agent | Ingestion |" in summary
    assert "| Messages | 2 | 1 |" in summary
    assert "| Latency median | 4.0 s | 26.5 s |" in summary


async def test_naming_a_model_leaves_out_another_models_runs(
    eval_database_url: str, tmp_path: Path
) -> None:
    """A report leaves its Haiku baseline's ingestions beside production's in one database."""
    rebuild_database(eval_database_url)
    _seed_runs(eval_database_url)
    engine = create_engine(eval_database_url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE agent_runs SET model = 'other' WHERE user_id = "
                    "(SELECT id FROM users WHERE wa_phone LIKE :p)"
                ),
                {"p": f"{EXTRACTION_OWNER}%"},
            )
    finally:
        engine.dispose()
    results = tmp_path / "results"

    result = await run_latency_cost_eval(
        database_url=eval_database_url,
        results_dir=results,
        run_date=RUN_DATE,
        prices=PRICES,
        model="m",
    )

    assert (result.agent.messages, result.ingestion.messages) == (2, 0)
    summary = (results / "latency_cost-2026-12-19.md").read_text(encoding="utf-8")
    assert "Only runs of `m`." in summary


async def test_a_database_with_no_runs_writes_an_empty_table(
    eval_database_url: str, tmp_path: Path
) -> None:
    rebuild_database(eval_database_url)
    results = tmp_path / "results"

    result = await run_latency_cost_eval(
        database_url=eval_database_url, results_dir=results, run_date=RUN_DATE, prices=PRICES
    )

    assert (result.agent.messages, result.ingestion.messages) == (0, 0)
    summary = (results / "latency_cost-2026-12-19.md").read_text(encoding="utf-8")
    assert "| Messages | 0 | 0 |" in summary
    assert "| Latency median | – | – |" in summary

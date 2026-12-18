"""The tool-call eval runner end to end (#69), on its own eval database, with the scripted
Anthropic fake standing in for the model and a two-item dataset.

It checks what a run promises: the eval database is dropped, recreated, migrated and seeded each
run; every item runs through the real agent loop at the frozen clock (Tue Oct 20 2026, 10:00
America/Chicago) against the fake calendar; only the first response's tool calls are scored; and
the summary table, aggregate JSON and per-item detail are written.

The eval database is derived from the test database's name (``course_test`` ->
``course_eval_test``), so parallel test databases never share one and the dev database is never
touched.
"""

import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from evals.tool_calls.runner import run_tool_call_eval
from tests.conftest import TEST_ENV
from tests.fakes import ScriptedAnthropic, call_tool, say, system_text, tool_result
from tests.support import require_or_skip

pytestmark = pytest.mark.services

RUN_DATE = date(2026, 12, 18)

SEED: dict[str, Any] = {
    "courses": [
        {
            "code": "CS 429",
            "name": "Computer Organization and Architecture",
            "term": "Fall 2026",
            "term_start_date": "2026-08-26",
            "term_end_date": "2026-12-15",
            "deadlines": [
                {
                    "title": "Lab 3: Bomb",
                    "type": "assignment",
                    "due_at": "2026-10-23T23:59:00-05:00",
                    "date_text": "Oct 23",
                }
            ],
            "grading": {"components": [{"name": "Labs", "weight": 1.0}]},
            "grades": [{"component": "Labs", "label": "Lab 1", "score": 9, "max_score": 10}],
        }
    ],
    "calendar_events": [
        {
            "id": "office-hours",
            "summary": "Office hours with Prof. Patt",
            "start": "2026-10-20T14:00:00-05:00",
            "end": "2026-10-20T15:00:00-05:00",
        }
    ],
}

DATASET: list[dict[str, Any]] = [
    {
        "id": "study-thursday",
        "message": "Add a CS 429 study session Thursday 7pm",
        "expected": {
            "tool": "create_event",
            "args": {"title": "study", "start": "2026-10-22T19:00"},
        },
    },
    {
        "id": "cs429-exams-after-history",
        "message": "and what about exams?",
        "history": [
            {"role": "user", "content": "what's due for CS 429?"},
            {"role": "assistant", "content": "Lab 3: Bomb is due Friday, Oct 23, 11:59 PM."},
        ],
        "pending_action": {
            "action_type": "delete_event",
            "payload": {"event_id": "office-hours"},
            "summary": "Delete Office hours with Prof. Patt",
        },
        "expected": {"tool": "get_deadlines", "args": {"course_code": "CS 429", "type": "exam"}},
    },
]

# Item one: the right tool and arguments, then a reply. Item two: the right tool with the wrong
# type, then a second call that would have been right (not scored: only the first response is),
# then a reply.
ONE_RUN = [
    call_tool("create_event", {"title": "CS 429 Study Session", "start": "Thursday 7pm"}),
    say("Booked: CS 429 Study Session, Thursday, Oct 22, 7:00 PM."),
    call_tool("get_deadlines", {"course_code": "CS 429", "type": "assignment"}),
    call_tool("get_deadlines", {"course_code": "CS 429", "type": "exam"}, tool_id="toolu_2"),
    say("No exams on file for CS 429."),
]


def _eval_database_url() -> str:
    """The eval database next to the test database: ``<name minus _test>_eval_test``."""
    url = make_url(os.environ.get("DATABASE_URL", TEST_ENV["DATABASE_URL"]))
    name = (url.database or "").removesuffix("_test")
    return url.set(database=f"{name}_eval_test").render_as_string(hide_password=False)


@pytest.fixture
def eval_database_url() -> str:
    url = _eval_database_url()
    server = create_engine(
        make_url(url).set(database="postgres"), connect_args={"connect_timeout": 3}
    )
    try:
        with server.connect() as conn:
            conn.execute(text("SELECT 1"))
    except (OSError, SQLAlchemyError) as exc:
        require_or_skip(f"Postgres unreachable: {type(exc).__name__}")
    finally:
        server.dispose()
    return url


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "tool_calls.jsonl"
    dataset.write_text("".join(json.dumps(item) + "\n" for item in DATASET), encoding="utf-8")
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(SEED), encoding="utf-8")
    return dataset, seed


async def test_a_run_seeds_the_eval_database_scores_the_first_response_and_writes_results(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    dataset, seed = _write_inputs(tmp_path)
    results, private = tmp_path / "results", tmp_path / "private"
    model.script(ONE_RUN * 2)

    for _ in range(2):  # the second run starts again from a fresh database
        score = await run_tool_call_eval(
            database_url=eval_database_url,
            dataset=dataset,
            seed=seed,
            results_dir=results,
            private_dir=private,
            run_date=RUN_DATE,
        )

    # Scoring: both items picked the right tool; only the first had the right arguments.
    assert (score.items, score.correct_tool, score.correct_args) == (2, 2, 1)

    first, second = model.requests[0], model.requests[2]
    # The frozen clock, and the fake calendar seeded with its fixed events.
    assert "Current date and time: Tuesday, October 20, 2026, 10:00 (America/Chicago)." in (
        system_text(first)
    )
    assert "Office hours with Prof. Patt" in system_text(first)
    created = tool_result(model.requests[1])
    assert created["created"] is True
    assert created["event"]["start"] == "2026-10-22T19:00:00-05:00"
    # Item two: its own history (and none of item one's messages) and its open Pending Action
    # reach the model, and the seeded Deadline is found.
    assert [m["content"] for m in second["messages"]] == [
        "what's due for CS 429?",
        "Lab 3: Bomb is due Friday, Oct 23, 11:59 PM.",
        "and what about exams?",
    ]
    assert "Delete Office hours with Prof. Patt" in system_text(second)
    assert "Lab 3: Bomb" in json.dumps(tool_result(model.requests[3]))

    # The eval database holds one run's agent runs, not two: it was recreated.
    engine = create_engine(eval_database_url)
    try:
        with engine.connect() as conn:
            runs: int = conn.execute(text("SELECT count(*) FROM agent_runs")).scalar_one()
    finally:
        engine.dispose()
    assert runs == 2

    summary = (results / "tool_calls-2026-12-18.md").read_text(encoding="utf-8")
    assert "| Correct tool | 100.0% (2/2) |" in summary
    assert "| Correct arguments | 50.0% (1/2) |" in summary
    aggregate = json.loads((results / "tool_calls-2026-12-18.json").read_text(encoding="utf-8"))
    assert aggregate["items"] == 2
    assert aggregate["tool_accuracy"] == 1.0
    assert aggregate["args_accuracy"] == 0.5
    detail = [
        json.loads(line)
        for line in (private / "tool_calls-2026-12-18.jsonl").read_text("utf-8").splitlines()
    ]
    assert [(d["id"], d["correct_tool"], d["correct_args"]) for d in detail] == [
        ("study-thursday", True, True),
        ("cs429-exams-after-history", True, False),
    ]
    assert detail[1]["predicted"] == [
        {"name": "get_deadlines", "args": {"course_code": "CS 429", "type": "assignment"}}
    ]


async def test_the_runner_refuses_a_database_that_is_not_an_eval_database(
    tmp_path: Path,
) -> None:
    dataset, seed = _write_inputs(tmp_path)
    with pytest.raises(ValueError, match="eval"):
        await run_tool_call_eval(
            database_url="postgresql+psycopg://course:course@localhost:5432/course",
            dataset=dataset,
            seed=seed,
            results_dir=tmp_path / "results",
            private_dir=tmp_path / "private",
            run_date=RUN_DATE,
        )

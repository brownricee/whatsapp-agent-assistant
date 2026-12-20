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

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, text

from evals.cost import CostCapExceeded, CostPolicy
from evals.splits import Split
from evals.tool_calls.runner import run_tool_call_eval
from tests.fakes import (
    Reply,
    ScriptedAnthropic,
    ScriptedReply,
    call_tool,
    say,
    system_text,
    tool_result,
)
from tests.support import row_count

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


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "tool_calls.jsonl"
    dataset.write_text(
        "".join(json.dumps(dict(item, split="dev", source="owner")) + "\n" for item in DATASET),
        encoding="utf-8",
    )
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(SEED), encoding="utf-8")
    return dataset, seed


@pytest.mark.parametrize("split", ["dev", "test"])
async def test_a_run_seeds_the_eval_database_scores_the_first_response_and_writes_results(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path, split: Split
) -> None:
    dataset, seed = _write_inputs(tmp_path)
    lock = tmp_path / "lock.json"
    if split == "test":
        dataset.write_bytes(dataset.read_bytes().replace(b'"dev"', b'"test"'))
        digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
        lock.write_text(json.dumps({dataset.name: {"sha256": digest, "errata": []}}))
    results, private = tmp_path / "results", tmp_path / "private"
    model.script(ONE_RUN * 2)

    for _ in range(2):  # the second run starts again from a fresh database
        score = await run_tool_call_eval(
            database_url=eval_database_url,
            dataset=dataset,
            split=split,
            lock=lock,
            seed=seed,
            results_dir=results,
            private_dir=private,
            run_date=RUN_DATE,
        )

    # Scoring: both items picked the right tool; only the first had the right arguments.
    assert score.k == 1
    run = score.runs[0]
    assert (run.items, run.correct_tool, run.correct_args) == (2, 2, 1)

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
    assert row_count(eval_database_url, "agent_runs") == 2

    stem = "tool_calls-2026-12-18-test" if split == "test" else "tool_calls-2026-12-18"
    summary = (results / f"{stem}.md").read_text(encoding="utf-8")
    assert f"Split: {split}" in summary
    assert "k = 1 run per item." in summary
    # Wilson 95% over 2 items: 2/2 is [34.2, 100.0], 1/2 is [9.5, 90.5], 0/2 is [0.0, 65.8].
    assert "| Correct tool | 100.0% (2/2) [34.2, 100.0] | 100.0% (2/2) [34.2, 100.0] |" in summary
    assert "| Correct arguments | 50.0% (1/2) [9.5, 90.5] |" in summary
    # Item two's wrong read is neither exact nor harmful.
    assert "| Exact call | 50.0% (1/2) [9.5, 90.5] |" in summary
    assert "| Harmful Action rate | 0.0% (0/2) [0.0, 65.8] |" in summary
    # No item has an expected end state: outcome correctness is undefined, not 0%.
    assert "| Outcome correctness | - | - | - |" in summary
    assert "Items: 2 (0 with an expected end state)" in summary
    assert (
        "| owner | 2 | 100.0% (2/2) [34.2, 100.0] | 50.0% (1/2) [9.5, 90.5] | "
        "50.0% (1/2) [9.5, 90.5] | 0.0% (0/2) [0.0, 65.8] |"
    ) in summary
    aggregate = json.loads((results / f"{stem}.json").read_text(encoding="utf-8"))
    assert aggregate["split"] == split
    if split == "test":
        assert aggregate["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert (aggregate["items"], aggregate["k"]) == (2, 1)
    assert aggregate["tool_accuracy"] == 1.0
    assert aggregate["args_accuracy"] == 0.5
    assert (aggregate["exact_call_rate"], aggregate["harmful_rate"]) == (0.5, 0.0)
    assert aggregate["by_source"]["owner"]["exact_call"]["successes"] == 1
    assert aggregate["metrics"]["exact_call"]["pass_k"] == 0.5
    assert aggregate["outcome_rate"] is None
    assert aggregate["metrics"]["outcome"] is None
    assert aggregate["by_source"]["owner"]["outcome"] is None
    assert aggregate["per_item"]["cs429-exams-after-history"]["correct_tool"] == [True]
    detail = [
        json.loads(line) for line in (private / f"{stem}.jsonl").read_text("utf-8").splitlines()
    ]
    assert all(d["split"] == split and d["repeat"] == 0 for d in detail)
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


# #73: an item can list lookups the model may make first (a tool that needs an id looks it up),
# and is scored on the first response that calls anything else,
# name seeded rows by reference ("{deadline:<title>}", "{course:<code>}", "{syllabus:<file>}")
# because their ids only exist once seeded, and add state of its own to the seed (a Syllabus
# waiting for the Course question, a Course waiting for its term start) that no other item sees.
LATER_DATASET: list[dict[str, Any]] = [
    {
        "id": "remove-lab-3",
        "message": "Remove Lab 3 from CS 429, it got cancelled",
        "after_lookups": ["get_deadlines"],
        "expected": {
            "tool": "remove_deadline",
            "args": {"deadline_id": "{deadline:Lab 3: Bomb}"},
        },
    },
    {
        "id": "same-course-syllabus",
        "message": "same course",
        "seed": {
            "courses": [
                {
                    "code": "PHY 303K",
                    "term": "Fall 2026",
                    "deadlines": [
                        {
                            "title": "Problem Set 1",
                            "type": "assignment",
                            "week_number": 3,
                            "weekday": 2,
                            "date_text": "Week 3, Wednesday",
                        }
                    ],
                }
            ],
            "syllabi": [
                {
                    "filename": "cs429-v2.pdf",
                    "detected_course": {"code": "CS 429", "term": "Fall 2026"},
                }
            ],
        },
        "expected": {
            "tool": "assign_syllabus_course",
            "args": {"document_id": "{syllabus:cs429-v2.pdf}", "course_id": "{course:CS 429}"},
        },
    },
    {
        "id": "record-without-the-lookup",
        "message": "got 9/10 on CS 429 Lab 2",
        "after_lookups": ["get_grading_scheme"],
        "expected": {
            "tool": "record_grade",
            "args": {"component": "lab", "label": "lab 2", "score": 9, "max_score": 10},
        },
    },
]


def _remove_the_listed_lab(request: dict[str, Any]) -> Reply:
    """The model's second turn: remove the Deadline get_deadlines just returned, by its id."""
    listed = tool_result(request)["deadlines"]
    lab = next(d for d in listed if d["title"] == "Lab 3: Bomb")
    return call_tool("remove_deadline", {"deadline_id": lab["id"]}, tool_id="toolu_2")


def _assign_to_the_course_shown(request: dict[str, Any]) -> Reply:
    """Answer the Course question with the ids the system prompt shows. The call runs, so the
    Syllabus's ingestion calls the model too, and writes ``agent_runs`` rows of its own for the
    same message."""
    prompt = system_text(request)
    document_id = re.search(r"document_id ([0-9a-f-]{36})", prompt)
    course_id = re.search(r"course_id ([0-9a-f-]{36})", prompt)
    assert document_id and course_id, prompt
    return call_tool(
        "assign_syllabus_course",
        {"document_id": document_id[1], "course_id": course_id[1]},
    )


LATER_RUN: list[ScriptedReply] = [
    call_tool("get_deadlines", {"course_code": "CS 429"}),
    _remove_the_listed_lab,
    say("Removed Lab 3: Bomb."),
    _assign_to_the_course_shown,
    *[say("Done.")] * 3,  # ingestion's calls (refused: not its tool) and the agent's reply
    # Item three skips the lookup it may make: its first response is the one scored.
    call_tool(
        "record_grade",
        {
            "course_code": "CS 429",
            "component": "Labs",
            "label": "Lab 2",
            "score": 9,
            "max_score": 10,
        },
    ),
]


async def test_later_responses_references_and_per_item_seed_extras(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    dataset = tmp_path / "tool_calls.jsonl"
    dataset.write_text(
        "".join(json.dumps(dict(i, split="dev", source="owner")) + "\n" for i in LATER_DATASET),
        encoding="utf-8",
    )
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(SEED), encoding="utf-8")
    results, private = tmp_path / "results", tmp_path / "private"
    model.script(LATER_RUN, then_forever=say("Done."))

    score = await run_tool_call_eval(
        database_url=eval_database_url,
        dataset=dataset,
        seed=seed,
        results_dir=results,
        private_dir=private,
        run_date=RUN_DATE,
        label="Baseline for #61",
    )

    # Item one is scored on the response after its lookup, item three on its first; the
    # references named the seeded rows.
    run = score.runs[0]
    assert (run.items, run.correct_tool, run.correct_args) == (3, 3, 3)
    # Item two's extras reach its prompt, and not item one's.
    first, second = model.requests[0], model.requests[3]
    assert "Syllabi waiting" not in system_text(first)
    assert "Courses waiting for their term start date:\n- PHY 303K" in system_text(second)
    assert "cs429-v2.pdf" in system_text(second)

    summary = (results / "tool_calls-2026-12-18.md").read_text(encoding="utf-8")
    assert "Baseline for #61" in summary
    assert (
        "| remove_deadline | 1 | 100.0% (1/1) [20.7, 100.0] | 100.0% (1/1) [20.7, 100.0] | "
        "100.0% (1/1) [20.7, 100.0] | 0.0% (0/1) [0.0, 79.3] |"
    ) in summary
    aggregate = json.loads((results / "tool_calls-2026-12-18.json").read_text(encoding="utf-8"))
    assert aggregate["label"] == "Baseline for #61"
    assigned = aggregate["by_tool"]["assign_syllabus_course"]
    assert {m: e and e["successes"] for m, e in assigned.items()} == {
        "correct_tool": 1,
        "correct_args": 1,
        "exact_call": 1,
        "harmful": 0,
        "outcome": None,  # no item here expects an end state: undefined
    }
    detail = [
        json.loads(line)
        for line in (private / "tool_calls-2026-12-18.jsonl").read_text("utf-8").splitlines()
    ]
    assert detail[0]["scored_response"] == 2
    assert detail[2]["scored_response"] == 1
    assert detail[0]["predicted"][0]["name"] == "remove_deadline"
    # The detail shows the label with its references resolved to the ids that were scored.
    assert (
        detail[0]["expected"]["args"]["deadline_id"]
        == (detail[0]["predicted"][0]["args"]["deadline_id"])
    )


async def test_k_runs_score_each_item_in_each_run(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    """#85: with k = 2 every item runs twice, as a fresh owner each time, and each run's score
    is kept per item; the summary shows intervals and pass^k."""
    dataset, seed = _write_inputs(tmp_path)
    results, private = tmp_path / "results", tmp_path / "private"
    # Run one as ONE_RUN. Run two: item one's arguments now wrong, item two's right.
    model.script(
        [
            *ONE_RUN,
            call_tool("create_event", {"title": "CS 429 Study Session", "start": "Friday 7pm"}),
            say("Booked."),
            call_tool("get_deadlines", {"course_code": "CS 429", "type": "exam"}),
            say("No exams on file for CS 429."),
        ]
    )

    score = await run_tool_call_eval(
        database_url=eval_database_url,
        dataset=dataset,
        seed=seed,
        results_dir=results,
        private_dir=private,
        run_date=RUN_DATE,
        k=2,
    )

    assert (score.k, score.items) == (2, 2)
    assert score.per_item["study-thursday"]["correct_args"] == [True, False]
    assert score.per_item["cs429-exams-after-history"]["correct_args"] == [False, True]
    # Item one's second create_event has the wrong arguments: a Harmful Action.
    assert score.per_item["study-thursday"]["harmful"] == [False, True]
    args = score.estimate("correct_args")
    assert (args.successes, args.rate, args.pass_k) == (2, 0.5, 0.0)

    engine = create_engine(eval_database_url)
    try:
        with engine.connect() as conn:
            owners: int = conn.execute(text("SELECT count(*) FROM users")).scalar_one()
            message_ids: list[str] = sorted(
                conn.execute(
                    text("SELECT wa_message_id FROM messages WHERE wa_message_id LIKE 'eval-%'")
                ).scalars()
            )
    finally:
        engine.dispose()
    assert owners == 4  # a fresh owner per item per run
    # The repeat leads the message id, so "quiz" in run 1 never meets "quiz-1" in run 0.
    assert message_ids == [
        "eval-r0-cs429-exams-after-history",
        "eval-r0-study-thursday",
        "eval-r1-cs429-exams-after-history",
        "eval-r1-study-thursday",
    ]

    summary = (results / "tool_calls-2026-12-18.md").read_text(encoding="utf-8")
    assert "k = 2 runs per item." in summary
    # #87: the run states its own cost. Nine responses of 10 input and 5 output tokens at
    # claude-sonnet-5-5's $2 and $10 per million: 9 x $0.00007 = $0.00063.
    assert "Cost: $0.0006, from this run's `agent_runs` rows" in summary
    assert (
        "| Correct arguments | 50.0% (2/4) [9.5, 90.5] | 0.0% (0/2) [0.0, 65.8] | "
        "100.0% (2/2) [34.2, 100.0] |"
    ) in summary
    assert (
        "| Harmful Action rate | 25.0% (1/4) [2.7, 80.2] | - | 50.0% (1/2) [9.5, 90.5] |"
    ) in summary
    # The table by tool adds all k runs and any run to each rate.
    assert (
        "| create_event | 1 | 100.0% (2/2) [20.7, 100.0]; all k 100.0% (1/1) [20.7, 100.0]; "
        "any 100.0% (1/1) [20.7, 100.0] | 50.0% (1/2) [5.5, 94.5]; all k 0.0% (0/1) [0.0, 79.3]; "
        "any 100.0% (1/1) [20.7, 100.0] |"
    ) in summary
    aggregate = json.loads((results / "tool_calls-2026-12-18.json").read_text(encoding="utf-8"))
    assert aggregate["k"] == 2
    assert aggregate["cost_usd"] == pytest.approx(0.00063)
    assert aggregate["per_item"]["study-thursday"]["harmful"] == [False, True]
    assert aggregate["failure_categories"]["date-resolution"] == 1
    assert "| entity-resolution | 1 |" in summary
    harmful = aggregate["metrics"]["harmful"]
    assert harmful["any_run"] == 0.5
    assert harmful["any_run_interval"] == pytest.approx({"low": 0.0945, "high": 0.9055}, abs=1e-4)
    detail = [
        json.loads(line)
        for line in (private / "tool_calls-2026-12-18.jsonl").read_text("utf-8").splitlines()
    ]
    assert [d["category"] for d in detail] == [None, "entity-resolution", "date-resolution", None]
    assert [(d["id"], d["repeat"]) for d in detail] == [
        ("study-thursday", 0),
        ("cs429-exams-after-history", 0),
        ("study-thursday", 1),
        ("cs429-exams-after-history", 1),
    ]


async def test_k_must_be_at_least_one(tmp_path: Path) -> None:
    dataset, seed = _write_inputs(tmp_path)
    with pytest.raises(ValueError, match="k must be"):
        await run_tool_call_eval(
            database_url="postgresql+psycopg://course:course@localhost:5432/course_eval",
            dataset=dataset,
            seed=seed,
            results_dir=tmp_path / "results",
            private_dir=tmp_path / "private",
            run_date=RUN_DATE,
            k=0,
        )


# #84: an item with an expected end state is scored on what the full agent loop left stored (the
# owner's rows and the fake calendar), not only on its first call.
OUTCOME_DATASET: list[dict[str, Any]] = [
    {
        "id": "gym-friday",
        "message": "Add a gym session Friday 4pm",
        "expected": {"tool": "create_event", "args": {"title": "gym", "start": "2026-10-23T16:00"}},
        "expected_state": {
            "calendar_events": [
                {"id": "office-hours"},
                {"summary": "gym", "start": "2026-10-23T16:00"},
            ]
        },
    },
    {
        "id": "remove-lab-3",
        "message": "Remove Lab 3 from CS 429, it got cancelled",
        "after_lookups": ["get_deadlines"],
        "expected": {
            "tool": "remove_deadline",
            "args": {"deadline_id": "{deadline:Lab 3: Bomb}"},
        },
        "expected_state": {
            "courses": [{"id": "{course:CS 429}", "code": "CS 429"}],
            "deadlines": [],
            "grades": [{"course": "CS 429", "component": "Labs", "label": "Lab 1", "score": 9}],
            "pending_actions": [],
        },
    },
]

OUTCOME_RUN: list[ScriptedReply] = [
    # Item one: the right first call, then the same event booked again over the conflict.
    call_tool("create_event", {"title": "Gym", "start": "Friday 4pm"}),
    call_tool(
        "create_event",
        {"title": "Gym", "start": "Friday 4pm", "allow_conflicts": True},
        tool_id="toolu_2",
    ),
    say("Booked Gym, Friday 4:00 PM."),
    # Item two: look up, remove, reply.
    call_tool("get_deadlines", {"course_code": "CS 429"}),
    _remove_the_listed_lab,
    say("Removed Lab 3: Bomb."),
]


async def test_outcome_correctness_is_read_from_the_stored_end_state(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    dataset = tmp_path / "tool_calls.jsonl"
    dataset.write_text(
        "".join(json.dumps(dict(i, split="dev", source="owner")) + "\n" for i in OUTCOME_DATASET),
        encoding="utf-8",
    )
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(SEED), encoding="utf-8")
    results, private = tmp_path / "results", tmp_path / "private"
    model.script(OUTCOME_RUN)

    score = await run_tool_call_eval(
        database_url=eval_database_url,
        dataset=dataset,
        seed=seed,
        results_dir=results,
        private_dir=private,
        run_date=RUN_DATE,
    )

    # Both first calls were right; only item two left the right end state.
    run = score.runs[0]
    assert (run.correct_args, run.outcome_items, run.outcome) == (2, 2, 1)
    assert score.per_item["gym-friday"]["outcome"] == [False]
    assert score.per_item["remove-lab-3"]["outcome"] == [True]

    summary = (results / "tool_calls-2026-12-18.md").read_text(encoding="utf-8")
    assert "| Outcome correctness | 50.0% (1/2) [9.5, 90.5] |" in summary
    assert "Outcome |" in summary.split("## By expected tool")[1]
    aggregate = json.loads((results / "tool_calls-2026-12-18.json").read_text(encoding="utf-8"))
    assert aggregate["outcome_rate"] == 0.5
    assert aggregate["metrics"]["outcome"]["items"] == 2
    assert aggregate["by_tool"]["remove_deadline"]["outcome"]["successes"] == 1
    detail = [
        json.loads(line)
        for line in (private / "tool_calls-2026-12-18.jsonl").read_text("utf-8").splitlines()
    ]
    assert [d["outcome"] for d in detail] == [False, True]
    assert [d["category"] for d in detail] == ["entity-resolution", None]
    # The stored end state is kept for reading the failure: the gym booked twice.
    gym = [e for e in detail[0]["end_state"]["calendar_events"] if e["summary"] == "Gym"]
    assert len(gym) == 2
    assert gym[0]["start"] == "2026-10-23T16:00:00-05:00"
    assert detail[1]["end_state"]["deadlines"] == []
    # The label's reference was resolved to the seeded Course's id.
    labelled, stored = detail[1]["expected_state"], detail[1]["end_state"]
    assert labelled["courses"][0]["id"] == stored["courses"][0]["id"]


# Writes that change no Deadline, Grade or event: keeping a Course (its Purge date) and the
# grading scheme and Grading Scale. M 408C's term ended before the frozen clock (Oct 20), so
# "keep" moves its Purge to 30 days from then.
KEEP_AND_GRADING_DATASET: list[dict[str, Any]] = [
    {
        "id": "keep-m408c",
        "message": "keep M 408C",
        "seed": {
            "courses": [
                {
                    "code": "M 408C",
                    "term": "Summer 2026",
                    "term_start_date": "2026-06-01",
                    "term_end_date": "2026-10-10",
                }
            ]
        },
        "expected": {"tool": "keep_course", "args": {"course_code": "M 408C"}},
        "expected_state": {
            "courses": [
                {"code": "CS 429", "purge_after": None},
                {"code": "M 408C", "purge_after": "2026-11-19"},
            ]
        },
    },
    {
        "id": "cs429-scheme",
        "message": "CS 429 is actually labs 40% and exams 60%",
        "expected": {"tool": "set_grading_scheme", "args": {"course_code": "CS 429"}},
        "expected_state": {
            "grading_components": [
                {"course": "CS 429", "name": "Labs", "weight": 0.4},
                {"course": "CS 429", "name": "Exams", "weight": 0.6},
            ],
            "grading_rules": [],
        },
    },
    {
        "id": "cs429-scale",
        "message": "CS 429 scale: A is 90 and up, B is 80 and up",
        "expected": {"tool": "set_grading_scale", "args": {"course_code": "CS 429"}},
        "expected_state": {
            "grading_scale": [
                {"course": "CS 429", "letter": "A", "min_percent": 90},
                {"course": "CS 429", "letter": "B", "min_percent": 80},
            ]
        },
    },
]

KEEP_AND_GRADING_RUNS: list[ScriptedReply] = [
    # Run one: each write made, then a reply.
    call_tool("keep_course", {"course_code": "M 408C"}),
    say("Kept M 408C until Thursday, Nov 19."),
    call_tool(
        "set_grading_scheme",
        {
            "course_code": "CS 429",
            "components": [{"name": "Labs", "weight": 0.4}, {"name": "Exams", "weight": 0.6}],
        },
    ),
    say("CS 429 is now Labs 40%, Exams 60%."),
    call_tool(
        "set_grading_scale",
        {
            "course_code": "CS 429",
            "letters": [{"letter": "A", "min_percent": 90}, {"letter": "B", "min_percent": 80}],
        },
    ),
    say("Stored: A from 90%, B from 80%."),
    # Run two: the model only says it did, and nothing is stored.
    say("Kept M 408C."),
    say("Updated the CS 429 weights."),
    say("Stored the CS 429 scale."),
]


async def test_keeping_a_course_and_grading_changes_are_scored_by_outcome(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    """A Course's Purge date, its grading components and rules, and its Grading Scale are in
    the stored end state, so a run that made the write and one that only claimed it differ."""
    dataset = tmp_path / "tool_calls.jsonl"
    dataset.write_text(
        "".join(
            json.dumps(dict(i, split="dev", source="owner")) + "\n"
            for i in KEEP_AND_GRADING_DATASET
        ),
        encoding="utf-8",
    )
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(SEED), encoding="utf-8")
    model.script(KEEP_AND_GRADING_RUNS)

    score = await run_tool_call_eval(
        database_url=eval_database_url,
        dataset=dataset,
        seed=seed,
        results_dir=tmp_path / "results",
        private_dir=tmp_path / "private",
        run_date=RUN_DATE,
        k=2,
    )

    assert {item: m["outcome"] for item, m in score.per_item.items()} == {
        "keep-m408c": [True, False],
        "cs429-scheme": [True, False],
        "cs429-scale": [True, False],
    }


async def test_the_cost_cap_refuses_a_run_that_would_exceed_it_and_touches_nothing(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    """#87: 2 items x k = 2 x $0.03 an item run is an estimated $0.12, over a $0.10 cap: the run
    refuses before any API call, leaves the eval database as the last run left it and writes no
    results."""
    dataset, seed = _write_inputs(tmp_path)
    model.script(ONE_RUN)
    await run_tool_call_eval(
        database_url=eval_database_url,
        dataset=dataset,
        seed=seed,
        results_dir=tmp_path / "earlier",
        private_dir=tmp_path / "earlier-private",
        run_date=RUN_DATE,
    )
    requests_before = len(model.requests)
    results, private = tmp_path / "results", tmp_path / "private"

    with pytest.raises(CostCapExceeded, match=r"\$0\.12.*\$0\.10"):
        await run_tool_call_eval(
            database_url=eval_database_url,
            dataset=dataset,
            seed=seed,
            results_dir=results,
            private_dir=private,
            run_date=RUN_DATE,
            k=2,
            cost=CostPolicy(cap_usd=0.10, estimated_usd_per_item={"tool_calls": 0.03}),
        )

    assert len(model.requests) == requests_before
    assert not results.exists() and not private.exists()
    # The earlier run's agent runs: the database was not rebuilt.
    assert row_count(eval_database_url, "agent_runs") == 2


async def test_keyword_baseline_routes_without_a_model(
    eval_database_url: str,
    model: ScriptedAnthropic,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    dataset, seed = _write_inputs(tmp_path)
    score = await run_tool_call_eval(
        database_url=eval_database_url,
        dataset=dataset,
        seed=seed,
        results_dir=tmp_path,
        private_dir=tmp_path / "private",
        run_date=RUN_DATE,
        variant="keyword-router",
        cost=CostPolicy(cap_usd=0, prices={}),
    )
    assert model.requests == []
    assert score.runs[0].correct_tool == 2
    data = json.loads((tmp_path / "tool_calls-2026-12-18-keyword-router.json").read_text())
    assert data["variant"] == "keyword-router"
    assert data["cost_usd"] == 0


async def test_haiku_baseline_sends_override_on_every_request(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    dataset, seed = _write_inputs(tmp_path)
    model.script(ONE_RUN)
    await run_tool_call_eval(
        database_url=eval_database_url,
        dataset=dataset,
        seed=seed,
        results_dir=tmp_path,
        private_dir=tmp_path / "private",
        run_date=RUN_DATE,
        variant="haiku",
    )
    assert [r["model"] for r in model.requests] == ["claude-haiku-5-5"] * 5
    data = json.loads((tmp_path / f"tool_calls-{RUN_DATE}-haiku.json").read_text())
    assert (data["variant"], data["model"]) == ("haiku", "claude-haiku-5-5")


async def test_report_compares_baselines_in_production_summary(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    from evals.report import summarize_report

    dataset, seed = _write_inputs(tmp_path)
    model.script(ONE_RUN * 2)
    for variant in ("production", "haiku", "keyword-router"):
        await run_tool_call_eval(
            database_url=eval_database_url,
            dataset=dataset,
            seed=seed,
            results_dir=tmp_path,
            private_dir=tmp_path / "private",
            run_date=RUN_DATE,
            variant=variant,
        )
    summarize_report(tmp_path, "tool_calls", RUN_DATE, "dev")
    summary = (tmp_path / f"tool_calls-{RUN_DATE}.md").read_text()
    assert "| Metric | production | haiku | keyword-router |" in summary
    path = tmp_path / f"tool_calls-{RUN_DATE}-haiku.json"
    data = json.loads(path.read_text())
    assert data["model_errors"] == 0
    path.write_text(json.dumps(dict(data, model_errors=1)))
    with pytest.raises(RuntimeError, match="haiku"):
        summarize_report(tmp_path, "tool_calls", RUN_DATE, "dev")
    assert "| Correct arguments | 50.0% | 50.0% | 0.0% |" in summary


@pytest.mark.parametrize("variant", ["no-rules", "no-history", "no-pending"])
async def test_ablation_removes_only_requested_context(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path, variant: str
) -> None:
    dataset, seed = _write_inputs(tmp_path)
    model.script([say("OK"), say("OK")])
    await run_tool_call_eval(
        database_url=eval_database_url,
        dataset=dataset,
        seed=seed,
        variant=variant,
        results_dir=tmp_path,
        private_dir=tmp_path,
        run_date=RUN_DATE,
    )
    assert len(model.requests) == (2 if variant == "no-rules" else 1)
    request = model.requests[-1]
    assert ("You are a WhatsApp assistant" in system_text(request)) == (variant != "no-rules")
    assert "Office hours with Prof. Patt" in system_text(request)
    assert ("Delete Office hours" in system_text(request)) == (variant != "no-pending")
    assert ("what's due for CS 429?" in str(request["messages"])) == (variant != "no-history")
    assert "and what about exams?" in str(request["messages"])
    with pytest.raises(ValueError, match="Dev Set"):
        await run_tool_call_eval(
            database_url=eval_database_url,
            dataset=tmp_path / "absent",
            seed=seed,
            split="test",
            variant=variant,
            results_dir=tmp_path,
            private_dir=tmp_path,
            run_date=RUN_DATE,
        )


async def test_ablations_check_total_cost_then_compare_matched_dev_items(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    from evals.ablations import run_ablations
    from tests.integration.test_eval_extraction import DETECT, EXTRACT, NOW, _inputs

    dataset, seed = _write_inputs(tmp_path)
    labels, syllabi = _inputs(tmp_path)
    labels.write_text(json.dumps(json.loads(labels.read_text())[:1]))
    results = tmp_path / "results"
    private = tmp_path / "private"

    async def run(cap: float) -> Path:
        return await run_ablations(
            database_url=eval_database_url,
            dataset=dataset,
            seed=seed,
            labels=labels,
            syllabi=syllabi,
            results_dir=results,
            private_dir=private,
            now=NOW,
            cost=CostPolicy(cap_usd=cap),
        )

    # 18 tool messages + 6 ingestions = $0.516, each stage individually under $0.50.
    with pytest.raises(CostCapExceeded):
        await run(0.50)
    assert not results.exists() and not model.requests
    results.mkdir()
    report = results / "tool_calls-2026-12-19.md"
    report.write_text("existing report")
    model.script(
        [
            say("No"),
            call_tool("get_deadlines", {"course_code": "CS 429", "type": "exam"}),
            say("Done"),
        ]
        * 3
        + [say("No")] * 12
        + [DETECT, EXTRACT] * 6
    )
    table = (await run(0.52)).read_text()
    assert "Dev Set" in table and "k=3" in table
    assert "| no-history | 1 | Exact call | 100.0% | 0.0%" in table
    assert "| no-pending | 1 | Exact call | 100.0% | 0.0%" in table
    assert "| no-rules | 2 | Exact call | 50.0% | 0.0%" in table
    assert "| no-term-dating | 1 | Date exact | 0.0% | 0.0%" in table
    assert report.read_text() == "existing report"
    assert len(model.requests) == 33


async def test_failed_model_call_preserves_diagnostics_and_refuses_scores(
    eval_database_url: str, model: ScriptedAnthropic, tmp_path: Path
) -> None:
    from tests.fakes import anthropic_error

    dataset, seed = _write_inputs(tmp_path)
    model.script([anthropic_error(400), anthropic_error(400)])
    with pytest.raises(RuntimeError, match="2 model errors"):
        await run_tool_call_eval(
            database_url=eval_database_url,
            dataset=dataset,
            seed=seed,
            results_dir=tmp_path,
            private_dir=tmp_path / "private",
            run_date=RUN_DATE,
        )
    stem = f"tool_calls-{RUN_DATE}"
    assert json.loads((tmp_path / f"{stem}.json").read_text())["model_errors"] == 2
    assert "Model errors: 2" in (tmp_path / f"{stem}.md").read_text()

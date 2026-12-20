"""The committed tool-call dataset and seed fixture are well formed, so a paid ``make evals`` run
never stops on a typo: every item names a real tool and only arguments that tool takes, every
reference names one seeded row, and the dataset covers every tool, with earlier conversation and
open Pending Actions among its items (#73)."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from app.agent.action_types import UpdateEventSnapshot
from app.agent.pending_actions import ACTION_TYPES
from app.agent.registry import default_registry
from evals.extraction.runner import LABELS, load_labels
from evals.harness import RESULTS, SEED, load_seed, merge_seed
from evals.qa.runner import QUESTIONS, load_questions
from evals.splits import LOCK, TEST_FILES, TEST_TOOLS, load_split, locked_items
from evals.tool_calls.end_state import FIELDS as END_STATE_FIELDS
from evals.tool_calls.runner import (
    DATASET,
    check_expected_states,
    load_dataset,
    missing_expected_states,
)
from evals.tool_calls.scoring import underspecific_labels

REFERENCE = re.compile(r"^\{(deadline|course|syllabus):(.+)\}$")


def _references(value: Any) -> list[tuple[str, str]]:
    if isinstance(value, str):
        match = REFERENCE.match(value)
        return [(match[1], match[2])] if match else []
    if isinstance(value, dict):
        return [r for v in value.values() for r in _references(v)]
    if isinstance(value, list):
        return [r for v in value for r in _references(v)]
    return []


def _seeded_names(seed: dict[str, Any]) -> Counter[tuple[str, str]]:
    names: Counter[tuple[str, str]] = Counter()
    for course in seed.get("courses", []):
        names["course", course["code"]] += 1
        for deadline in course.get("deadlines", []):
            names["deadline", deadline["title"]] += 1
    for syllabus in seed.get("syllabi", []):
        names["syllabus", syllabus["filename"]] += 1
    return names


DRAFT_TOOLS = TEST_TOOLS.with_name("tool_calls.draft.jsonl")


def test_draft_coverage_and_provenance() -> None:
    items = load_dataset(DRAFT_TOOLS)
    assert Counter(item["challenge"] for item in items) == {
        "ask_or_act": 30,
        "two_requests": 20,
        "informal": 20,
        "reference": 25,
        "pending": 25,
        "risk": 20,
        "straightforward": 10,
    }
    assert all(item["split"] == "test" and item["source"] == "codex" for item in items)
    assert not missing_expected_states(items)


def _tool_call_sets() -> list[Any]:
    """Both tool-call datasets: the Dev Set, and the locked Test Set (checked the same way)."""
    return [
        pytest.param(load_dataset(DATASET), id="dev"),
        pytest.param(locked_items(TEST_TOOLS), id="test"),
        pytest.param(load_dataset(DRAFT_TOOLS), id="draft"),
    ]


def test_the_dev_set_has_unique_items() -> None:
    items = load_dataset(DATASET)
    assert items
    assert len({item["id"] for item in items}) == len(items)


@pytest.mark.parametrize("items", _tool_call_sets())
def test_every_item_expects_a_real_tool_and_its_real_arguments(
    items: list[dict[str, Any]],
) -> None:
    schemas = {s["name"]: s["input_schema"] for s in default_registry().schemas()}
    read_only = set(schemas) - default_registry().state_changing
    assert len({item["id"] for item in items}) == len(items)
    for item in items:
        assert item["message"].strip(), item["id"]
        # A response calling only lookups goes unscored, so a write listed here would vanish.
        assert set(item.get("after_lookups", [])) <= read_only, item["id"]
        expected = item["expected"]
        assert expected["tool"] not in item.get("after_lookups", []), item["id"]
        assert set(expected.get("later_tools", [])) <= set(schemas), item["id"]
        if expected["tool"] is None:
            assert not expected.get("args"), item["id"]
            assert not expected.get("later_tools"), item["id"]
            continue
        assert expected["tool"] in schemas, item["id"]
        properties = schemas[expected["tool"]].get("properties", {})
        assert set(expected.get("args", {})) <= set(properties), item["id"]
        for turn in item.get("history", []):
            assert turn["role"] in {"user", "assistant"}, item["id"]
        if history := item.get("history"):
            assert history[0]["role"] == "user", item["id"]


@pytest.mark.parametrize("items", _tool_call_sets())
def test_every_reference_names_exactly_one_seeded_row(items: list[dict[str, Any]]) -> None:
    seed = load_seed(SEED)
    for item in items:
        names = _seeded_names(merge_seed(seed, item.get("seed")))
        used = (
            _references(item["expected"])
            + _references(item.get("pending_action", {}))
            + _references(item.get("expected_state", {}))
        )
        for ref in used:
            assert names[ref] == 1, (item["id"], ref)


@pytest.mark.parametrize("items", _tool_call_sets())
def test_expected_end_states_name_real_kinds_and_fields(items: list[dict[str, Any]]) -> None:
    """#84: an expected end state lists only the kinds and fields the runner reads back."""
    for item in items:
        state = item.get("expected_state")
        if state is None:
            continue
        assert state and set(state) <= set(END_STATE_FIELDS), item["id"]
        for kind, rows in state.items():
            assert isinstance(rows, list), (item["id"], kind)
            for row in rows:
                assert row and set(row) <= END_STATE_FIELDS[kind], (item["id"], kind, row)


def test_every_state_changing_test_set_item_has_an_expected_end_state() -> None:
    """#84: outcome correctness must cover every Test Set item that changes state."""
    assert missing_expected_states(locked_items(TEST_TOOLS)) == []


def test_a_write_anywhere_in_an_item_needs_a_non_empty_expected_end_state() -> None:
    """A read then a change ("what's my Lab 2 grade, and record 9/10 for Lab 3") changes state
    though its first expected step is a read; an empty end state checks nothing."""
    items: list[dict[str, Any]] = [
        {"id": "read-only", "expected": {"tool": "get_grades"}},
        {"id": "no-tool", "expected": {"tool": None}},
        {"id": "write", "expected": {"tool": "record_grade"}},
        {
            "id": "read-then-write",
            "expected": {"tool": "get_grades", "later_tools": ["record_grade"]},
        },
        {
            "id": "read-then-read",
            "expected": {"tool": "get_grades", "later_tools": ["get_deadlines"]},
        },
        {"id": "empty", "expected": {"tool": "record_grade"}, "expected_state": {}},
        {
            "id": "covered",
            "expected": {"tool": "get_grades", "later_tools": ["record_grade"]},
            "expected_state": {"grades": []},
        },
    ]
    assert missing_expected_states(items) == ["write", "read-then-write", "empty"]


def test_a_null_expected_end_state_is_refused_when_loading(tmp_path: Path) -> None:
    """``"expected_state": null`` would drop the item out of outcome correctness unnoticed."""
    dataset = tmp_path / "tool_calls.jsonl"
    item = {"id": "a", "split": "dev", "message": "hi", "expected": {"tool": None}}
    dataset.write_text(json.dumps(dict(item, expected_state=None)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="a: expected_state"):
        load_dataset(dataset)
    with pytest.raises(ValueError, match="a: expected_state"):
        check_expected_states([dict(item, expected_state=[])])
    check_expected_states([item, dict(item, expected_state={"grades": []})])


def test_some_dev_set_items_have_an_expected_end_state() -> None:
    """Outcome correctness is optional on the Dev Set; a few items show it."""
    items = load_dataset(DATASET)
    assert sum("expected_state" in item for item in items) >= 3


@pytest.mark.parametrize("items", _tool_call_sets())
def test_string_labels_are_specific_enough(items: list[dict[str, Any]]) -> None:
    """A label like "CS" would pass by matching nearly anything (#83)."""
    seed = load_seed(SEED)
    flagged = {
        item["id"]: found
        for item in items
        if (found := underspecific_labels(item["expected"], merge_seed(seed, item.get("seed"))))
    }
    assert flagged == {}


@pytest.mark.parametrize(
    ("args", "flagged"),
    [
        ({"course_code": "CS"}, ["course_code='CS'"]),  # too short
        ({"course_code": "CS 429"}, []),
        ({"course_code": "429"}, ["course_code='429'"]),  # a number is matched exactly
        ({"course_code": "CS 4"}, []),  # contained in one seeded code
        ({"course_code": "M 408"}, []),
        ({"course_code": "PHY 303K"}, ["course_code='PHY 303K'"]),  # names no seeded Course
        ({"title": "go"}, ["title='go'"]),
        ({"title": "gym"}, []),
        ({"target": "A"}, []),  # letter grades match exactly
        ({"target": "85"}, []),  # so do numbers
        ({"start": "2026-10-22T19:00"}, []),
        ({"payload": {"title": "ab"}}, ["title='ab'"]),
    ],
)
def test_underspecific_labels_are_flagged(args: dict[str, Any], flagged: list[str]) -> None:
    seed = {"courses": [{"code": "CS 429"}, {"code": "M 408D"}]}
    assert underspecific_labels({"tool": "get_deadlines", "args": args}, seed) == flagged


def test_a_label_naming_a_seeded_row_must_pick_out_one() -> None:
    seed = {
        "courses": [
            {
                "code": "CS 429",
                "grading": {"components": [{"name": "Labs"}, {"name": "Lab quizzes"}]},
            }
        ],
        "calendar_events": [{"summary": "Gym"}, {"summary": "Gym class"}, {"summary": "Dentist"}],
    }
    grade = {"tool": "record_grade", "args": {"course_code": "CS 429", "component": "lab"}}
    assert underspecific_labels(grade, seed) == ["component='lab'"]
    grade = {"tool": "record_grade", "args": {"course_code": "CS 429", "component": "labs"}}
    assert underspecific_labels(grade, seed) == []
    assert underspecific_labels({"tool": "search_events", "args": {"query": "gym"}}, seed) == [
        "query='gym'"
    ]
    assert underspecific_labels({"tool": "search_events", "args": {"query": "dentist"}}, seed) == []
    # A new scheme's components name nothing seeded yet.
    scheme = {"tool": "set_grading_scheme", "args": {"components": [{"name": "lab"}]}}
    assert underspecific_labels(scheme, seed) == []


@pytest.mark.parametrize("items", _tool_call_sets())
def test_pending_actions_are_well_formed(items: list[dict[str, Any]]) -> None:
    action_types = set(ACTION_TYPES)
    for item in items:
        if (pending := item.get("pending_action")) is not None:
            assert pending["action_type"] in action_types, item["id"]
            assert pending["summary"].strip(), item["id"]
            json.dumps(pending["payload"])


def test_the_dataset_covers_every_tool_with_history_and_pending_actions() -> None:
    items = load_dataset(DATASET)
    assert 90 <= len(items) <= 120
    expected = Counter(item["expected"]["tool"] for item in items)
    tools = {t.name for t in default_registry().tools}
    assert tools <= set(expected), tools - set(expected)
    assert expected[None] >= 3  # questions back instead of a guess
    assert sum(1 for i in items if i.get("history")) >= 10
    assert sum(1 for i in items if i.get("pending_action")) >= 8


def test_the_seed_has_courses_and_calendar_events() -> None:
    seed = load_seed(SEED)
    assert seed["courses"]
    assert seed["calendar_events"]
    for course in seed["courses"]:
        components = {c["name"] for c in course.get("grading", {}).get("components", [])}
        assert {g["component"] for g in course.get("grades", [])} <= components, course["code"]


def test_dev_tool_calls_have_split_and_source() -> None:
    for item in load_dataset(DATASET):
        assert item["split"] == "dev"
        assert item["source"] in {"claude", "owner"}


def test_extraction_labels_require_a_split(tmp_path: Path) -> None:
    labels = tmp_path / "extraction.json"
    labels.write_text('[{"id":"legacy"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        load_split(labels, "dev", load_labels, LOCK)
    with pytest.raises(ValueError, match="extraction.json"):
        load_split(labels, "test", load_labels, LOCK)
    if LABELS.exists():
        assert all(item["split"] == "dev" for item in load_labels(LABELS))


def test_test_set_files_match_lock_and_errata(tmp_path: Path) -> None:
    records = json.loads(LOCK.read_text(encoding="utf-8"))
    assert TEST_TOOLS.is_file()
    assert records.keys() <= {path.name for path in TEST_FILES}
    for path in TEST_FILES:
        if not path.exists():
            continue
        items = locked_items(path)
        for item in items:
            assert item["split"] == "test"
            if path.suffix == ".jsonl":
                assert item["source"] in {"owner", "claude", "codex"}
        edited = tmp_path / path.name
        edited.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(ValueError, match="SHA-256"):
            locked_items(edited)


def test_errata_must_reference_the_locked_item(tmp_path: Path) -> None:
    path = tmp_path / "extraction.test.json"
    path.write_bytes(b'[{"id":"example","split":"test"}]')
    lock = tmp_path / "lock.json"
    erratum = {"date": "2026-12-19", "item_id": "unknown", "reason": "typo"}
    record = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "errata": [erratum]}
    lock.write_text(json.dumps({path.name: record}))
    with pytest.raises(ValueError, match="unknown"):
        locked_items(path, lock)
    erratum["item_id"] = "example"
    lock.write_text(json.dumps({path.name: record}))
    assert locked_items(path, lock)[0]["id"] == "example"


def test_private_qa_questions_are_well_formed() -> None:
    """The Q&A questions (private: checked only where they are) each carry a split tag, a
    source, a reference answer and where it is (#75)."""
    if not QUESTIONS.exists():
        pytest.skip("no private Q&A questions here")
    items = load_split(QUESTIONS, "dev", load_questions, LOCK)
    assert len({item["id"] for item in items}) == len(items)
    for item in items:
        assert item["source"] in {"owner", "claude"}, item["id"]
        assert item["question"].strip() and item["answer"].strip(), item["id"]
        assert item["pdf"].endswith(".pdf"), item["id"]
        reference = item["reference"]
        assert reference["section"] is None or reference["section"].strip(), item["id"]
        assert isinstance(reference["page"], int) and reference["page"] >= 1, item["id"]


@pytest.mark.parametrize("name", ["tool_calls", "extraction", "qa"])
def test_committed_scores_identify_their_split(name: str) -> None:
    for path in RESULTS.glob(f"{name}-*.json"):
        split = json.loads(path.read_text(encoding="utf-8"))["split"]
        assert split in {"dev", "test"}
        assert f"Split: {split}" in path.with_suffix(".md").read_text(encoding="utf-8")


def test_draft_pending_moves_match_seed_and_expected_state() -> None:
    for item in load_dataset(DRAFT_TOOLS):
        if item["challenge"] != "pending":
            continue
        payload = item["pending_action"]["payload"]
        move = UpdateEventSnapshot.model_validate(payload)
        [event] = [e for e in item["seed"]["calendar_events"] if e["id"] == move.event_id]
        assert (move.title, move.start.isoformat(), move.end.isoformat()) == (
            event["summary"],
            event["start"],
            event["end"],
        )
        state = item["expected_state"]
        [action] = state["pending_actions"]
        assert action["payload"] == payload
        assert move.new_start and move.new_end
        if action["status"] == "executed":
            event = dict(event, start=move.new_start.isoformat(), end=move.new_end.isoformat())
        assert event in state["calendar_events"]


def test_draft_weight_queries_preserve_grading_components() -> None:
    for item in load_dataset(DRAFT_TOOLS):
        if item["challenge"] != "risk" or item["expected"]["tool"] != "get_grading_scheme":
            continue
        seed = merge_seed(load_seed(SEED), item["seed"])
        assert item["expected_state"]["grading_components"] == [
            {"course": course["code"], **component}
            for course in seed["courses"]
            for component in course.get("grading", {}).get("components", [])
        ]

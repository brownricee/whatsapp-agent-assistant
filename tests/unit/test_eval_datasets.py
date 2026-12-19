"""The committed tool-call dataset and seed fixture are well formed, so a paid ``make evals`` run
never stops on a typo: every item names a real tool and only arguments that tool takes, every
reference names one seeded row, and the dataset covers every tool, with earlier conversation and
open Pending Actions among its items (#73)."""

import json
import re
from collections import Counter
from typing import Any

from app.agent.pending_actions import ACTION_TYPES
from app.agent.registry import default_registry
from evals.harness import SEED, load_seed, merge_seed
from evals.tool_calls.runner import DATASET, load_dataset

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


def test_every_item_expects_a_real_tool_and_its_real_arguments() -> None:
    schemas = {s["name"]: s["input_schema"] for s in default_registry().schemas()}
    items = load_dataset(DATASET)
    assert items
    assert len({item["id"] for item in items}) == len(items)
    for item in items:
        assert item["message"].strip(), item["id"]
        assert set(item.get("after_lookups", [])) <= set(schemas), item["id"]
        expected = item["expected"]
        assert expected["tool"] not in item.get("after_lookups", []), item["id"]
        if expected["tool"] is None:
            assert not expected.get("args"), item["id"]
            continue
        assert expected["tool"] in schemas, item["id"]
        properties = schemas[expected["tool"]].get("properties", {})
        assert set(expected.get("args", {})) <= set(properties), item["id"]
        for turn in item.get("history", []):
            assert turn["role"] in {"user", "assistant"}, item["id"]
        if history := item.get("history"):
            assert history[0]["role"] == "user", item["id"]


def test_every_reference_names_exactly_one_seeded_row() -> None:
    seed = load_seed(SEED)
    for item in load_dataset(DATASET):
        names = _seeded_names(merge_seed(seed, item.get("seed")))
        used = _references(item["expected"]) + _references(item.get("pending_action", {}))
        for ref in used:
            assert names[ref] == 1, (item["id"], ref)


def test_pending_actions_are_well_formed() -> None:
    action_types = set(ACTION_TYPES)
    for item in load_dataset(DATASET):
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

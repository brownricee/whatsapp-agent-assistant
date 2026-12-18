"""The committed tool-call dataset and seed fixture are well formed, so a paid ``make evals`` run
never stops on a typo: every item names a real tool and only arguments that tool takes."""

from app.agent.registry import default_registry
from evals.harness import SEED, load_seed
from evals.tool_calls.runner import DATASET, load_dataset


def test_every_item_expects_a_real_tool_and_its_real_arguments() -> None:
    schemas = {s["name"]: s["input_schema"] for s in default_registry().schemas()}
    items = load_dataset(DATASET)
    assert items
    assert len({item["id"] for item in items}) == len(items)
    for item in items:
        assert item["message"].strip(), item["id"]
        expected = item["expected"]
        if expected["tool"] is None:
            assert not expected.get("args"), item["id"]
            continue
        assert expected["tool"] in schemas, item["id"]
        properties = schemas[expected["tool"]].get("properties", {})
        assert set(expected.get("args", {})) <= set(properties), item["id"]
        for turn in item.get("history", []):
            assert turn["role"] in {"user", "assistant"}, item["id"]


def test_the_seed_has_courses_and_calendar_events() -> None:
    seed = load_seed(SEED)
    assert seed["courses"]
    assert seed["calendar_events"]
    for course in seed["courses"]:
        components = {c["name"] for c in course.get("grading", {}).get("components", [])}
        assert {g["component"] for g in course.get("grades", [])} <= components, course["code"]

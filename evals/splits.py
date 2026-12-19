"""Verify the exact Test Set bytes before running any item."""

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

from evals.harness import EVALS, PRIVATE_DATASETS

LOCK = EVALS / "datasets" / "test_set.lock.json"
TEST_TOOLS = LOCK.parent / "tool_calls.test.jsonl"
TEST_LABELS = PRIVATE_DATASETS / "extraction.test.json"
TEST_FILES = (TEST_TOOLS, TEST_LABELS)


def locked_items(path: Path, lock: Path = LOCK) -> list[dict[str, Any]]:
    record = json.loads(lock.read_text(encoding="utf-8"))[path.name]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Test Set SHA-256 mismatch for {path.name}")
    items: list[dict[str, Any]] = (
        [json.loads(line) for line in data.splitlines() if line.strip()]
        if path.suffix == ".jsonl"
        else json.loads(data)
    )
    ids = {item["id"] for item in items}
    for entry in record["errata"]:
        date.fromisoformat(entry["date"])
        if entry["item_id"] not in ids or not entry["reason"].strip():
            raise ValueError(f"Invalid erratum for {entry['item_id']}")
    return items


def check_split(items: list[dict[str, Any]], split: str) -> None:
    if split not in ("dev", "test") or any(item["split"] != split for item in items):
        raise ValueError(f"Dataset does not match requested split: {split}")


def result_stem(name: str, day: date, split: str) -> str:
    suffix = "-test" if split == "test" else ""
    return f"{name}-{day.isoformat()}{suffix}"

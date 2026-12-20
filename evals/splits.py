"""Verify the exact Test Set bytes before running any item."""

import hashlib
import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Literal

from evals.harness import EVALS, PRIVATE_DATASETS

Split = Literal["dev", "test"]

LOCK = EVALS / "datasets" / "test_set.lock.json"
TEST_TOOLS = LOCK.parent / "tool_calls.test.jsonl"
TEST_LABELS = PRIVATE_DATASETS / "extraction.test.json"
TEST_FILES = (TEST_TOOLS, TEST_LABELS)


def _record(path: Path, lock: Path) -> dict[str, Any]:
    records = json.loads(lock.read_text(encoding="utf-8"))
    if path.name not in records:
        raise ValueError(f"No Test Set lock entry for {path.name}")
    record: dict[str, Any] = records[path.name]
    return record


def locked_digest(path: Path, lock: Path = LOCK) -> str:
    digest: str = _record(path, lock)["sha256"]
    return digest


def locked_items(path: Path, lock: Path = LOCK) -> list[dict[str, Any]]:
    record = _record(path, lock)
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


def dataset_path(override: Path | None, split: Split, dev: Path, test: Path) -> Path:
    return override or (test if split == "test" else dev)


def load_split(
    path: Path, split: Split, loader: Callable[[Path], list[dict[str, Any]]], lock: Path
) -> list[dict[str, Any]]:
    items = locked_items(path, lock) if split == "test" else loader(path)
    if split not in ("dev", "test") or any(item.get("split") != split for item in items):
        raise ValueError(f"Dataset does not match requested split: {split} in {path.name}")
    return items


class MissingPrivateData(FileNotFoundError):
    """A Test Set run's private labels or syllabus PDFs are not all there."""


def with_pdfs(
    path: Path,
    syllabi: Path,
    split: Split,
    loader: Callable[[Path], list[dict[str, Any]]],
    lock: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The items of ``path`` (its ``split``) whose ``pdf`` is in ``syllabi``, and the ids of those
    whose PDF is not; nothing when ``path`` does not exist (the private files are absent).

    The Test Set is all or nothing, since its numbers are published: ``MissingPrivateData``
    when ``path`` or any of its PDFs is missing, rather than a skip or a subset."""
    if not path.is_file():
        if split == "test":
            raise MissingPrivateData(f"Test Set labels not found at {path}")
        return [], []
    items = load_split(path, split, loader, lock)
    present = [item for item in items if (syllabi / item["pdf"]).is_file()]
    if split == "test" and len(present) < len(items):
        missing = ", ".join(str(item["pdf"]) for item in items if item not in present)
        raise MissingPrivateData(f"Test Set syllabus PDFs not found in {syllabi}: {missing}")
    return present, [str(item["id"]) for item in items if item not in present]


def result_stem(name: str, day: date, split: Split, variant: str = "production") -> str:
    suffix = "-test" if split == "test" else ""
    if variant != "production":
        suffix += f"-{variant}"
    return f"{name}-{day.isoformat()}{suffix}"

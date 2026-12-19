"""The ``make evals-report`` preflight (#87 review): the whole report, tool calls and extraction
at their report k, is estimated against the cost cap before either runner starts.

The preflight takes no database and builds no Anthropic client, so it touches nothing; the
scripted Anthropic fake confirms no request is made.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from evals.cost import CostCapExceeded, CostPolicy
from evals.report_preflight import report_estimate
from evals.splits import MissingPrivateData
from tests.fakes import ScriptedAnthropic

# The report's k: tool calls 5, extraction 3 (each runner's REPORT_K).
ESTIMATES = {"tool_calls": 0.01, "extraction": 0.1}


def _test_set(tmp_path: Path, *, items: int, syllabi: int) -> dict[str, Path]:
    """A locked Test Set of ``items`` tool-call items and ``syllabi`` labelled syllabi, every
    PDF present."""
    tools = tmp_path / "tool_calls.test.jsonl"
    tools.write_text(
        "".join(
            json.dumps({"id": f"item-{n}", "split": "test", "expected": {"tool": None}}) + "\n"
            for n in range(items)
        ),
        encoding="utf-8",
    )
    labels = tmp_path / "extraction.test.json"
    labelled: list[dict[str, Any]] = [
        {"id": f"syllabus-{n}", "split": "test", "pdf": f"s{n}.pdf"} for n in range(syllabi)
    ]
    labels.write_text(json.dumps(labelled), encoding="utf-8")
    pdfs = tmp_path / "syllabi"
    pdfs.mkdir()
    for item in labelled:
        (pdfs / item["pdf"]).write_bytes(b"%PDF-1.4")
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {
                path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "errata": []}
                for path in (tools, labels)
            }
        )
    )
    return {"tool_calls": tools, "labels": labels, "syllabi": pdfs, "lock": lock}


def test_the_whole_report_is_estimated_at_the_report_k(
    model: ScriptedAnthropic, tmp_path: Path
) -> None:
    # 10 items x k=5 x $0.01 + 2 syllabi x k=3 x $0.10 = $0.50 + $0.60.
    estimate = report_estimate(
        **_test_set(tmp_path, items=10, syllabi=2),
        cost=CostPolicy(cap_usd=1.10, estimated_usd_per_item=ESTIMATES),
    )

    assert estimate == pytest.approx(1.10)
    assert model.requests == []


def test_a_report_over_the_cap_in_total_is_refused_though_each_eval_fits(
    model: ScriptedAnthropic, tmp_path: Path
) -> None:
    """$0.50 of tool calls and $0.60 of extraction each fit a $1.00 cap; together they do not,
    so the report stops before the tool-call results are written."""
    with pytest.raises(CostCapExceeded, match=r"estimated \$1\.10 .* over the \$1\.00 cost cap"):
        report_estimate(
            **_test_set(tmp_path, items=10, syllabi=2),
            cost=CostPolicy(cap_usd=1.00, estimated_usd_per_item=ESTIMATES),
        )

    assert model.requests == []


def test_a_missing_syllabus_pdf_stops_the_report_before_it_starts(tmp_path: Path) -> None:
    test_set = _test_set(tmp_path, items=1, syllabi=2)
    (test_set["syllabi"] / "s1.pdf").unlink()

    with pytest.raises(MissingPrivateData, match="s1.pdf"):
        report_estimate(**test_set, cost=CostPolicy(estimated_usd_per_item=ESTIMATES))


def test_an_empty_tool_call_test_set_stops_the_report(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Empty test tool-call dataset"):
        report_estimate(
            **_test_set(tmp_path, items=0, syllabi=1),
            cost=CostPolicy(estimated_usd_per_item=ESTIMATES),
        )

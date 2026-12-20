"""``python -m evals.report_preflight``: the first step of ``make evals-report``.

Estimates production and Haiku on the selected split, each at full k, against the
cost policy (``evals.cost``) before either runner starts. Each runner
checks only its own run, so without this the report could spend over the cap in total, or the
extraction eval could refuse after the tool-call results were written. The Test Set must be
whole: a lock mismatch, an empty tool-call set or a missing label file or PDF fails here too.
No database, no API call: it touches nothing. A failure exits non-zero, so make stops.
"""

import json
import os
from datetime import UTC, date, datetime
from pathlib import Path

from app.core.config import get_settings
from evals.comparison import Report, compare_reports
from evals.config import HAIKU
from evals.cost import COST_POLICY, CostPolicy, PlannedRun
from evals.extraction.runner import LABELS, load_labels
from evals.failures import require_valid_run
from evals.harness import PRIVATE_SYLLABI, RESULTS, run_date
from evals.latency_cost.scoring import check_priced
from evals.splits import (
    LOCK,
    TEST_LABELS,
    TEST_TOOLS,
    MissingPrivateData,
    Split,
    dataset_path,
    load_split,
    locked_digest,
    result_stem,
    with_pdfs,
)
from evals.stages import EXTRACTION, PAID_VARIANTS, STAGES, TOOLS
from evals.tool_calls.runner import DATASET, load_dataset


def report_runs(
    *,
    split: Split = "test",
    tool_calls: Path | None = None,
    labels: Path | None = None,
    syllabi: Path = PRIVATE_SYLLABI,
    lock: Path = LOCK,
) -> list[PlannedRun]:
    """Both paid variants at full k. Rule-based variants have no API cost."""
    tools = dataset_path(tool_calls, split, DATASET, TEST_TOOLS)
    extraction = dataset_path(labels, split, LABELS, TEST_LABELS)
    items = load_split(tools, split, load_dataset, lock)
    if not items:
        raise ValueError(f"Empty {split} tool-call dataset")
    present, skipped = with_pdfs(extraction, syllabi, split, load_labels, lock)
    if not present or skipped:
        raise MissingPrivateData(
            f"Report requires {extraction} and all PDFs in {syllabi}: {skipped}"
        )
    return [
        PlannedRun(stage.name, count, stage.k, variant=variant)
        for stage, count in ((TOOLS, len(items)), (EXTRACTION, len(present)))
        for variant in PAID_VARIANTS
    ]


def report_estimate(
    *,
    split: Split = "test",
    tool_calls: Path | None = None,
    labels: Path | None = None,
    syllabi: Path = PRIVATE_SYLLABI,
    lock: Path = LOCK,
    cost: CostPolicy = COST_POLICY,
) -> float:
    """The whole report's estimated dollars. ``CostCapExceeded`` above the cap, ``KeyError``
    when the agent model has no price, ``MissingPrivateData`` or ``ValueError`` when the Test
    Set is not whole."""
    check_priced(HAIKU, cost.prices)
    runs = report_runs(
        split=split, tool_calls=tool_calls, labels=labels, syllabi=syllabi, lock=lock
    )
    return cost.check(runs, model=get_settings().llm_model)


def read_report(directory: Path, day: date, *, lock: Path | None = None) -> Report:
    results = []
    for stage in STAGES.values():
        name, k, dataset = stage.name, stage.k, stage.test_data
        path = directory / f"{result_stem(name, day, 'test')}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["eval"], data["split"], data["date"], data["k"]) != (
            name,
            "test",
            day.isoformat(),
            k,
        ):
            raise ValueError(f"Expected a full Test Set report in {path}")
        if lock is not None and data.get("dataset_sha256") != locked_digest(dataset, lock):
            raise ValueError(f"Expected current locked dataset digest in {path}")
        require_valid_run(name, data.get("model_errors", 0))
        results.append(data)
    return results[0], results[1]


def comparison_date(today: date) -> date | None:
    if not (value := os.getenv("EVAL_COMPARE")):
        return None
    day = date.fromisoformat(value)
    if day >= today:
        raise ValueError("EVAL_COMPARE must name an earlier report date")
    return day


def comparison_summary(directory: Path, before: date, after: date) -> str:
    verdict = compare_reports(read_report(directory, before), read_report(directory, after))
    return f"## Test Set comparison of {after} against {before}\n\n{verdict}\n"


def report_split() -> Split:
    value = os.getenv("EVAL_SPLIT", "test")
    if value == "dev":
        if os.getenv("EVAL_COMPARE"):
            raise ValueError("EVAL_COMPARE requires a Test Set report")
        return "dev"
    if value != "test":
        raise ValueError("EVAL_SPLIT must be dev or test")
    return "test"


def main() -> None:
    split = report_split()
    if day := comparison_date(run_date(datetime.now(UTC))):
        read_report(RESULTS, day, lock=LOCK)
    estimate = report_estimate(split=split)
    print(
        f"Report preflight ({split}): estimated ${estimate:.2f}, within the "
        f"${COST_POLICY.cap_usd:.2f} cost cap."
    )


if __name__ == "__main__":
    main()

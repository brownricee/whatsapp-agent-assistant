"""``python -m evals.report_preflight``: the first step of ``make evals-report``.

Estimates the whole report, the tool-call Test Set at its ``REPORT_K`` and the extraction Test
Set at its own, against the cost policy (``evals.cost``) before either runner starts. Each runner
checks only its own run, so without this the report could spend over the cap in total, or the
extraction eval could refuse after the tool-call results were written. The Test Set must be
whole: a lock mismatch, an empty tool-call set or a missing label file or PDF fails here too.
No database, no API call: it touches nothing. A failure exits non-zero, so make stops.
"""

from pathlib import Path

from app.core.config import get_settings
from evals.cost import COST_POLICY, CostPolicy, PlannedRun
from evals.extraction.runner import EVAL_NAME as EXTRACTION
from evals.extraction.runner import REPORT_K as EXTRACTION_K
from evals.extraction.runner import load_labels
from evals.harness import PRIVATE_SYLLABI
from evals.splits import LOCK, TEST_LABELS, TEST_TOOLS, load_split, with_pdfs
from evals.tool_calls.runner import EVAL_NAME as TOOL_CALLS
from evals.tool_calls.runner import REPORT_K as TOOL_CALL_K
from evals.tool_calls.runner import load_dataset


def report_runs(
    *,
    tool_calls: Path = TEST_TOOLS,
    labels: Path = TEST_LABELS,
    syllabi: Path = PRIVATE_SYLLABI,
    lock: Path = LOCK,
) -> list[PlannedRun]:
    """What ``make evals-report`` will run: every Test Set item and syllabus at the report k."""
    items = load_split(tool_calls, "test", load_dataset, lock)
    if not items:
        raise ValueError("Empty test tool-call dataset")
    present, _ = with_pdfs(labels, syllabi, "test", load_labels, lock)  # all, or it raises
    return [
        PlannedRun(TOOL_CALLS, len(items), TOOL_CALL_K),
        PlannedRun(EXTRACTION, len(present), EXTRACTION_K),
    ]


def report_estimate(
    *,
    tool_calls: Path = TEST_TOOLS,
    labels: Path = TEST_LABELS,
    syllabi: Path = PRIVATE_SYLLABI,
    lock: Path = LOCK,
    cost: CostPolicy = COST_POLICY,
) -> float:
    """The whole report's estimated dollars. ``CostCapExceeded`` above the cap, ``KeyError``
    when the agent model has no price, ``MissingPrivateData`` or ``ValueError`` when the Test
    Set is not whole."""
    runs = report_runs(tool_calls=tool_calls, labels=labels, syllabi=syllabi, lock=lock)
    return cost.check(runs, model=get_settings().llm_model)


def main() -> None:
    estimate = report_estimate()
    print(
        f"Report preflight: estimated ${estimate:.2f}, within the ${COST_POLICY.cap_usd:.2f} "
        "cost cap."
    )


if __name__ == "__main__":
    main()

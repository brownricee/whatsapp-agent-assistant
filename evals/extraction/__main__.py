"""``python -m evals.extraction``: run the deadline and grading extraction evals (``make evals``
runs them in the worker image, after the tool-call eval). Real Anthropic calls. ``DATABASE_URL``
must name the eval database, which is kept (created if missing). On the Dev Set, skipped,
successfully, when the private labels or syllabi are absent; on the Test Set (``make
evals-report``) a missing label file or PDF fails the run."""

import argparse
import asyncio
from datetime import UTC, date, datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from evals.extraction.runner import (
    ABLATIONS,
    EVAL_NAME,
    LABELS,
    REPORT_K,
    VARIANTS,
    run_extraction_eval,
)
from evals.harness import PRIVATE_RESULTS, PRIVATE_SYLLABI, RESULTS, run_date, runs_per_item
from evals.report_preflight import comparison_date, comparison_summary
from evals.splits import TEST_LABELS, dataset_path, result_stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--variant", choices=VARIANTS + ABLATIONS, default="production")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--syllabi", type=Path, default=PRIVATE_SYLLABI)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--private-dir", type=Path, default=PRIVATE_RESULTS)
    parser.add_argument(
        "--k",
        type=int,
        help=f"runs per syllabus (default: {REPORT_K} on the Test Set, a report run; 1 on the "
        "Dev Set)",
    )
    parser.add_argument("--report-date", type=date.fromisoformat)
    args = parser.parse_args()
    labels = dataset_path(args.labels, args.split, LABELS, TEST_LABELS)
    configure_logging("WARNING")
    now = datetime.now(UTC)
    day = args.report_date or run_date(now)
    result = asyncio.run(
        run_extraction_eval(
            database_url=get_settings().database_url,
            labels=labels,
            split=args.split,
            variant=args.variant,
            syllabi=args.syllabi,
            results_dir=args.results_dir,
            private_dir=args.private_dir,
            run_date=day,
            now=now,
            k=runs_per_item(args.k, test_set=args.split == "test", report_k=REPORT_K),
        )
    )
    if result is None and args.report_date:
        raise ValueError("Missing report syllabi or labels")
    if result is None:
        print(
            f"Extraction evals skipped: no labels at {labels} or none of their PDFs in "
            f"{args.syllabi} (private data, not in git)."
        )
        return
    summary = args.results_dir / f"{result_stem(EVAL_NAME, day, args.split, args.variant)}.md"
    if args.variant == "production" and args.split == "test" and (before := comparison_date(day)):
        comparison = comparison_summary(args.results_dir, before, day)
        with summary.open("a", encoding="utf-8") as output:
            output.write(f"\n{comparison}")
    print(summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

"""``python -m evals.tool_calls``: run the tool-call eval (``make evals`` runs it in the worker
image). Real Anthropic calls. ``DATABASE_URL`` must name the eval database, which is rebuilt."""

import argparse
import asyncio
from datetime import UTC, date, datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from evals.harness import PRIVATE_RESULTS, RESULTS, SEED, run_date, runs_per_item
from evals.splits import TEST_TOOLS, dataset_path, result_stem
from evals.tool_calls.runner import (
    ABLATIONS,
    DATASET,
    EVAL_NAME,
    REPORT_K,
    VARIANTS,
    run_tool_call_eval,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--variant", choices=VARIANTS + ABLATIONS, default="production")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--seed", type=Path, default=SEED)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--private-dir", type=Path, default=PRIVATE_RESULTS)
    parser.add_argument(
        "--k",
        type=int,
        help=f"runs per item (default: {REPORT_K} on the Test Set, a report run; 1 on the Dev Set)",
    )
    parser.add_argument(
        "--label", help='a note heading the summary, e.g. "Baseline for #61"', default=None
    )
    parser.add_argument("--report-date", type=date.fromisoformat)
    args = parser.parse_args()
    dataset = dataset_path(args.dataset, args.split, DATASET, TEST_TOOLS)
    configure_logging("WARNING")  # the agent's per-run info lines would bury the table
    day = args.report_date or run_date(datetime.now(UTC))
    asyncio.run(
        run_tool_call_eval(
            database_url=get_settings().database_url,
            dataset=dataset,
            split=args.split,
            variant=args.variant,
            seed=args.seed,
            results_dir=args.results_dir,
            private_dir=args.private_dir,
            run_date=day,
            label=args.label,
            k=runs_per_item(args.k, test_set=args.split == "test", report_k=REPORT_K),
        )
    )
    summary = args.results_dir / f"{result_stem(EVAL_NAME, day, args.split, args.variant)}.md"
    print(summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

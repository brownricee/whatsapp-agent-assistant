"""``python -m evals.tool_calls``: run the tool-call eval (``make evals`` runs it in the worker
image). Real Anthropic calls. ``DATABASE_URL`` must name the eval database, which is rebuilt."""

import argparse
import asyncio
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app.core.config import get_settings
from app.core.logging import configure_logging
from evals.harness import PRIVATE_RESULTS, RESULTS, SEED
from evals.tool_calls.runner import DATASET, EVAL_NAME, run_tool_call_eval


def run_date(now: datetime) -> date:
    """The day results are stamped with: ``now``'s date in ``DEFAULT_TIMEZONE`` (the container
    runs on UTC, so a Chicago-evening run would otherwise be stamped tomorrow)."""
    return now.astimezone(ZoneInfo(get_settings().default_timezone)).date()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--seed", type=Path, default=SEED)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--private-dir", type=Path, default=PRIVATE_RESULTS)
    parser.add_argument(
        "--label", help='a note heading the summary, e.g. "Baseline for #61"', default=None
    )
    args = parser.parse_args()
    configure_logging("WARNING")  # the agent's per-run info lines would bury the table
    day = run_date(datetime.now(UTC))
    asyncio.run(
        run_tool_call_eval(
            database_url=get_settings().database_url,
            dataset=args.dataset,
            seed=args.seed,
            results_dir=args.results_dir,
            private_dir=args.private_dir,
            run_date=day,
            label=args.label,
        )
    )
    summary = args.results_dir / f"{EVAL_NAME}-{day.isoformat()}.md"
    print(summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

"""``python -m evals.latency_cost``: the latency and cost table (``make evals`` runs it last, after
the tool-call and extraction evals). No API calls: it reads the agent and ingestion runs those
evals left in the eval database. ``DATABASE_URL`` must name the eval database."""

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from evals.config import PRICES
from evals.harness import RESULTS, run_date
from evals.latency_cost.runner import EVAL_NAME, run_latency_cost_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument(
        "--model", help="price only this model's runs (after a report, which also ran Haiku)"
    )
    args = parser.parse_args()
    configure_logging("WARNING")
    day = run_date(datetime.now(UTC))
    asyncio.run(
        run_latency_cost_eval(
            database_url=get_settings().database_url,
            results_dir=args.results_dir,
            run_date=day,
            prices=PRICES,
            model=args.model,
        )
    )
    summary = args.results_dir / f"{EVAL_NAME}-{day.isoformat()}.md"
    print(summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

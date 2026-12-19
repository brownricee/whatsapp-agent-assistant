"""``python -m evals.qa``: run the syllabus Q&A eval (``make evals`` runs it in the worker image,
after the extraction evals). Real Anthropic and Voyage calls. ``DATABASE_URL`` must name the eval
database, which is kept (created if missing). Skipped, successfully, when the private questions
or syllabi are absent, or there is no ``VOYAGE_API_KEY``."""

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from evals.harness import PRIVATE_RESULTS, PRIVATE_SYLLABI, RESULTS, run_date
from evals.qa.runner import EVAL_NAME, OWNER_GRADES, QUESTIONS, run_qa_eval
from evals.splits import result_stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--syllabi", type=Path, default=PRIVATE_SYLLABI)
    parser.add_argument("--owner-grades", type=Path, default=OWNER_GRADES)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--private-dir", type=Path, default=PRIVATE_RESULTS)
    args = parser.parse_args()
    configure_logging("WARNING")
    settings = get_settings()
    if not settings.voyage_api_key.get_secret_value().strip():
        print("Q&A eval skipped: no VOYAGE_API_KEY (vector and hybrid search need embeddings).")
        return
    now = datetime.now(UTC)
    day = run_date(now)
    result = asyncio.run(
        run_qa_eval(
            database_url=settings.database_url,
            questions=args.questions,
            split=args.split,
            syllabi=args.syllabi,
            owner_grades=args.owner_grades,
            results_dir=args.results_dir,
            private_dir=args.private_dir,
            run_date=day,
            now=now,
        )
    )
    if result is None:
        print(
            f"Q&A eval skipped: no questions at {args.questions} or none of their PDFs in "
            f"{args.syllabi} (private data, not in git)."
        )
        return
    summary = args.results_dir / f"{result_stem(EVAL_NAME, day, args.split)}.md"
    print(summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

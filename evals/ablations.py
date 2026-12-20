"""Dev Set comparisons using the same two runners and one production run per eval."""

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from evals.comparison import Counts, paired_difference
from evals.cost import COST_POLICY, CostPolicy, PlannedRun
from evals.extraction import runner as extraction
from evals.harness import PRIVATE_RESULTS, PRIVATE_SYLLABI, RESULTS, SEED, run_date
from evals.splits import LOCK, MissingPrivateData, load_split, result_stem, with_pdfs
from evals.tool_calls import runner as tools
from evals.tool_calls.scoring import Metric, RepeatedScore

K = 3


def _row(variant: str, metric: str, before: dict[str, Counts], after: dict[str, Counts]) -> str:
    def rate(counts: dict[str, Counts]) -> str:
        n = sum(total for _, total in counts.values())
        return f"{sum(hits for hits, _ in counts.values()) / n:.1%}" if n else "-"

    change = paired_difference(before, after)
    delta = "-" if change.delta is None else f"{100 * change.delta:+.1f}"
    ci = change.interval
    bounds = "-" if ci is None else f"[{100 * ci.low:+.1f}, {100 * ci.high:+.1f}]"
    return (
        f"| {variant} | {len(before)} | {metric} | {rate(before)} | {rate(after)} "
        f"| {delta} | {bounds} |"
    )


def _tool_rows(
    variant: str, ids: set[str], production: RepeatedScore, ablated: RepeatedScore
) -> list[str]:
    def counts(score: RepeatedScore, metric: Metric, *, control: bool) -> dict[str, Counts]:
        return {
            key: (sum(item[metric]), K)
            for key, item in score.per_item.items()
            if not control or key in ids
        }

    metrics: dict[Metric, str] = {"exact_call": "Exact call", "harmful": "Harmful Action"}
    return [
        _row(
            variant,
            title,
            counts(production, metric, control=True),
            counts(ablated, metric, control=False),
        )
        for metric, title in metrics.items()
    ]


async def run_ablations(
    *,
    database_url: str,
    now: datetime,
    dataset: Path = tools.DATASET,
    seed: Path = SEED,
    labels: Path = extraction.LABELS,
    syllabi: Path = PRIVATE_SYLLABI,
    results_dir: Path = RESULTS,
    private_dir: Path = PRIVATE_RESULTS,
    cost: CostPolicy = COST_POLICY,
) -> Path:
    items = load_split(dataset, "dev", tools.load_dataset, LOCK)
    cohorts = {v: {str(i["id"]) for i in tools.cohort(items, v)} for v in tools.ABLATIONS}
    if not all(cohorts.values()) or len(cohorts["no-rules"]) != len(items):
        raise ValueError("Need unique Dev Set IDs and a nonempty cohort for every ablation")
    present, skipped = with_pdfs(labels, syllabi, "dev", extraction.load_labels, LOCK)
    if not present or skipped:
        raise MissingPrivateData(f"Ablations need Dev Set labels and all PDFs: {skipped}")
    model = get_settings().llm_model
    estimate = cost.check(
        [
            PlannedRun(tools.EVAL_NAME, len(items) + sum(map(len, cohorts.values())), K),
            PlannedRun(extraction.EVAL_NAME, len(present), K, variants=2),
        ],
        model=model,
    )
    print(f"Dev Set ablations estimated at ${estimate:.2f} (cap ${cost.cap_usd:.2f})")
    day = run_date(now)
    output = results_dir / "ablations" / day.isoformat()
    private = private_dir / "ablations" / day.isoformat()
    rows = [
        f"# Dev Set ablations ({day}, k={K}, {model})",
        "",
        "Each production score uses the same items as its variant. Changes are variant minus "
        "production in percentage points, with paired bootstrap intervals over items or syllabi. "
        "Extraction pools deadlines. A dash indicates an undefined rate or change.",
        "",
        "| Variant | n | Metric | Production | Ablated | Change | 95% CI |",
        "|---|---:|---|---:|---:|---:|---|",
    ]

    async def tool_run(variant: str) -> RepeatedScore:
        return await tools.run_tool_call_eval(
            database_url=database_url,
            dataset=dataset,
            seed=seed,
            variant=variant,
            results_dir=output,
            private_dir=private,
            run_date=day,
            k=K,
            cost=cost,
        )

    control = await tool_run("production")
    for variant, ids in cohorts.items():
        rows.extend(_tool_rows(variant, ids, control, await tool_run(variant)))

    async def extract(variant: str) -> extraction.ExtractionResult:
        result = await extraction.run_extraction_eval(
            database_url=database_url,
            labels=labels,
            syllabi=syllabi,
            now=now,
            variant=variant,
            results_dir=output,
            private_dir=private,
            run_date=day,
            k=K,
            cost=cost,
        )
        if result is None or result.skipped:
            raise MissingPrivateData("Incomplete Dev Set extraction")
        return result

    before = (await extract("production")).per_syllabus
    after = (await extract("no-term-dating")).per_syllabus
    for title, hits, total in (
        ("Precision", "matched", "predicted"),
        ("Recall", "matched", "labelled"),
        ("Date exact", "exact", "matched"),
    ):
        rows.append(
            _row(
                "no-term-dating",
                title,
                {key: (getattr(s, hits), getattr(s, total)) for key, s in before.items()},
                {key: (getattr(s, hits), getattr(s, total)) for key, s in after.items()},
            )
        )

    spent = sum(
        json.loads(
            (output / f"{result_stem(name, day, 'dev', variant)}.json").read_text(encoding="utf-8")
        )["cost_usd"]
        for name, variants in (
            (tools.EVAL_NAME, tools.ABLATIONS),
            (extraction.EVAL_NAME, extraction.ABLATIONS),
        )
        for variant in ("production", *variants)
    )
    rows.extend(["", f"Combined cost: ${spent:.4f}", ""])
    table = output / "ablations.md"
    table.write_text("\n".join(rows), encoding="utf-8")
    return table


if __name__ == "__main__":
    if os.getenv("EVAL_SPLIT", "dev") != "dev":
        raise ValueError("Ablations require the Dev Set")
    configure_logging("WARNING")
    path = asyncio.run(
        run_ablations(database_url=get_settings().database_url, now=datetime.now(UTC))
    )
    print(path.read_text(encoding="utf-8"))

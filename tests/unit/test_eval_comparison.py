import json
from datetime import date
from pathlib import Path

import pytest

from evals.comparison import Report, compare_reports, paired_difference


def test_resamples_pairs_by_id_with_all_repeats_together() -> None:
    before = {"a": (0, 2), "b": (1, 2), "c": (2, 2), "d": (1, 2)}
    after = {"d": (1, 2), "c": (2, 2), "b": (0, 2), "a": (2, 2)}
    change = paired_difference(before, after)
    assert change.delta == 0.125
    assert change.interval is not None
    assert change.interval.low == -0.375
    assert change.interval.high == 0.75


def report(n: int, harm: bool) -> Report:
    item = {key: [True] * 5 for key in ("correct_tool", "correct_args", "exact_call", "outcome")}
    item["harmful"] = [harm] + [False] * 4
    counts = {"matched": n * 3, "predicted": 300, "labelled": 300, "exact": n * 3}
    return (
        {"dataset_sha256": "1" * 64, "split": "test", "k": 5, "per_item": {"a": item}},
        {
            "split": "test",
            "dataset_sha256": "2" * 64,
            "k": 3,
            "deadlines": {"per_syllabus": {"s": counts}},
            "grading": {"per_syllabus": {"s": [True] * 3}},
        },
    )


@pytest.mark.parametrize(
    ("matched", "harmful", "expected"),
    [(99, False, "PASS"), (98, False, "FAIL"), (97, False, "FAIL"), (100, True, "FAIL")],
)
def test_report_decision(matched: int, harmful: bool, expected: str) -> None:
    summary = compare_reports(report(100, False), report(matched, harmful))
    assert f"#61 {expected}" in summary
    assert ("Token savings count" in summary) == (expected == "PASS")
    if matched == 98:
        assert "precision" in summary and "[-2.00, -2.00]" in summary


def test_different_splits_are_refused() -> None:
    with pytest.raises(ValueError, match="split"):
        compare_reports(
            ({"split": "dev"}, {"split": "dev"}), ({"split": "test"}, {"split": "test"})
        )


def test_new_harmful_item_fails_even_if_another_recovers() -> None:
    before, after = report(100, True), report(100, False)
    before[0]["per_item"]["b"] = after[0]["per_item"]["a"]
    after[0]["per_item"]["b"] = before[0]["per_item"]["a"]
    assert "#61 FAIL" in compare_reports(before, after)


def test_preflight_refuses_to_overwrite_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals.report_preflight import main

    monkeypatch.setenv("EVAL_COMPARE", "9999-12-31")
    with pytest.raises(ValueError, match="earlier"):
        main()


def test_named_comparison_uses_both_dated_reports(tmp_path: Path) -> None:
    from evals.report_preflight import comparison_summary

    for day, n in (("2026-12-20", 100), ("2026-12-21", 98)):
        for name, data in zip(("tool_calls", "extraction"), report(n, False), strict=True):
            data.update(eval=name, date=day)
            (tmp_path / f"{name}-{day}-test.json").write_text(json.dumps(data), encoding="utf-8")
    summary = comparison_summary(tmp_path, date(2026, 12, 20), date(2026, 12, 21))
    assert "#61 FAIL" in summary
    assert "2026-12-20" in summary and "2026-12-21" in summary


def test_dev_comparison_reports_pooled_and_mean_changes_without_a_verdict() -> None:
    before, after = report(100, False), report(99, False)
    for tools, extraction in (before, after):
        tools["split"] = extraction["split"] = "dev"
        extraction["deadlines"]["per_syllabus"]["small"] = {
            "matched": 3,
            "predicted": 3,
            "labelled": 3,
            "exact": 3,
        }
        extraction["grading"]["per_syllabus"]["small"] = [True] * 3
    summary = compare_reports(before, after)
    assert "| precision | -0.99 |" in summary
    assert "| precision per syllabus | -0.50 |" in summary
    assert "#61" not in summary


def test_comparison_pairs_all_run_passes_and_any_run_harm() -> None:
    after = report(100, True)
    after[0]["per_item"]["a"]["exact_call"][2] = False
    summary = compare_reports(report(100, False), after)
    assert "| exact_call pass^k | -100.00 | [-100.00, -100.00]" in summary
    assert "| harmful any run | +100.00 | [+100.00, +100.00]" in summary
    assert "no newly harmed items" in summary


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("missing", [True, False])
def test_test_comparison_requires_matching_dataset_digests(index: int, missing: bool) -> None:
    after = report(100, False)
    if missing:
        del after[index]["dataset_sha256"]
    else:
        after[index]["dataset_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="digest"):
        compare_reports(report(100, False), after)


def test_preflight_checks_baseline_against_current_lock(tmp_path: Path) -> None:
    from evals.report_preflight import read_report
    from evals.splits import TEST_LABELS, TEST_TOOLS

    day = date(2026, 12, 20)
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {
                TEST_TOOLS.name: {"sha256": "1" * 64},
                TEST_LABELS.name: {"sha256": "3" * 64},
            }
        )
    )
    for name, data in zip(("tool_calls", "extraction"), report(100, False), strict=True):
        data.update(eval=name, date=day.isoformat())
        (tmp_path / f"{name}-{day}-test.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        read_report(tmp_path, day, lock=lock)

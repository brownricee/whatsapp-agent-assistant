from evals.failures import failure_counts


def test_one_vote_per_failed_item_repeat_and_zeroes_for_absent_categories() -> None:
    assert failure_counts(["wrong-tool", None, "wrong-tool", "label-error"]) == {
        "wrong-tool": 2,
        "ask-vs-act": 0,
        "date-resolution": 0,
        "entity-resolution": 0,
        "harmful-extra-call": 0,
        "extraction-miss": 0,
        "extraction-spurious": 0,
        "scorer-error": 0,
        "label-error": 1,
    }

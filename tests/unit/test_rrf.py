"""Reciprocal rank fusion: how ``search_syllabus`` merges the vector and full-text rankings.

score(item) = sum over the rankings it is in of 1 / (60 + rank), rank counted from 1. Expected
orders are worked by hand from that formula.
"""

from app.agent.search_tools import reciprocal_rank_fusion


def test_an_item_ranked_in_both_lists_beats_one_ranked_first_in_only_one() -> None:
    # "b": 1/62 + 1/61 = 0.0325; "a": 1/61 = 0.0164; "c": 1/62 = 0.0161.
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]


def test_an_item_in_only_one_list_is_kept() -> None:
    assert reciprocal_rank_fusion([["a"], []]) == ["a"]
    assert reciprocal_rank_fusion([[], ["z", "y"]]) == ["z", "y"]


def test_higher_ranks_score_higher() -> None:
    # "y" 1/62 + 1/62 = 0.03226 beats "x" 1/61 + 1/64 = 0.03202; then "r" 1/61, "p" and "s"
    # 1/63 each (a tie, "p" seen first), "q" 1/64.
    assert reciprocal_rank_fusion([["x", "y", "p", "q"], ["r", "y", "s", "x"]]) == [
        "y",
        "x",
        "r",
        "p",
        "s",
        "q",
    ]


def test_ties_keep_the_order_of_the_lists_given_rank_by_rank() -> None:
    # "a" and "b" are both first in one list (1/61 each); "c" and "d" both second (1/62 each).
    assert reciprocal_rank_fusion([["a", "c"], ["b", "d"]]) == ["a", "b", "c", "d"]
    assert reciprocal_rank_fusion([["b", "d"], ["a", "c"]]) == ["b", "a", "d", "c"]


def test_k_flattens_the_difference_between_ranks() -> None:
    # With k = 60, first in one list (1/61 = 0.01639) loses to 30th in both (2/90 = 0.0222).
    one = ["top"] + [f"v{n}" for n in range(28)] + ["both"]
    other = [f"w{n}" for n in range(29)] + ["both"]
    assert reciprocal_rank_fusion([one, other])[0] == "both"


def test_nothing_to_fuse_is_empty() -> None:
    assert reciprocal_rank_fusion([[], []]) == []

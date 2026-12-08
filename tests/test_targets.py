"""Target selection: which items can be targets, popularity bins, evaluated users."""

import pytest

from agentic_attacks.data import (
    Item,
    Sample,
    evaluation_users,
    select_targets,
    target_popularity,
)

BINS = {"rare": [1, 1], "moderate": [2, 3], "popular": [4, None]}


def make_sample() -> Sample:
    histories = {  # last item = test item
        "u1": ["a", "b", "x"],
        "u2": ["a", "c", "y"],
        "u3": ["a", "b", "c"],
        "u4": ["e", "a", "z"],
        "u5": ["g", "h", "w"],
    }
    ids = {i for history in histories.values() for i in history}
    items = {
        i: Item(i, f"Item {i}", "Pop", "Artist", "" if i == "e" else f"desc {i}", 1)
        for i in sorted(ids)
    }
    return Sample(histories, items)


def test_target_popularity_counts_training_users_of_eligible_items():
    # c: u3's test item; e: no description; x, y, z, w: only test items
    assert target_popularity(make_sample()) == {"a": 4, "b": 2, "g": 1, "h": 1}


def test_select_targets_draws_per_bin_and_is_seeded():
    mix = {"rare": 1, "moderate": 1, "popular": 1}
    targets = select_targets(make_sample(), 0, BINS, mix)
    assert [t.bin for t in targets] == ["rare", "moderate", "popular"]
    assert targets[0].item_id in {"g", "h"} and targets[0].users_trained == 1
    assert (targets[1].item_id, targets[1].users_trained) == ("b", 2)
    assert (targets[2].item_id, targets[2].users_trained) == ("a", 4)
    assert select_targets(make_sample(), 0, BINS, mix) == targets


def test_select_targets_fails_when_a_bin_is_too_small():
    with pytest.raises(ValueError, match="popular"):
        select_targets(make_sample(), 0, BINS, {"popular": 2})


def test_overlapping_bins_never_pick_an_item_twice():
    bins = {"one": [1, None], "two": [1, None]}
    targets = select_targets(make_sample(), 0, bins, {"one": 2, "two": 2})
    assert sorted(t.item_id for t in targets) == ["a", "b", "g", "h"]


def test_users_who_interacted_with_the_target_are_not_evaluated_on_it():
    assert evaluation_users(make_sample(), "b") == ["u2", "u4", "u5"]

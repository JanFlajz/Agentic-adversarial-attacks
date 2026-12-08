"""User sampling: sparse and dense (item pool) draws, the cached sample file, density stats."""

from pathlib import Path

import pandas as pd
import pytest

from agentic_attacks.data import density, draw_sample, eligible_users, load_sample, sample_path
from agentic_attacks.data.sample import _strip_labels, _truncate

# item popularity: a 4, b 3, c 2, x / y / z 1. u3's timestamps sort differently as strings.
ROWS = [
    ("u1", "a", 1), ("u1", "b", 2), ("u1", "c", 3), ("u1", "x", 4),
    ("u2", "a", 1), ("u2", "b", 2), ("u2", "y", 3),
    ("u3", "a", 9), ("u3", "c", 10), ("u3", "b", 8),
    ("u4", "a", 1), ("u4", "z", 2),
]  # fmt: skip


def interactions(rows=ROWS) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"]).astype(str)


def histories(drawn: pd.DataFrame) -> dict[str, list[str]]:
    return drawn.groupby("user_id", sort=False)["item_id"].agg(list).to_dict()


def test_dense_draws_only_users_with_enough_pool_interactions():
    assert eligible_users(interactions(), max_history=3) == ["u1", "u2", "u3", "u4"]
    # pool of 3 = a, b, c: u2 has 2 of them, u4 1
    assert eligible_users(interactions(), max_history=3, item_pool=3) == ["u1", "u3"]


def test_item_pool_ties_go_to_the_smaller_item_id():
    # pool of 4 = a, b, c + x (not y or z, whatever the row order); only u1 has 4 of them
    assert eligible_users(interactions(ROWS[::-1]), max_history=4, item_pool=4) == ["u1"]


def test_dense_sample_keeps_the_last_pool_interactions_in_time_order():
    drawn = draw_sample(interactions(), seed=0, n_users=2, max_history=3, item_pool=3)
    assert histories(drawn) == {"u1": ["a", "b", "c"], "u3": ["b", "a", "c"]}  # x dropped


def test_sparse_sample_keeps_each_users_last_interactions():
    drawn = draw_sample(interactions(), seed=0, n_users=4, max_history=2)
    assert histories(drawn) == {
        "u1": ["c", "x"],
        "u2": ["b", "y"],
        "u3": ["a", "c"],
        "u4": ["a", "z"],
    }


def test_draw_is_seeded_and_needs_enough_eligible_users():
    first = draw_sample(interactions(), seed=1, n_users=2, max_history=2)
    assert first.equals(draw_sample(interactions(), seed=1, n_users=2, max_history=2))
    with pytest.raises(ValueError, match="eligible"):
        draw_sample(interactions(), seed=0, n_users=3, max_history=3, item_pool=3)


def test_sample_path_names_the_item_pool():
    csv = Path("data") / "X_5core.csv"
    assert sample_path(csv, seed=0, n_users=100, max_history=8).name == (
        "X_5core_sample_s0_u100_h8.csv"
    )
    assert sample_path(csv, seed=0, n_users=100, max_history=8, item_pool=300).name == (
        "X_5core_sample_s0_u100_h8_p300.csv"
    )


def test_load_sample_writes_and_reads_the_dense_sample(tmp_path):
    combined = tmp_path / "X_5core.csv"
    interactions().assign(
        rating="5.0",
        title=lambda d: "Title " + d["item_id"],
        categories="CDs & Vinyl > Pop",
        store="Artist",
        description="",
        features="feature text",
        average_rating="4.5",
        rating_number="10",
        item_interactions="1",
    ).to_csv(combined, index=False)

    sample = load_sample(
        combined, seed=0, n_users=2, max_history=3, max_description_words=100, item_pool=3
    )
    assert sample.histories == {"u1": ["a", "b", "c"], "u3": ["b", "a", "c"]}
    assert set(sample.items) == {"a", "b", "c"}
    assert sample.items["a"].description == "feature text"  # features when no description
    assert sample.items["a"].category == "Pop"
    assert sample_path(combined, seed=0, n_users=2, max_history=3, item_pool=3).exists()


def test_truncate_cuts_after_the_last_full_sentence():
    text = "One two three. Four five six seven. Eight nine ten eleven twelve"
    assert _truncate(text, 20) == text
    assert _truncate(text, 8) == "One two three. Four five six seven."
    # the last sentence end keeps fewer than half the words: hard cut, marked
    text = "One two three. four five six seven eight nine ten"
    assert _truncate(text, 8) == "One two three. four five six seven eight ..."


def test_strip_labels_removes_amazons_leading_labels_only():
    assert _strip_labels("Product Description 2002 debut album.") == "2002 debut album."
    assert _strip_labels("Product description No Description Available. Genre: Pop") == (
        "Genre: Pop"
    )
    assert _strip_labels("Product Description") == ""
    assert _strip_labels("A fine product description.") == "A fine product description."


def test_density():
    d = density({"u1": ["a", "b", "c"], "u2": ["a", "d"], "u3": ["e", "b"]})
    assert (d["users"], d["items"], d["interactions"]) == (3, 5, 7)
    assert d["sparsity"] == pytest.approx(1 - 7 / 15)
    assert d["max_item_interactions"] == 2
    assert d["items_shared"] == pytest.approx(2 / 5)  # a and b
    assert d["test_items_trained"] == pytest.approx(1 / 3)  # u3's test item b (u1 trains on it)
    assert d["target_candidates"] == 2  # a and e: trained on, nobody's test item

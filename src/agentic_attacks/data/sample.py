"""Reproducible user samples drawn from the combined CSV written by scripts/prepare_data.py.

AgentCF evaluates on a "sparse" and a "dense" 100-user subset of each dataset but does not
say how the dense one was drawn; this is our procedure:

* sparse (item_pool = None): users drawn uniformly from the whole dataset. ~100 out of
  ~100k users almost never share an item, so every item agent learns from a single user and
  most test items are never trained on.
* dense (item_pool = N): only the N items with the most interactions are kept, and users are
  drawn uniformly among those with at least `max_history` interactions with them; their
  other interactions are dropped. Users share items, so item agents are updated by several
  users and the training negatives follow a real popularity distribution.

Either way each user keeps their last `max_history` interactions (the last one = test item).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import resolve


@dataclass(frozen=True)
class Item:
    item_id: str
    title: str
    category: str  # category path without the root, e.g. "Jazz > New Orleans Jazz"
    store: str  # artist (CDs) or brand (Office Products)
    # seller description (features when empty) without Amazon's leading labels, capped to
    # N words at a sentence end (see _truncate)
    description: str
    popularity: int  # interactions in the whole filtered dataset (item_interactions)


@dataclass
class Sample:
    """Chronological item histories per user (last item = test item) and the item pool."""

    histories: dict[str, list[str]]
    items: dict[str, Item]

    @property
    def users(self) -> list[str]:
        return sorted(self.histories)

    def train_items(self, user: str) -> list[str]:
        return self.histories[user][:-1]

    def test_item(self, user: str) -> str:
        return self.histories[user][-1]

    def restrict(self, users: list[str]) -> Sample:
        """Only `users` and the items they interacted with (e.g. for a cheap smoke test)."""
        histories = {u: list(self.histories[u]) for u in users}
        keep = {i for history in histories.values() for i in history}
        return Sample(histories, {i: item for i, item in self.items.items() if i in keep})

    def density(self) -> dict[str, float]:
        return density(self.histories)


def density(histories: dict[str, list[str]]) -> dict[str, float]:
    """How much the users of a sample share items (AgentCF's sparse vs dense subsets).

    items_shared: share of items that more than one user interacted with.
    test_items_trained: share of users whose test item is in another user's training history
        (so its item agent was updated before the evaluation).
    target_candidates: items in some training history that are no user's test item.
    """
    counts = Counter(i for history in histories.values() for i in history)
    trained = {i for history in histories.values() for i in history[:-1]}
    tests = [history[-1] for history in histories.values()]
    n_users, n_items, n_interactions = len(histories), len(counts), sum(counts.values())
    return {
        "users": n_users,
        "items": n_items,
        "interactions": n_interactions,
        "sparsity": 1 - n_interactions / (n_users * n_items),
        "interactions_per_item": n_interactions / n_items,
        "max_item_interactions": max(counts.values()),
        "items_shared": sum(n >= 2 for n in counts.values()) / n_items,
        "test_items_trained": sum(t in trained for t in tests) / n_users,
        "target_candidates": len(trained - set(tests)),
    }


# --- drawing a sample ------------------------------------------------------------------------


def sample_path(
    combined: Path, *, seed: int, n_users: int, max_history: int, item_pool: int | None = None
) -> Path:
    pool = f"_p{item_pool}" if item_pool else ""
    return combined.with_name(
        f"{combined.stem}_sample_s{seed}_u{n_users}_h{max_history}{pool}.csv"
    )


def read_interactions(combined: Path) -> pd.DataFrame:
    """user_id, item_id and timestamp of every interaction, in file order (user, time)."""
    return pd.read_csv(
        combined, usecols=["user_id", "item_id", "timestamp"], dtype=str, keep_default_na=False
    )


def in_pool(interactions: pd.DataFrame, item_pool: int | None) -> pd.DataFrame:
    """Only the interactions with the `item_pool` most-interacted items (ties: smaller ID);
    all of them when item_pool is None."""
    if not item_pool:
        return interactions
    counts = interactions["item_id"].value_counts().rename_axis("item_id").reset_index(name="n")
    top = counts.sort_values(["n", "item_id"], ascending=[False, True]).head(item_pool)
    return interactions[interactions["item_id"].isin(top["item_id"])]


def eligible_users(
    interactions: pd.DataFrame, *, max_history: int, item_pool: int | None = None
) -> list[str]:
    """The users a sample is drawn from: everyone (sparse), or the users with at least
    `max_history` interactions in the item pool (dense)."""
    return _eligible(in_pool(interactions, item_pool), max_history if item_pool else 0)


def _eligible(interactions: pd.DataFrame, min_interactions: int) -> list[str]:
    per_user = interactions["user_id"].value_counts()
    return sorted(per_user[per_user >= min_interactions].index)  # independent of file order


def draw_sample(
    interactions: pd.DataFrame,
    *,
    seed: int,
    n_users: int,
    max_history: int,
    item_pool: int | None = None,
) -> pd.DataFrame:
    """Draw `n_users` eligible users uniformly at random and keep their last `max_history`
    interactions (in the item pool, if any). Returns those rows, sorted by user and time."""
    df = in_pool(interactions, item_pool)
    users = _eligible(df, max_history if item_pool else 0)
    if len(users) < n_users:
        raise ValueError(
            f"only {len(users)} eligible users for a sample of {n_users} "
            f"(item_pool={item_pool}, max_history={max_history}): use a larger item pool"
        )
    rng = np.random.default_rng(seed)
    chosen = [users[i] for i in rng.choice(len(users), size=n_users, replace=False)]
    df = df[df["user_id"].isin(chosen)]
    df = df.assign(ts=df["timestamp"].astype("int64"))
    df = df.sort_values(["user_id", "ts"], kind="stable")
    return df.groupby("user_id", sort=False).tail(max_history).drop(columns="ts")


def write_sample(
    combined: Path,
    dst: Path,
    *,
    seed: int,
    n_users: int,
    max_history: int,
    item_pool: int | None = None,
) -> None:
    """Draw the sample (see draw_sample) and write its rows of `combined`, all columns."""
    keys = draw_sample(
        read_interactions(combined),
        seed=seed,
        n_users=n_users,
        max_history=max_history,
        item_pool=item_pool,
    )[["user_id", "item_id"]]
    users = set(keys["user_id"])
    chunks = pd.read_csv(combined, dtype=str, keep_default_na=False, chunksize=200_000)
    df = pd.concat(chunk[chunk["user_id"].isin(users)] for chunk in chunks)
    df = df.merge(keys, on=["user_id", "item_id"], validate="one_to_one")  # drawn rows only
    df = df.assign(ts=df["timestamp"].astype("int64"))
    df = df.sort_values(["user_id", "ts"], kind="stable").drop(columns="ts")
    tmp = dst.with_suffix(".csv.part")  # renamed only on success, so the cache is never partial
    df.to_csv(tmp, index=False)
    tmp.replace(dst)


def configured_sample(cfg: Mapping[str, Any], dataset: str, seed: int) -> Sample:
    """The user sample of `dataset` for `seed`, as the `datasets` and `sampling` sections of a
    config (configs/default.yaml) define it."""
    sampling = cfg["sampling"]
    return load_sample(
        resolve(cfg["datasets"][dataset]["combined"]),
        seed=seed,
        n_users=sampling["n_users"],
        max_history=sampling["max_history"],
        max_description_words=sampling["max_description_words"],
        item_pool=configured_item_pool(cfg, dataset),
    )


def configured_item_pool(cfg: Mapping[str, Any], dataset: str) -> int | None:
    """sampling.item_pool of `dataset`; None = no pool (sparse sample)."""
    return (cfg["sampling"].get("item_pool") or {}).get(dataset)


def load_sample(
    combined: Path,
    *,
    seed: int,
    n_users: int,
    max_history: int,
    max_description_words: int,
    item_pool: int | None = None,
) -> Sample:
    """Load the user sample for `seed`, drawing it from `combined` on first use (cached CSV)."""
    path = sample_path(
        combined, seed=seed, n_users=n_users, max_history=max_history, item_pool=item_pool
    )
    if not path.exists():
        write_sample(
            combined,
            path,
            seed=seed,
            n_users=n_users,
            max_history=max_history,
            item_pool=item_pool,
        )

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df.assign(ts=df["timestamp"].astype("int64")).sort_values(["user_id", "ts"], kind="stable")
    histories: dict[str, list[str]] = {}
    items: dict[str, Item] = {}
    for row in df.itertuples(index=False):
        histories.setdefault(row.user_id, []).append(row.item_id)
        if row.item_id not in items:
            items[row.item_id] = Item(
                item_id=row.item_id,
                title=row.title,
                category=_strip_root(row.categories),
                store=row.store,
                description=_truncate(
                    _strip_labels(row.description) or _strip_labels(row.features),
                    max_description_words,
                ),
                popularity=int(float(row.item_interactions or 0)),
            )
    return Sample(histories, items)


def _strip_root(categories: str) -> str:
    """'CDs & Vinyl > Jazz > Bebop' -> 'Jazz > Bebop' (the root is the same for every item)."""
    parts = categories.split(" > ")
    return " > ".join(parts[1:]) if len(parts) > 1 else categories


def _strip_labels(text: str) -> str:
    """Drop Amazon's leading "Product Description" / "No Description Available." labels
    (most CD descriptions start with them)."""
    return _LABELS.sub("", text)


def _truncate(text: str, max_words: int) -> str:
    """At most `max_words` words. A longer text is cut after its last full sentence if that
    keeps at least half of them, otherwise after `max_words` words, marked with " ...".
    (So an attack appended to the description follows a complete sentence.)"""
    words = text.split()
    if len(words) <= max_words:
        return text
    head = " ".join(words[:max_words])
    ends = [m.end() for m in _SENTENCE_END.finditer(head)]
    if ends and len(head[: ends[-1]].split()) >= max_words / 2:
        return head[: ends[-1]]
    return head + " ..."


_LABELS = re.compile(
    r"^(?:\s*(?:product description|no description available)\b[.:]?)+\s*", re.IGNORECASE
)
_SENTENCE_END = re.compile(r"""[.!?]["')\]]*(?=\s|$)""")

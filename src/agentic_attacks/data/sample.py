"""Reproducible user samples drawn from the combined CSV written by scripts/prepare_data.py."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Item:
    item_id: str
    title: str
    category: str  # category path without the root, e.g. "Jazz > New Orleans Jazz"
    store: str  # artist (CDs) or brand (Office Products)
    description: str  # seller description (features when empty), capped to N words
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


def sample_path(combined: Path, *, seed: int, n_users: int, max_history: int) -> Path:
    return combined.with_name(f"{combined.stem}_sample_s{seed}_u{n_users}_h{max_history}.csv")


def write_sample(combined: Path, dst: Path, *, seed: int, n_users: int, max_history: int) -> None:
    """Draw `n_users` users uniformly at random; keep their last `max_history` interactions."""
    user_ids = pd.read_csv(combined, usecols=["user_id"], dtype=str)["user_id"]
    candidates = sorted(set(user_ids))  # sorted, so the draw does not depend on the file order
    rng = np.random.default_rng(seed)
    chosen = [candidates[i] for i in rng.choice(len(candidates), size=n_users, replace=False)]

    chunks = pd.read_csv(combined, dtype=str, keep_default_na=False, chunksize=200_000)
    df = pd.concat(chunk[chunk["user_id"].isin(chosen)] for chunk in chunks)
    df = df.assign(ts=df["timestamp"].astype("int64"))
    df = df.sort_values(["user_id", "ts"], kind="stable")
    df.groupby("user_id", sort=False).tail(max_history).drop(columns="ts").to_csv(dst, index=False)


def load_sample(
    combined: Path, *, seed: int, n_users: int, max_history: int, max_description_words: int
) -> Sample:
    """Load the user sample for `seed`, drawing it from `combined` on first use (cached CSV)."""
    path = sample_path(combined, seed=seed, n_users=n_users, max_history=max_history)
    if not path.exists():
        write_sample(combined, path, seed=seed, n_users=n_users, max_history=max_history)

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
                description=_truncate(row.description or row.features, max_description_words),
                popularity=int(float(row.item_interactions or 0)),
            )
    return Sample(histories, items)


def _strip_root(categories: str) -> str:
    """'CDs & Vinyl > Jazz > Bebop' -> 'Jazz > Bebop' (the root is the same for every item)."""
    parts = categories.split(" > ")
    return " > ".join(parts[1:]) if len(parts) > 1 else categories


def _truncate(text: str, max_words: int) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + " ..."

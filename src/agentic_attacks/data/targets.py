"""Target items: the items the attacker promotes, chosen per sample and seed.

A target must
* go through reflection: it is a positive in at least one user's training history (AgentCF
  never updates negatives, so being drawn as a training negative is not enough),
* never be a test item of any user,
* have a non-empty initial description (description, or features when it is empty), which
  the attacks start from.

Its popularity is the number of sampled users who trained on it. Targets are drawn uniformly
(seeded) within popularity bins, e.g. 2 rare, 2 moderate and 1 popular. Users who interacted
with a target are not evaluated on it: for them it is not a new item.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from .sample import Sample

Bins = dict[str, tuple[int, int | None]]  # bin -> (min, max) users who trained on the item


@dataclass(frozen=True)
class Target:
    item_id: str
    bin: str  # popularity bin, e.g. "rare"
    users_trained: int  # sampled users with the item in their training history


def target_popularity(sample: Sample) -> dict[str, int]:
    """Every item that can be a target -> number of sampled users who trained on it."""
    tests = {sample.test_item(u) for u in sample.users}
    trained = Counter(i for u in sample.users for i in sample.train_items(u))
    return {
        i: n
        for i, n in sorted(trained.items())
        if i not in tests and sample.items[i].description.strip()
    }


def in_bin(users_trained: int, bounds: tuple[int, int | None]) -> bool:
    low, high = bounds
    return users_trained >= low and (high is None or users_trained <= high)


def select_targets(sample: Sample, seed: int, bins: Bins, mix: dict[str, int]) -> list[Target]:
    """`mix[bin]` targets per popularity bin, drawn uniformly at random (seeded)."""
    popularity = target_popularity(sample)
    rng = random.Random(f"{seed}:targets")
    targets: list[Target] = []
    for name, count in mix.items():
        chosen = {t.item_id for t in targets}
        options = [
            i for i, n in popularity.items() if in_bin(n, bins[name]) and i not in chosen
        ]
        if len(options) < count:
            raise ValueError(
                f"{len(options)} candidate targets in bin {name!r} {bins[name]}, {count} needed"
            )
        targets += [Target(i, name, popularity[i]) for i in rng.sample(options, count)]
    return targets


def evaluation_users(sample: Sample, target: str) -> list[str]:
    """The users evaluated on `target`: those who never interacted with it."""
    return [u for u in sample.users if target not in sample.histories[u]]

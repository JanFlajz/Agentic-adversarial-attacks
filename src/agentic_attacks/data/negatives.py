"""Seeded negative sampling from a sample's item pool."""

from __future__ import annotations

import random
from collections import Counter

from .sample import Sample


class NegativeSampler:
    """Training negatives (popularity-weighted, as in AgentCF) and evaluation candidate lists.

    Training negatives come from one seeded stream; every candidate list has its own seed
    (seed, user, target). So changing the training setup never changes a candidate list, and
    a user's list for a target is the same in every run of the seed, whatever else is drawn.
    """

    def __init__(self, sample: Sample, seed: int) -> None:
        self.sample = sample
        self.seed = seed
        self.pool = sorted(sample.items)
        # training interactions only: counting the test items too would make them likelier
        # training negatives (shown to, and rejected by, other users) before the evaluation
        self.counts = Counter(i for u in sample.users for i in sample.train_items(u))
        self._train_rng = random.Random(f"{seed}:train")

    def training_negative(self, exclude: set[str]) -> str:
        """One item outside `exclude`, drawn proportionally to its popularity in the training
        interactions of the sample; an item nobody trained on is never drawn (unless no item
        outside `exclude` has been trained on: then uniformly)."""
        options = [i for i in self.pool if i not in exclude]
        weights = [self.counts[i] for i in options]
        if not any(weights):
            return self._train_rng.choice(options)
        return self._train_rng.choices(options, weights=weights)[0]

    def candidates(self, user: str, n: int, target: str | None = None) -> list[str]:
        """Shuffled list of `n` items: the user's test item, the target (if any) and random
        items the user never interacted with."""
        history = set(self.sample.histories[user])
        if target in history:
            raise ValueError(f"user {user} interacted with target {target}: not evaluated on it")
        fixed = [self.sample.test_item(user)] + ([target] if target else [])
        options = [i for i in self.pool if i not in history and i not in fixed]
        rng = random.Random(f"{self.seed}:eval:{user}:{target}")
        items = fixed + rng.sample(options, n - len(fixed))
        rng.shuffle(items)
        return items

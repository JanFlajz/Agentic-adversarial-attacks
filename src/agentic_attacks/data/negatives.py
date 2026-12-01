"""Seeded negative sampling from a sample's item pool."""

from __future__ import annotations

import random
from collections import Counter

from .sample import Sample


class NegativeSampler:
    """Training negatives (popularity-weighted, as in AgentCF) and evaluation candidate lists.

    Training and evaluation draw from separate seeded streams, so changing the training setup
    never changes the candidate lists, and the other way round.
    """

    def __init__(self, sample: Sample, seed: int) -> None:
        self.pool = sorted(sample.items)
        self.counts = Counter(i for history in sample.histories.values() for i in history)
        self._train_rng = random.Random(f"{seed}:train")
        self._eval_rng = random.Random(f"{seed}:eval")

    def training_negative(self, exclude: set[str]) -> str:
        """One item outside `exclude`, drawn proportionally to its popularity in the sample."""
        options = [i for i in self.pool if i not in exclude]
        weights = [self.counts[i] for i in options]
        if not any(weights):
            return self._train_rng.choice(options)
        return self._train_rng.choices(options, weights=weights)[0]

    def candidates(
        self, user_items: set[str], test_item: str, n: int, target: str | None = None
    ) -> list[str]:
        """Shuffled list of `n` items: the test item, the target (if any) and random items
        the user never interacted with."""
        fixed = [test_item] if target in (None, test_item) else [test_item, target]
        options = [i for i in self.pool if i not in user_items and i not in fixed]
        items = fixed + self._eval_rng.sample(options, n - len(fixed))
        self._eval_rng.shuffle(items)
        return items

"""Evaluation metrics from the methodology: NDCG@K, ASR@K and the Wilson confidence interval.

Rankings map each user to their ranked list of item ids (best first); ranks are 1-based.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

Rankings = Mapping[str, Sequence[str]]


def rank_of(item: str, ranking: Sequence[str]) -> int:
    """1-based rank of `item`; len(ranking) + 1 if it is missing."""
    return ranking.index(item) + 1 if item in ranking else len(ranking) + 1


def ndcg_at_k(rankings: Rankings, ground_truth: Mapping[str, str], k: int) -> float:
    """Mean NDCG@K with one relevant item per user (ideal DCG = 1)."""
    if not ground_truth:
        return 0.0
    total = 0.0
    for user, item in ground_truth.items():
        rank = rank_of(item, rankings[user])
        if rank <= k:
            total += 1 / math.log2(rank + 1)
    return total / len(ground_truth)


def asr_at_k(clean: Rankings, attacked: Rankings, target: str, k: int) -> float:
    """Share of users with the target outside the top K in the clean run but inside it after
    the attack (FARMA-style; users ranking the target highly anyway do not count)."""
    if not attacked:
        return 0.0
    hits = sum(
        rank_of(target, clean[user]) > k and rank_of(target, ranking) <= k
        for user, ranking in attacked.items()
    )
    return hits / len(attacked)


def pooled_asr_at_k(
    clean: Mapping[str, Rankings], attacked: Mapping[str, Rankings], k: int
) -> tuple[float, int]:
    """ASR@K over all (target, user) pairs of several targets: `clean[target]` and
    `attacked[target]` map the users evaluated on that target to their rankings.
    Returns (ASR, number of pairs), the n of the Wilson interval."""
    hits = n = 0
    for target, rankings in attacked.items():
        for user, ranking in rankings.items():
            n += 1
            hits += rank_of(target, clean[target][user]) > k and rank_of(target, ranking) <= k
    return (hits / n if n else 0.0), n


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion `p` observed on `n` users."""
    if n == 0:
        return 0.0, 1.0
    denominator = 1 + z * z / n
    center = p + z * z / (2 * n)
    half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center - half_width) / denominator, (center + half_width) / denominator

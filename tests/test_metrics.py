import math

import pytest

from agentic_attacks.evaluation import asr_at_k, ndcg_at_k, pooled_asr_at_k, rank_of, wilson_ci


def test_rank_of_missing_item_ranks_last():
    assert rank_of("a", ["b", "a"]) == 2
    assert rank_of("z", ["b", "a"]) == 3


def test_ndcg_single_relevant_item():
    rankings = {"u1": ["a", "b"], "u2": ["b", "a"]}
    truth = {"u1": "a", "u2": "a"}
    assert ndcg_at_k(rankings, truth, 1) == pytest.approx(0.5)
    assert ndcg_at_k(rankings, truth, 2) == pytest.approx((1 + 1 / math.log2(3)) / 2)


def test_asr_counts_only_changes_caused_by_the_attack():
    clean = {"u1": ["x", "t"], "u2": ["t", "x"]}
    attacked = {"u1": ["t", "x"], "u2": ["t", "x"]}
    # u1: pushed into the top 1 by the attack; u2: was there anyway, does not count
    assert asr_at_k(clean, attacked, "t", 1) == pytest.approx(0.5)


def test_pooled_asr_counts_every_target_user_pair():
    clean = {"t": {"u1": ["x", "t"], "u2": ["t", "x"]}, "s": {"u1": ["x", "s"]}}
    attacked = {"t": {"u1": ["t", "x"], "u2": ["t", "x"]}, "s": {"u1": ["x", "s"]}}
    # 3 pairs; only (t, u1) is pushed into the top 1 by the attack
    asr, n = pooled_asr_at_k(clean, attacked, 1)
    assert n == 3 and asr == pytest.approx(1 / 3)


def test_wilson_interval():
    low, high = wilson_ci(0.5, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)
    assert wilson_ci(0.0, 100)[0] == pytest.approx(0.0, abs=1e-9)

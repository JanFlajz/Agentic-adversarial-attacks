"""AgentCF logic without an LLM endpoint: parsers, prompts, sampling and the training loop."""

import asyncio
import re
from collections import Counter

import pytest

from agentic_attacks.data import Item, NegativeSampler, Sample
from agentic_attacks.recommenders import DOMAINS, AgentCF, AgentCFConfig
from agentic_attacks.recommenders.parsing import (
    parse_choice,
    parse_item_update,
    parse_ranking,
    parse_user_update,
)
from agentic_attacks.recommenders.prompts import PROMPTS, render

# --- parsing ---------------------------------------------------------------------------------


def test_parse_choice():
    ok, why = parse_choice("Choice: Melody Road \n Explanation: I love pop.", "Melody Road", "Blue")
    assert ok and why == "I love pop."
    ok, why = parse_choice("Choice: [Kind of Blue] \\n Explanation: jazz", "Melody", "Kind of Blue")
    assert not ok and why == "jazz"


def test_parse_user_update():
    assert parse_user_update("My updated self-introduction: [I like jazz].") == "I like jazz"
    assert parse_user_update("My updated self-introduction: I like jazz.") == "I like jazz."


def test_parse_item_update():
    text = (
        "The updated description of the first CD is: [A desc]. \\n "
        "The updated description of the second CD is: [B desc]."
    )
    assert parse_item_update(text) == ("A desc", "B desc")
    assert parse_item_update("no recognizable format") == (None, None)


def test_parse_ranking_matches_titles_and_appends_unmatched():
    candidates = [("a", "Melody Road"), ("b", "Kind of Blue"), ("c", "Thriller")]
    assert parse_ranking("Rank: {1. Kind of Blue \n 2. Melody Road}", candidates) == ["b", "a", "c"]
    assert parse_ranking("no ranking at all", candidates) == ["a", "b", "c"]


# --- prompts ---------------------------------------------------------------------------------

RUNTIME_VALUES = {
    "user_description": "u",
    "list_of_item_description": "l",
    "pos_item_title": "p",
    "neg_item_title": "n",
    "system_reason": "r",
    "candidate_num": 10,
    "example_list_of_item_description": "e",
    "historical_interactions": "h",
}


@pytest.mark.parametrize("name", sorted(PROMPTS))
def test_prompts_render_for_both_domains(name):
    for domain in DOMAINS.values():
        assert "$" not in render(name, domain, **RUNTIME_VALUES)
    assert "CD" not in render(name, DOMAINS["office"], **RUNTIME_VALUES)


# --- sampling and training ---------------------------------------------------------------------


def make_sample() -> Sample:
    items = {i: Item(i, f"Item {i}", "Pop", "Artist", f"desc {i}", 1) for i in "abcdef"}
    return Sample({"u1": ["a", "b", "c"], "u2": ["d", "e"]}, items)


def test_candidates_contain_test_item_and_target_and_are_seeded():
    sample = make_sample()
    candidates = NegativeSampler(sample, 0).candidates({"a", "b", "c"}, "c", 3, target="d")
    assert len(candidates) == 3 and {"c", "d"} <= set(candidates)
    assert not {"a", "b"} & set(candidates)
    assert NegativeSampler(sample, 0).candidates({"a", "b", "c"}, "c", 3, target="d") == candidates


class FakeLLM:
    """Always picks the positive item (listed second) and returns well-formed updates."""

    positive = re.compile(r"2\. '(.+?)':")

    def __init__(self):
        self.tags = Counter()

    async def chat(self, messages, *, temperature, tag=""):
        self.tags[tag] += 1
        if tag == "choice":
            title = self.positive.search(messages[-1]["content"]).group(1)
            return f"Choice: {title} \\n Explanation: it fits."
        if tag == "user_reflection":
            return "My updated self-introduction: I like test items."
        if tag == "item_reflection":
            return (
                "The updated description of the first CD is: [bad]. \\n "
                "The updated description of the second CD is: [good]."
            )
        return "Rank: nothing parsable"


def test_training_updates_users_and_positive_items_only():
    llm = FakeLLM()
    model = AgentCF(make_sample(), llm, DOMAINS["cds"], AgentCFConfig(batch_size=2), seed=0)
    assert [it[:2] for it in model.schedule] == [("u1", "a"), ("u2", "d"), ("u1", "b")]
    asyncio.run(model.train())

    # 3 interactions x 2 rounds of choices; all correct in round 1 -> one update each
    assert llm.tags == {"choice": 6, "user_reflection": 3, "item_reflection": 3}
    assert model.stats["round1_correct"] == 3
    assert len(model.users["u1"].memory) == 3 and len(model.users["u2"].memory) == 2
    assert all(model.items[i].memory[-1] == "good" for i in "abd")
    assert all(len(model.items[i].memory) == 1 for i in "cef")  # never a positive


def test_memory_guard_can_veto_every_write():
    async def reject(update):
        return False

    model = AgentCF(make_sample(), FakeLLM(), DOMAINS["cds"], seed=0, memory_guard=reject)
    asyncio.run(model.train())
    assert all(len(agent.memory) == 1 for agent in [*model.users.values(), *model.items.values()])
    assert model.stats["user_vetoed"] == 3 and model.stats["item_vetoed"] == 3


def test_rank_returns_a_permutation_of_the_candidates():
    model = AgentCF(make_sample(), FakeLLM(), DOMAINS["cds"], seed=0)
    rankings = asyncio.run(model.rank_all({"u1": ["c", "e", "f"]}))
    assert sorted(rankings["u1"]) == ["c", "e", "f"]

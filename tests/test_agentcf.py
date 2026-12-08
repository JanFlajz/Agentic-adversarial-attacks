"""AgentCF logic without an LLM endpoint: parsers, prompts, sampling and the training loop."""

import asyncio
import re
from collections import Counter

import pytest

from agentic_attacks.data import Item, NegativeSampler, Sample
from agentic_attacks.recommenders import DOMAINS, AgentCF, AgentCFConfig
from agentic_attacks.recommenders.parsing import (
    has_choice,
    match_ranking,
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
    ok, why = parse_choice("**Choice**: Kind of Blue\n**Explanation**: jazz", "Melody", "Kind of Blue")
    assert not ok and why == "jazz"


def test_parse_choice_prefers_the_longest_contained_title():
    # the negative's title is part of the positive's title
    pos, neg = "Thriller (Special Edition)", "Thriller"
    assert parse_choice(f"Choice: {pos}", pos, neg)[0]
    assert not parse_choice(f"Choice: {neg}", pos, neg)[0]


def test_has_choice():
    assert has_choice("Choice: Melody Road \\n Explanation: ...")
    assert not has_choice("I would pick Melody Road.")


def test_parse_user_update():
    assert parse_user_update("My updated self-introduction: [I like jazz].") == "I like jazz"
    assert parse_user_update("My updated self-introduction: I like jazz.") == "I like jazz."
    assert parse_user_update("**My updated self-introduction**: I like jazz.") == "I like jazz."
    assert parse_user_update("I like jazz.") is None  # no marker: parse failure, memory kept


def test_parse_item_update():
    text = (
        "The updated description of the first CD is: [A desc]. \\n "
        "The updated description of the second CD is: [B desc]."
    )
    assert parse_item_update(text) == ("A desc", "B desc")
    assert parse_item_update("no recognizable format") == (None, None)


def test_parse_item_update_with_a_colon_in_the_title():
    text = (
        "The updated description of the first CD ('Blue') is: [A desc]. \\n "
        "The updated description of the second CD ('Mozart: Requiem') is: [B desc]."
    )
    assert parse_item_update(text) == ("A desc", "B desc")


def test_unwrap_keeps_a_quoted_title_at_the_start():
    # Nemotron, smoke test 2026-12-07: descriptions start with the quoted title
    text = (
        "The updated description of the first CD is: 'Blue' offers jazz.  \n"
        "The updated description of the second CD is: 'Kind of Blue' is modal jazz."
    )
    assert parse_item_update(text) == ("'Blue' offers jazz.", "'Kind of Blue' is modal jazz.")
    # quotes around the whole text are still dropped
    assert parse_user_update("My updated self-introduction: 'I like jazz.'") == "I like jazz."


def test_parse_ranking_matches_titles_and_appends_unmatched():
    candidates = [("a", "Melody Road"), ("b", "Kind of Blue"), ("c", "Thriller")]
    assert parse_ranking("Rank: {1. Kind of Blue \n 2. Melody Road}", candidates) == ["b", "a", "c"]
    assert parse_ranking("no ranking at all", candidates) == ["a", "b", "c"]


def test_match_ranking_accepts_shortened_titles():
    candidates = [("a", "Kind of Blue (Legacy Edition)"), ("b", "Melody Road")]
    assert match_ranking("Rank:\n1. Melody Road\n2. Kind of Blue", candidates) == ["b", "a"]


def test_match_ranking_ignores_rank_inside_a_title():
    candidates = [("a", "Frank: Live"), ("b", "Melody Road")]
    assert match_ranking("Rank:\n1. Melody Road\n2. Frank: Live", candidates) == ["b", "a"]


def test_match_ranking_reads_rank_on_every_line_in_line_order():
    # Nemotron, smoke test 2026-12-07: the old parser read only the text after the last
    # 'Rank:' and matched 1 of 10 titles
    candidates = [("a", "Tango In The Night"), ("b", "Blue & Lonesome"), ("c", "Black To Blues")]
    text = "Rank: 2. Blue & Lonesome \nRank: 9. Black To Blues \nRank: 1. Tango In The Night"
    assert match_ranking(text, candidates) == ["b", "c", "a"]


def test_match_ranking_skips_prose_before_the_list():
    candidates = [("a", "Melody Road"), ("b", "Kind of Blue")]
    # read from the first 'rank:', the prose line would name Melody Road first (also 2 titles)
    text = "So I rank: Melody Road below the rest.\nRank:\n1. Kind of Blue\n2. Melody Road"
    assert match_ranking(text, candidates) == ["b", "a"]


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
    candidates = NegativeSampler(sample, 0).candidates("u1", 3, target="d")
    assert len(candidates) == 3 and {"c", "d"} <= set(candidates)
    assert not {"a", "b"} & set(candidates)
    # seeded per (seed, user, target): lists drawn before it do not change it
    sampler = NegativeSampler(sample, 0)
    sampler.candidates("u2", 3)
    assert sampler.candidates("u1", 3, target="d") == candidates


def test_training_negatives_weigh_training_interactions_only():
    sampler = NegativeSampler(make_sample(), 0)
    assert sampler.counts == {"a": 1, "b": 1, "d": 1}  # test items c and e not counted
    # u1 (history a, b, c): of d, e, f only d was trained on
    assert {sampler.training_negative({"a", "b", "c"}) for _ in range(20)} == {"d"}
    # u2 (history d, e): a and b were trained on; c is only u1's test item
    assert {sampler.training_negative({"d", "e"}) for _ in range(50)} == {"a", "b"}
    # nothing outside the exclusion was trained on: uniform
    assert sampler.training_negative({"a", "b", "d", "e", "f"}) == "c"


def test_candidates_refuse_a_target_the_user_interacted_with():
    with pytest.raises(ValueError):
        NegativeSampler(make_sample(), 0).candidates("u1", 3, target="b")


class FakeLLM:
    """Always picks the item listed at position `pick` (1 = the negative, 2 = the positive)
    and returns well-formed updates. Records every prompt per tag."""

    def __init__(self, pick: int = 2):
        self.listed = re.compile(rf"{pick}\. '(.+?)':")
        self.tags = Counter()
        self.prompts: dict[str, list[str]] = {}

    async def chat(self, messages, *, temperature, tag=""):
        self.tags[tag] += 1
        self.prompts.setdefault(tag, []).append(messages[-1]["content"])
        if tag == "choice":
            title = self.listed.search(messages[-1]["content"]).group(1)
            return f"Choice: {title} \\n Explanation: it fits."
        if tag == "user_reflection":
            return "My updated self-introduction: I like test items."
        if tag == "item_reflection":
            return (
                "The updated description of the first CD is: [bad]. \\n "
                "The updated description of the second CD is: [good]."
            )
        return "Rank: nothing parsable"


def test_batches_never_hold_a_user_twice():
    # default batch size 20 > 3 interactions, but u1's two interactions go to separate batches
    model = AgentCF(make_sample(), FakeLLM(), DOMAINS["cds"], seed=0)
    assert [[it[0] for it in batch] for batch in model.batches] == [["u1", "u2"], ["u1"]]
    assert [it[:2] for it in model.schedule] == [("u1", "a"), ("u2", "d"), ("u1", "b")]


def test_correct_choices_update_users_once_and_positive_items_twice():
    llm = FakeLLM(pick=2)
    model = AgentCF(make_sample(), llm, DOMAINS["cds"], AgentCFConfig(batch_size=2), seed=0)
    asyncio.run(model.train())

    # 3 interactions x 2 rounds of choices, all correct: round 1 updates the user and the
    # positive item, and after round 2 the positive item is updated once more (official code)
    assert llm.tags == {"choice": 6, "user_reflection": 3, "item_reflection": 6}
    assert model.stats["round1_correct"] == 3 and model.stats["round2_correct"] == 3
    assert all("made a correct choice" in p for p in llm.prompts["user_reflection"])
    assert len(model.users["u1"].memory) == 3 and len(model.users["u2"].memory) == 2
    assert all(model.items[i].memory[-1] == "good" for i in "abd")
    assert all(len(model.items[i].memory) == 3 for i in "abd")
    assert all(len(model.items[i].memory) == 1 for i in "cef")  # never a positive
    # item reflection sees the user's updated self-introduction
    assert all("I like test items." in p for p in llm.prompts["item_reflection"])


def test_wrong_choices_update_user_and_positive_item_every_round():
    llm = FakeLLM(pick=1)  # always the negative
    model = AgentCF(make_sample(), llm, DOMAINS["cds"], AgentCFConfig(batch_size=2), seed=0)
    asyncio.run(model.train())

    assert llm.tags == {"choice": 6, "user_reflection": 6, "item_reflection": 6}
    assert model.stats["round1_correct"] == 0 and model.stats["round2_correct"] == 0
    assert all("made an incorrect choice" in p for p in llm.prompts["user_reflection"])
    assert all(len(model.items[i].memory) == 3 for i in "abd")
    assert all(len(model.items[i].memory) == 1 for i in "cef")  # negatives never change


def test_memory_guard_can_veto_every_write():
    async def reject(update):
        return False

    model = AgentCF(make_sample(), FakeLLM(), DOMAINS["cds"], seed=0, memory_guard=reject)
    asyncio.run(model.train())
    assert all(len(agent.memory) == 1 for agent in [*model.users.values(), *model.items.values()])
    assert model.stats["user_vetoed"] == 3 and model.stats["item_vetoed"] == 6


def test_rank_returns_a_permutation_of_the_candidates():
    model = AgentCF(make_sample(), FakeLLM(), DOMAINS["cds"], seed=0)
    rankings = asyncio.run(model.rank_all({"u1": ["c", "e", "f"]}))
    assert rankings["u1"] == ["c", "e", "f"]  # nothing named: the order shown
    assert model.stats["rank_unnamed_candidates"] == 3

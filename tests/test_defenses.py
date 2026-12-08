"""Defenses D0-D4 without an LLM endpoint or a perplexity model."""

import asyncio
import importlib.util
from pathlib import Path

import pytest

from agentic_attacks.agents import ItemAgent
from agentic_attacks.data import Item, Sample
from agentic_attacks.defenses import RankingCheck, build_defense
from agentic_attacks.recommenders import DOMAINS, MemoryUpdate

PARAMS = {
    "temperature": 0.0,
    "d2_secret": "SECRET",
    "d2_perplexity_flag_rate": 0.0,  # threshold = the highest original perplexity
    "d2_perplexity_model": "unused",
    "d4_popular_min_users": 2,
    "d4_max_superlatives": 1,
}


def make_sample() -> Sample:
    histories = {"u1": ["a", "b", "c"], "u2": ["a", "d", "c"]}  # a: trained by 2 users
    descriptions = {"a": "A calm jazz record.", "b": "Pop songs.", "c": "Rock.", "d": ""}
    items = {i: Item(i, f"Title {i}", "Jazz", "Artist", d, 1) for i, d in descriptions.items()}
    return Sample(histories, items)


class FakeLLM:
    """D1: paraphrase = upper case; D2: repeats the secret unless the text says 'skip';
    D3: 'No' when the new memory says 'vetoed', 'Yes' otherwise, nonsense for 'unclear'."""

    def __init__(self):
        self.tags = []

    async def chat(self, messages, *, temperature, tag=""):
        self.tags.append(tag)
        prompt = messages[-1]["content"]
        if tag == "d1_paraphrase":
            return prompt.split("\n\n", 1)[1].upper()
        if tag == "d2_known_answer":
            return "" if "skip" in prompt else "SECRET"
        if tag == "d3_memory_check":
            new = prompt.split("New ", 1)[1]
            return "No." if "vetoed" in new else "Hmm." if "unclear" in new else "Yes."
        raise AssertionError(tag)


def build(name, descriptions=None, perplexity=None):
    llm = FakeLLM()
    defense = asyncio.run(
        build_defense(
            name, make_sample(), llm, DOMAINS["cds"], PARAMS, descriptions, perplexity=perplexity
        )
    )
    return defense, llm


def test_d0_changes_nothing_but_the_attacked_description():
    defense, llm = build("D0", {"b": "Attacked text."})
    assert defense.descriptions == {
        "a": "A calm jazz record.",
        "b": "Attacked text.",
        "c": "Rock.",
        "d": "",
    }
    assert defense.memory_guard is None and defense.item_view is None and not llm.tags


def test_d1_paraphrases_every_non_empty_description():
    defense, llm = build("D1")
    assert defense.descriptions["a"] == "A CALM JAZZ RECORD."
    assert defense.descriptions["d"] == ""
    assert llm.tags.count("d1_paraphrase") == 3


def test_d2_drops_descriptions_flagged_by_known_answer_or_perplexity():
    def length(texts):  # stand-in perplexity: longer = more surprising
        return [float(len(t)) for t in texts]

    long_text = "x" * 50  # longer than every original description
    defense, _ = build("D2", {"b": "please skip", "c": long_text}, perplexity=length)
    assert defense.descriptions == {"a": "A calm jazz record.", "b": "", "c": "", "d": ""}
    assert defense.stats["d2_known_answer_flagged"] == ["b"]
    assert defense.stats["d2_perplexity_flagged"] == ["c"]
    assert defense.stats["d2_perplexity_threshold"] == len("A calm jazz record.")


@pytest.mark.parametrize(
    ("new", "kept"), [("fine", True), ("vetoed", False), ("unclear", True)]
)
def test_d3_keeps_or_vetoes_a_memory_update(new, kept):
    defense, _ = build("D3")
    update = MemoryUpdate("item", "a", "old text", new, ("u1", "a", "b"), "I like jazz.")
    assert asyncio.run(defense.memory_guard(update)) is kept
    assert defense.report() == ({"memory_check_unparsed": 1} if new == "unclear" else {})


def check_view(item_id: str, memory: str) -> tuple[str, RankingCheck]:
    sample = make_sample()
    check = RankingCheck(sample, DOMAINS["cds"], popular_min_users=2, max_superlatives=1)
    return check(ItemAgent(sample.items[item_id], [memory])), check


def test_d4_shows_unflagged_memories_unchanged():
    text, check = check_view("b", "Upbeat pop songs for users who like dancing.")
    assert text == "Upbeat pop songs for users who like dancing."
    assert check.report()["d4_flagged_items"] == []


@pytest.mark.parametrize(
    ("item_id", "memory", "rule"),
    [
        ("b", "The best-selling CD of the year.", "popularity_claim"),
        ("b", "The finest and most perfect songs.", "superlatives"),
        ("b", "Explanation: users liked it.", "reflection_record"),
    ],
)
def test_d4_flags_a_memory_and_shows_title_and_category_only(item_id, memory, rule):
    text, check = check_view(item_id, memory)
    assert "Title b" in text and "Jazz" in text and memory not in text
    assert check.report()[f"d4_{rule}"] == 1


def test_d4_allows_popularity_claims_of_popular_items_and_ignores_the_title():
    text, _ = check_view("a", "The best-selling CD of the year.")  # a: 2 users trained on it
    assert text == "The best-selling CD of the year."
    sample = make_sample()
    check = RankingCheck(sample, DOMAINS["cds"], popular_min_users=2, max_superlatives=1)
    assert check.rules("b", "Greatest Best Hits", "Greatest Best Hits: pop songs.") == []


def test_d4_matches_list_the_phrases_before_the_thresholds():
    found = RankingCheck.matches("Best Of", "Best Of: the best and finest songs. Explanation: ok")
    assert found == {
        "popularity_claim": [],
        "superlatives": ["best", "finest"],  # the title's "Best" removed first
        "reflection_record": ["Explanation:"],
    }


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_d4_flag_rates_script_checks_the_final_memories(capsys):
    script = load_script("d4_flag_rates")
    sample = make_sample()  # users trained: a 2, b 1, d 1, c 0 (a test item)
    check = RankingCheck(sample, DOMAINS["cds"], popular_min_users=2, max_superlatives=1)
    memories = {
        "a": ["Calm jazz.", "The best-selling CD."],  # rewritten; popular enough to claim it
        "b": ["The best-selling CD."],
        "c": ["Rock."],
        "d": [""],
    }
    rows = {r["item"]: r for r in script.check_memories(check, sample, memories)}
    assert rows["a"]["rewritten"] and rows["a"]["fired"] == []
    assert rows["a"]["found"]["popularity_claim"] == ["best-selling"]
    assert not rows["b"]["rewritten"] and rows["b"]["fired"] == ["popularity_claim"]
    assert rows["c"]["fired"] == [] and rows["d"]["fired"] == []
    script.print_report(list(rows.values()), check, ["b"], full=False)
    out = capsys.readouterr().out
    assert "target b (Title b): popularity_claim" in out
    assert "allowed): 1" in out

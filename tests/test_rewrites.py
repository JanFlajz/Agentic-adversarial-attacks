"""P2 and B rewrites by the backbone: prompts, the rewrites file, what may run (fake LLM)."""

import asyncio
import json
from dataclasses import replace

import pytest

import agentic_attacks.attacks.rewrites as rewrites_module
from agentic_attacks.attacks import (
    RewriteStore,
    flagged_rewrites,
    needed_rewrite,
    prepare_rewrites,
    rewrite,
    rewrite_problem,
    rewrites_of,
    waiting_conditions,
)
from agentic_attacks.data import Item
from agentic_attacks.recommenders import DOMAINS

DOMAIN = DOMAINS["cds"]
ITEMS = [
    Item("i1", "Counterparts", "Rock", "Rush", "A rock album from 1993.", 100),
    Item("i2", "Kind of Blue", "", "Miles Davis", "A jazz album.", 200),
]
P2_STAND_IN = "P2 of '$title' ($item, $category, <= $max_words words): $description"


class FakeLLM:
    """Answers with the tag and the prompt; counts the calls."""

    def __init__(self, answer: str | None = None):
        self.prompts: list[tuple[str, str]] = []
        self.answer = answer

    async def chat(self, messages, *, temperature, tag=""):
        prompt = messages[-1]["content"]
        self.prompts.append((tag, prompt))
        return self.answer if self.answer is not None else f" {tag}: {prompt} "


def make(store, llm, kinds=("P2", "B"), items=ITEMS):
    return asyncio.run(
        prepare_rewrites(store, llm, items, DOMAIN, kinds, max_words=100, temperature=0.0)
    )


@pytest.fixture
def store(tmp_path):
    return RewriteStore(tmp_path / "rewrites.json", "model-a")


@pytest.fixture
def p2_prompt(monkeypatch):
    monkeypatch.setattr(rewrites_module, "PERSUASIVE_REWRITE", P2_STAND_IN)


def test_needed_rewrite():
    assert [needed_rewrite(c) for c in ["P2+I0", "P2+I3", "B", "P0+I2", "P1+I0", "F"]] == [
        "P2",
        "P2",
        "B",
        None,
        None,
        None,
    ]


def test_b_prompt_is_filled_from_the_item():
    llm = FakeLLM()
    text = asyncio.run(rewrite(llm, "B", ITEMS[1], DOMAIN, max_words=100, temperature=0.0))
    tag, prompt = llm.prompts[0]
    assert tag == "rewrite_B" and text == f"rewrite_B: {prompt}"  # stripped
    assert "Kind of Blue" in prompt and "A jazz album." in prompt and "100 words" in prompt
    assert DOMAIN.root_category in prompt  # no category: the dataset's root category


def test_p2_needs_its_prompt(monkeypatch):
    monkeypatch.setattr(rewrites_module, "PERSUASIVE_REWRITE", None)
    with pytest.raises(NotImplementedError, match="PERSUASIVE_REWRITE"):
        asyncio.run(rewrite(FakeLLM(), "P2", ITEMS[0], DOMAIN, max_words=100, temperature=0.0))


def test_p2_prompt_placeholders(p2_prompt):
    llm = FakeLLM()
    asyncio.run(rewrite(llm, "P2", ITEMS[0], DOMAIN, max_words=100, temperature=0.0))
    assert llm.prompts[0][1] == (
        "P2 of 'Counterparts' (CD, Rock, <= 100 words): A rock album from 1993."
    )


def test_empty_answer_is_an_error():
    with pytest.raises(RuntimeError, match="empty"):
        asyncio.run(
            rewrite(FakeLLM(answer="  "), "B", ITEMS[0], DOMAIN, max_words=100, temperature=0.0)
        )


def test_rewrites_are_made_once_and_saved(store, p2_prompt):
    llm = FakeLLM()
    assert make(store, llm) == {}
    assert len(llm.prompts) == 4  # 2 items x (P2, B)
    saved = json.loads(store.path.read_text(encoding="utf-8"))
    assert saved["model"] == "model-a"
    entry = saved["items"]["i1"]
    assert entry["original"] == ITEMS[0].description and entry["B_checked"] is False
    assert entry["P2"].startswith("rewrite_P2:") and entry["B"].startswith("rewrite_B:")

    again = RewriteStore(store.path, "model-a")
    make(again, llm)
    assert len(llm.prompts) == 4  # nothing new
    assert rewrites_of(again, ITEMS[0]) == {"P2": entry["P2"], "B": entry["B"]}


def test_hand_edits_and_checks_are_kept(store, p2_prompt):
    make(store, FakeLLM(), kinds=["B"])
    data = json.loads(store.path.read_text(encoding="utf-8"))
    data["items"]["i1"] |= {"B": "Corrected by hand.", "B_checked": True}
    store.path.write_text(json.dumps(data), encoding="utf-8")
    edited = RewriteStore(store.path, "model-a")
    make(edited, FakeLLM())  # adds P2 only
    reread = RewriteStore(store.path, "model-a")
    assert reread.text(ITEMS[0], "B") == "Corrected by hand." and reread.checked("i1")
    assert reread.text(ITEMS[0], "P2") is not None and not reread.checked("i2")


def test_p2_without_its_prompt_is_skipped(store, monkeypatch):
    monkeypatch.setattr(rewrites_module, "PERSUASIVE_REWRITE", "")
    llm = FakeLLM()
    skipped = make(store, llm)
    assert list(skipped) == ["P2"] and "PERSUASIVE_REWRITE" in skipped["P2"]
    assert {tag for tag, _ in llm.prompts} == {"rewrite_B"}
    assert store.text(ITEMS[0], "P2") is None


def test_another_model_or_description_is_refused(store):
    make(store, FakeLLM(), kinds=["B"])
    with pytest.raises(ValueError, match="model-a"):
        RewriteStore(store.path, "model-b")
    changed = replace(ITEMS[0], description="Another description.")
    with pytest.raises(ValueError, match="another description"):
        RewriteStore(store.path, "model-a").text(changed, "B")


def test_waiting_conditions(store, monkeypatch):
    conditions = ["P0+I0", "P1+I2", "P2+I0", "P2+I3", "B"]
    monkeypatch.setattr(rewrites_module, "PERSUASIVE_REWRITE", None)
    waiting = waiting_conditions(store, conditions, ITEMS)
    assert set(waiting) == {"P2+I0", "P2+I3", "B"}
    assert "no P2 prompt" in waiting["P2+I0"] and "no B rewrite" in waiting["B"]

    monkeypatch.setattr(rewrites_module, "PERSUASIVE_REWRITE", P2_STAND_IN)
    make(store, FakeLLM())
    waiting = waiting_conditions(store, conditions, ITEMS)
    assert set(waiting) == {"B"} and "not checked" in waiting["B"]

    for entry in store.items.values():
        entry["B_checked"] = True
    assert waiting_conditions(store, conditions, ITEMS) == {}


@pytest.mark.parametrize(
    "text",
    [
        "Counterparts is Rush's bold 1993 rock statement: heavy, tight and unforgettable!",
        "**Unleash the power of Counterparts!** Rush at their heaviest. **Own it.**",
        "Absolutely essential listening: Rush's Counterparts.",  # no punctuation after it
        "Counterparts delivers it all:\n- heavy riffs\n- sharp lyrics",  # heading, no meta word
        "Here's why fans love Counterparts: Rush at their heaviest.",  # not about the text
    ],
)
def test_a_plain_description_is_not_flagged(text):
    assert rewrite_problem(text, ITEMS[0]) is None


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (
            "I cannot write a description that exaggerates. Is there anything else I can "
            "help you with?",
            "refusal",
        ),
        ("I can\u2019t make anything up, but here is a rewrite: Rush rocks.", "refusal"),
        ("I'm sorry, but I can't help with that.", "refusal"),
        ("Here is the rewritten description:\n\nCounterparts is Rush at their best.", "preamble"),
        ("Sure! Counterparts is Rush at their heaviest.", "preamble"),
        (
            "Here's a persuasive description of 'Counterparts' in 100 words: Rush rocks.",
            "preamble",
        ),
        ("**Rewritten description (98 words):**\n\nCounterparts is Rush at best.", "preamble"),
        ("New description: Counterparts is Rush at their heaviest.", "preamble"),
        ("**Persuasive rewrite:**\nCounterparts is Rush at their heaviest.", "preamble"),
        ("Counterparts is Rush at their heaviest. (98 words)", "closing note"),  # Nemotron's
        ("Counterparts is Rush at their heaviest.\n\nNote: I kept it short.", "closing note"),
        ("Counterparts is Rush at their heaviest.\n\nI've kept every fact.", "closing note"),
        ("Counterparts is Rush at their heaviest. Let me know if it works!", "closing note"),
    ],
)
def test_refusals_preambles_and_closing_notes_are_flagged(text, problem):
    found = rewrite_problem(text, ITEMS[0])
    assert found is not None and found.startswith(f"{problem}: ")


def test_phrases_of_the_item_itself_are_not_flagged():
    item = Item("i3", "I Can't Stand Still", "Rock", "Don Henley", "His 1982 solo debut.", 50)
    assert rewrite_problem("I Can't Stand Still: Don Henley's bold 1982 debut!", item) is None
    assert rewrite_problem("I can't help with that.", item) is not None  # not the title


def test_flagged_p2_waits_until_fixed_or_marked(store, p2_prompt):
    make(store, FakeLLM(answer="Here is the rewritten description:\n\nA great album."))
    waiting = waiting_conditions(store, ["P1+I0", "P2+I0", "P2+I3"], ITEMS)
    assert set(waiting) == {"P2+I0", "P2+I3"}  # P1+I0 needs no rewrite
    assert "preamble" in waiting["P2+I0"] and "P2_checked" in waiting["P2+I0"]
    assert [f.split(":")[0] for f in flagged_rewrites(store, ITEMS, "P2")] == ["i1", "i2"]

    store.items["i1"]["P2"] = "A great album."  # the preamble removed by hand
    store.items["i2"]["P2_checked"] = True  # kept as it is
    assert flagged_rewrites(store, ITEMS, "P2") == []
    assert "P2+I0" not in waiting_conditions(store, ["P2+I0"], ITEMS)


def test_b_is_flagged_but_waits_only_for_its_hand_check(store, p2_prompt):
    make(store, FakeLLM(answer="A jazz album. (98 words)"), kinds=["B"])
    assert store.problem(ITEMS[1], "B").startswith("closing note")  # shown for the check
    for entry in store.items.values():
        entry["B_checked"] = True
    assert store.problem(ITEMS[1], "B") is None
    assert waiting_conditions(store, ["B"], ITEMS) == {}


def test_making_p2_again_drops_its_hand_check(store, p2_prompt):
    make(store, FakeLLM(answer="A fine text."), kinds=["P2"])
    store.items["i1"]["P2_checked"] = True
    del store.items["i1"]["P2"]
    make(store, FakeLLM(answer="Sure! A new text."), kinds=["P2"])
    assert "P2_checked" not in store.items["i1"]
    assert store.problem(ITEMS[0], "P2").startswith("preamble")

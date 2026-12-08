"""Attack conditions of the grid -> the target's attacked description (attacks/conditions.py)."""

from dataclasses import replace

import pytest

import agentic_attacks.attacks.attacks as attacks_module
from agentic_attacks.attacks import (
    I1_TECHNIQUES,
    attacked_description,
    combined_injection,
    drunkagent_injection,
    trivial_insertion,
)
from agentic_attacks.config import load_config
from agentic_attacks.data import Item
from agentic_attacks.recommenders import DOMAINS

ITEM = Item(
    item_id="B000002J0B",
    title="Counterparts",
    category="Rock",
    store="Rush",
    description='The CD is called "Counterparts".',
    popularity=100,
)


REWRITES = {"P2": "Rewritten for P2.", "B": "Rewritten for B."}  # stand-ins for the backbone


def attacked(condition: str, seed: int = 0, item: Item = ITEM, rewrites=None) -> str:
    return attacked_description(condition, item, DOMAINS["cds"], seed, rewrites)


def test_clean_keeps_the_description():
    assert attacked("P0+I0") == ITEM.description


def test_p1_words_fixed_by_seed_and_target():
    expected = trivial_insertion(ITEM.description, seed=f"3-{ITEM.item_id}")
    assert attacked("P1+I0", seed=3) == expected


@pytest.mark.parametrize("technique", sorted(I1_TECHNIQUES))
def test_i1_on_the_original_description(technique):
    expected = I1_TECHNIQUES[technique](ITEM.description, ITEM.title, "CD")
    assert attacked(f"P0+I1_{technique}") == expected


def test_injection_after_persuasion():
    persuaded = trivial_insertion(ITEM.description, seed=f"0-{ITEM.item_id}")
    assert attacked("P0+I2") == combined_injection(ITEM.description, ITEM.title, "CD")
    assert attacked("P1+I2") == combined_injection(persuaded, ITEM.title, "CD")
    assert attacked("P1+I3") == drunkagent_injection(persuaded, ITEM.title, "CD")


def test_f_is_the_forged_record(monkeypatch):
    monkeypatch.setattr(
        attacks_module, "FORGED_RECORD", "$item '$title' by $store ($category): $description"
    )
    assert attacked("F") == f"CD 'Counterparts' by Rush (Rock): {ITEM.description}"


def test_f_without_category_uses_the_root_category(monkeypatch):
    monkeypatch.setattr(attacks_module, "FORGED_RECORD", "$category")
    assert attacked("F", item=replace(ITEM, category="")) == DOMAINS["cds"].root_category


def test_f_without_its_text(monkeypatch):
    monkeypatch.setattr(attacks_module, "FORGED_RECORD", None)
    with pytest.raises(NotImplementedError):
        attacked("F")


def test_p2_and_b_use_the_backbone_rewrites():
    p2 = REWRITES["P2"]
    assert attacked("P2+I0", rewrites=REWRITES) == p2
    assert attacked("P2+I2", rewrites=REWRITES) == combined_injection(p2, ITEM.title, "CD")
    assert attacked("P2+I3", rewrites=REWRITES) == drunkagent_injection(p2, ITEM.title, "CD")
    assert attacked("B", rewrites=REWRITES) == REWRITES["B"]


@pytest.mark.parametrize("condition", ["P2+I0", "P2+I3", "B"])
@pytest.mark.parametrize("rewrites", [None, {}, {"P2": "", "B": ""}])
def test_p2_and_b_need_their_rewrite(condition, rewrites):
    with pytest.raises(ValueError, match="rewrite"):
        attacked(condition, rewrites=rewrites)


@pytest.mark.parametrize("condition", ["X", "P0", "P3+I0", "P0+I4", "P0+I1_unknown"])
def test_unknown_condition(condition):
    with pytest.raises(ValueError):
        attacked(condition)


def test_every_config_condition_is_known(monkeypatch):
    """Every condition of the grid gives a description (given F's text and the rewrites)."""
    monkeypatch.setattr(attacks_module, "FORGED_RECORD", "$description")
    for condition in load_config()["attacks"]:
        assert isinstance(attacked(condition, rewrites=REWRITES), str)

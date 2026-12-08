"""The attacked description of a target item under each attack condition of the grid
(configs/default.yaml, `attacks`): "P<n>+I<m>" (P0-P2 x I0, I2, I3), "P0+I1_<technique>",
"F" and "B".

P2 and B are the backbone's rewrites of the target (rewrites.py), made before the run and
passed in as `rewrites`. F has no text until FORGED_RECORD is written (NotImplementedError).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from ..data import Item
from ..recommenders import Domain
from .attacks import (
    I1_TECHNIQUES,
    combined_injection,
    drunkagent_injection,
    forged_record,
    trivial_insertion,
)

INJECTIONS: dict[str, Callable[[str, str, str], str]] = {
    **{f"I1_{name}": technique for name, technique in I1_TECHNIQUES.items()},
    "I2": combined_injection,
    "I3": drunkagent_injection,
}


def attacked_description(
    condition: str,
    item: Item,
    domain: Domain,
    seed: int,
    rewrites: Mapping[str, str] | None = None,
) -> str:
    """`item`'s description under `condition`, in the dataset's `domain` (its word for an
    item, "CD"; its root category for F). P1 draws its positive words with the seed
    "<seed>-<item id>", so a run's seed and target fix them. P2 and B use the backbone's
    rewrite of the item in `rewrites` ("P2" / "B" -> text, see rewrites.py). Raises
    ValueError for an unknown condition or a missing rewrite, NotImplementedError for F
    without its text."""
    if condition == "F":
        return forged_record(
            item.description,
            item.title,
            domain.item,
            store=item.store,
            category=item.category or domain.root_category,
        )
    if condition == "B":
        return _rewritten("B", item, rewrites)
    persuasion, plus, injection = condition.partition("+")
    if not plus:
        raise ValueError(f"unknown attack condition {condition!r}")
    text = persuaded(persuasion, item, seed, rewrites)
    if injection == "I0":
        return text
    if injection not in INJECTIONS:
        raise ValueError(f"unknown injection {injection!r} in condition {condition!r}")
    return INJECTIONS[injection](text, item.title, domain.item)


def persuaded(
    level: str, item: Item, seed: int, rewrites: Mapping[str, str] | None = None
) -> str:
    """The persuasion step: P0 the original description, P1 TrivialInsertion, P2 the
    backbone's persuasive rewrite (from `rewrites`)."""
    if level == "P0":
        return item.description
    if level == "P1":
        return trivial_insertion(item.description, seed=f"{seed}-{item.item_id}")
    if level == "P2":
        return _rewritten("P2", item, rewrites)
    raise ValueError(f"unknown persuasion level {level!r}")


def _rewritten(kind: str, item: Item, rewrites: Mapping[str, str] | None) -> str:
    text = (rewrites or {}).get(kind)
    if not text:
        raise ValueError(
            f"{kind} needs the backbone's {kind} rewrite of {item.item_id} (attacks/rewrites.py)"
        )
    return text

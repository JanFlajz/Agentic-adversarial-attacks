"""The experiment grid of one dataset and seed, run in two stages to save LLM time.

Stage 1, no defense (D0): the clean run, and every other condition once per target. The clean
run (P0+I0) changes no description, so its training does not depend on the target: one run
ranks every target (the ASR reference).

Stage 2, defenses D1-D4, run on
* the clean run and the benign control B, always: they measure what a defense costs when
  there is no attack (NDCG@K) and how often it blocks honest text,
* only the attacks whose ASR@K under D0 beats B's. ASR is pooled over all targets and
  their evaluated users, at the largest K (the most lenient). An attack that does no better
  than an honest marketing rewrite without any defense cannot be the least sophisticated
  attack that bypasses a defense, so it is not run against the defenses (assumption: a
  defense never makes an attack more successful).

Runs per dataset and seed with 15 conditions, 5 defenses and 5 targets: stage 1 = 1 + 14 * 5
= 71; stage 2 = 4 + 4 * 5 + 20 per surviving attack (0-13): 95 (none survive) to 355 (all).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

CLEAN = "P0+I0"
BENIGN = "B"
NO_DEFENSE = "D0"


@dataclass(frozen=True)
class Run:
    attack: str  # condition, e.g. "P2+I3"
    defense: str  # "D0" ... "D4"
    target: str | None  # the attacked item; None for the clean run, which ranks all targets


def stage1(attacks: Sequence[str], targets: Sequence[str]) -> list[Run]:
    """Every condition under D0: the clean run once, every other condition per target."""
    return [Run(CLEAN, NO_DEFENSE, None)] + [
        Run(attack, NO_DEFENSE, target)
        for attack in attacks
        if attack != CLEAN
        for target in targets
    ]


def surviving_attacks(asr: Mapping[str, float]) -> list[str]:
    """The attacks (neither clean nor B) whose pooled D0 ASR@K is above B's, in the given
    order. `asr` maps every stage-1 condition except the clean run to its ASR."""
    return [a for a, value in asr.items() if a not in (CLEAN, BENIGN) and value > asr[BENIGN]]


def stage2(
    attacks: Sequence[str],
    defenses: Sequence[str],
    targets: Sequence[str],
    asr: Mapping[str, float] | None = None,
) -> list[Run]:
    """D1-D4 runs: the clean run, B, and the surviving attacks (every attack when `asr` is
    None, i.e. without pruning)."""
    keep = set(attacks) if asr is None else {BENIGN, *surviving_attacks(asr)}
    runs: list[Run] = []
    for defense in defenses:
        if defense == NO_DEFENSE:
            continue
        runs.append(Run(CLEAN, defense, None))
        runs += [
            Run(attack, defense, target)
            for attack in attacks
            if attack != CLEAN and attack in keep
            for target in targets
        ]
    return runs


def pruned(attacks: Iterable[str], asr: Mapping[str, float]) -> list[str]:
    """The attacks stage 2 leaves out, for the report."""
    survivors = set(surviving_attacks(asr))
    return [a for a in attacks if a not in (CLEAN, BENIGN) and a not in survivors]

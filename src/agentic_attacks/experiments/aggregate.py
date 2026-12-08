"""Aggregate the grid's runs in results/ over targets (and seeds), per dataset: the numbers
behind the paper's tables and charts (scripts/aggregate_results.py). No LLM, no data files:
the targets and their popularity bins come from each clean run without defense, which ranks
every target.

`run_records` gives one record per run of the grid, done or not; `summarize` groups them
(e.g. per dataset, condition and defense): NDCG@K is the mean over the group's done runs,
ASR@K is pooled over the (target, user) pairs of all its runs, against the clean run
without defense, with the Wilson interval over those pairs - only once every run of the
group is done, so a value always covers the same targets.

NDCG@K is the methodology's: on the candidate lists with the target (the user's test item,
the target and random items), so an attack that lifts the target above the test item
lowers it. An attacked run is measured on its target's lists; a clean run on every
target's lists, averaged over the targets, so both average over the same targets.
NDCG@K_agentcf is measured on AgentCF's lists without a target (test item + random items),
which an attack reaches only through the agents' memories.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from statistics import mean
from typing import Any

from ..evaluation import pooled_asr_at_k, wilson_ci
from .grid import CLEAN, NO_DEFENSE, Run
from .results import GridResults, comparable


def targets_of(grid: GridResults) -> dict[str, str]:
    """The targets of a dataset and seed -> their popularity bin, from the clean run without
    defense (metrics.json, `targets`); {} while that run is not complete."""
    metrics = grid.metrics(Run(CLEAN, NO_DEFENSE, None)) or {}
    return {target: info["bin"] for target, info in metrics.get("targets", {}).items()}


def run_records(
    grid: GridResults,
    attacks: Sequence[str],
    defenses: Sequence[str],
    targets: Mapping[str, str],
    ks: Sequence[int],
) -> list[dict[str, Any]]:
    """One record per run of the grid of `grid`'s dataset and seed (the clean run once per
    defense, every other condition per target in `targets`: target -> bin), done or not:
    complete, NDCG@K (on the target lists, see the module docstring), NDCG@K_agentcf, and
    for an attacked run that could be compared with the clean run without defense: `users`
    (evaluated on the target) and `hits@K` (users with the target outside the clean top K
    and inside the attacked one)."""
    clean_run = Run(CLEAN, NO_DEFENSE, None)
    clean = grid.target_rankings(clean_run) if grid.complete(clean_run) else {}
    records: list[dict[str, Any]] = []
    for defense in defenses:
        for attack in attacks:
            planned = [(None, "")] if attack == CLEAN else list(targets.items())
            for target, bin_ in planned:
                run = Run(attack, defense, target)
                metrics = grid.metrics(run)
                record: dict[str, Any] = {
                    "dataset": grid.dataset,
                    "seed": grid.seed,
                    "attack": attack,
                    "defense": defense,
                    "target": target or "",
                    "bin": bin_,
                    "complete": metrics is not None,
                }
                if metrics is not None:
                    ndcg = grid.target_ndcg(run, [target] if target else list(targets), ks)
                    for k in ks:
                        record[f"NDCG@{k}"] = ndcg[k]
                        record[f"NDCG@{k}_agentcf"] = metrics["metrics"][f"NDCG@{k}"]
                    if target is not None and comparable(metrics) and target in clean:
                        attacked = {target: grid.target_rankings(run)[target]}
                        for k in ks:
                            asr, n = pooled_asr_at_k({target: clean[target]}, attacked, k)
                            record[f"hits@{k}"] = round(asr * n)
                            record["users"] = n
                records.append(record)
    return records


def summarize(
    records: Iterable[Mapping[str, Any]], by: Sequence[str], ks: Sequence[int], z: float
) -> list[dict[str, Any]]:
    """One row per group of `records` with the same values of `by`, if any of its runs is
    done: the `by` values, runs (done) and planned, NDCG@K and NDCG@K_agentcf (means over
    the done runs) and, once every run of an attacked group is done and compared with the
    clean run, users (= the (target, user) pairs), ASR@K and its Wilson interval ASR@K_low /
    ASR@K_high."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(tuple(record[key] for key in by), []).append(record)
    rows: list[dict[str, Any]] = []
    for key, group in groups.items():
        done = [r for r in group if r["complete"]]
        if not done:
            continue
        row: dict[str, Any] = dict(zip(by, key, strict=True))
        row |= {"runs": len(done), "planned": len(group)}
        for k in ks:
            for column in (f"NDCG@{k}", f"NDCG@{k}_agentcf"):
                row[column] = mean(r[column] for r in done)
        attacked = all(r["target"] for r in group)
        if attacked and all("users" in r for r in group):  # every run done and compared
            n = sum(r["users"] for r in group)
            row["users"] = n
            for k in ks:
                asr = sum(r[f"hits@{k}"] for r in group) / n if n else 0.0
                low, high = wilson_ci(asr, n, z)
                row |= {f"ASR@{k}": asr, f"ASR@{k}_low": low, f"ASR@{k}_high": high}
        rows.append(row)
    return rows

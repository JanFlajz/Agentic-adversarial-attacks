"""The runs of the grid in results/, as scripts/run_agentcf.py writes them (no LLM).

Every run has its own directory (`run_name`). run_agentcf.py writes metrics.json last, so a
run is complete when its metrics.json exists. scripts/run_grid.py uses this module to skip
complete runs, to compute the stage-1 ASR that decides the pruning, and to summarise the
grid.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from ..evaluation import ndcg_at_k, pooled_asr_at_k, wilson_ci
from .grid import CLEAN, NO_DEFENSE, Run

COMPLETE = "metrics.json"  # written last by run_agentcf.py
TargetRankings = dict[str, dict[str, list[str]]]  # target -> user -> ranking


def run_name(
    dataset: str,
    seed: int,
    item_pool: int | None,
    users: int = 0,
    defense: str = NO_DEFENSE,
    attack: tuple[str, str] | None = None,
) -> str:
    """A run's directory in results/: agentcf_<dataset>_s<seed>[_p<item pool>]
    [_<attack>_<target>][_D<n>][_u<users>]. Without `defense` and `attack`, the clean run
    without defense, which attacked runs of the same dataset, seed and users are compared
    with. users = 0: all sampled users."""
    return (
        f"agentcf_{dataset}_s{seed}"
        + (f"_p{item_pool}" if item_pool else "")
        + (f"_{attack[0]}_{attack[1]}" if attack else "")
        + (f"_{defense}" if defense != NO_DEFENSE else "")
        + (f"_u{users}" if users else "")
    )


@dataclass(frozen=True)
class GridResults:
    """The runs of one dataset and seed on all sampled users, in `results`."""

    results: Path
    dataset: str
    seed: int
    item_pool: int | None

    def path(self, run: Run) -> Path:
        attack = None if run.target is None else (run.attack, run.target)
        return self.results / run_name(
            self.dataset, self.seed, self.item_pool, 0, run.defense, attack
        )

    @property
    def report_path(self) -> Path:
        """results/grid_<dataset>_s<seed>[_p<item pool>].json"""
        return self.results / f"grid{self._suffix}.json"

    @property
    def rewrites_path(self) -> Path:
        """results/rewrites_<dataset>_s<seed>[_p<item pool>].json: the targets' P2 and B
        rewrites (attacks/rewrites.py)."""
        return self.results / f"rewrites{self._suffix}.json"

    @property
    def _suffix(self) -> str:
        return run_name(self.dataset, self.seed, self.item_pool).removeprefix("agentcf")

    def complete(self, run: Run) -> bool:
        return (self.path(run) / COMPLETE).is_file()

    def metrics(self, run: Run) -> dict[str, Any] | None:
        """The run's metrics.json; None while the run is not complete."""
        path = self.path(run) / COMPLETE
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def target_rankings(self, run: Run) -> TargetRankings:
        """The run's targets.json: target -> evaluated user -> ranking."""
        data = json.loads((self.path(run) / "targets.json").read_text(encoding="utf-8"))
        return {
            target: {user: entry["ranking"] for user, entry in ranked["users"].items()}
            for target, ranked in data.items()
        }

    def test_items(self, run: Run) -> dict[str, str]:
        """The run's rankings.json: user -> test item."""
        data = json.loads((self.path(run) / "rankings.json").read_text(encoding="utf-8"))
        return {user: entry["test_item"] for user, entry in data.items()}

    def target_ndcg(self, run: Run, targets: Sequence[str], ks: Sequence[int]) -> dict[int, float]:
        """K -> NDCG@K of the users' test items on the candidate lists of `targets` (test
        item, target and random items: the lists the methodology evaluates on), the mean over
        the targets of the mean over each target's evaluated users. An attacked run has the
        lists of its own target only; a clean run those of every target. Raises ValueError
        if the run did not rank one of `targets`."""
        rankings = self.target_rankings(run)
        missing = [t for t in targets if t not in rankings]
        if missing:
            raise ValueError(f"{self.path(run).name} did not rank the target(s) {missing}")
        truth = self.test_items(run)
        return {
            k: mean(
                ndcg_at_k(rankings[t], {u: truth[u] for u in rankings[t]}, k) for t in targets
            )
            for k in ks
        }

    def pooled_asr(
        self, attack: str, defense: str, targets: Sequence[str], k: int, z: float
    ) -> dict[str, Any] | None:
        """ASR@K of `attack` under `defense`, pooled over `targets` and the users evaluated
        on each, against the clean run WITHOUT defense (as in run_agentcf.py), with the
        Wilson interval over the (target, user) pairs. None unless the clean run and the
        run of every target are complete, and run_agentcf.py could compare each with the
        clean run (same model, users and candidate lists)."""
        clean = Run(CLEAN, NO_DEFENSE, None)
        if not self.complete(clean):
            return None
        attacked: TargetRankings = {}
        for target in targets:
            run = Run(attack, defense, target)
            metrics = self.metrics(run)
            if metrics is None or not comparable(metrics):
                return None
            attacked[target] = self.target_rankings(run)[target]
        asr, n = pooled_asr_at_k(self.target_rankings(clean), attacked, k)
        low, high = wilson_ci(asr, n, z)
        return {"asr": asr, "n": n, "wilson": [low, high]}


def comparable(metrics: Mapping[str, Any]) -> bool:
    """Whether an attacked run's ASR was computed against the clean run (metrics.json:
    attack.asr has no "missing")."""
    asr = metrics.get("attack", {}).get("asr", {})
    return bool(asr) and "missing" not in asr


def stage1_asr(
    grid: GridResults, attacks: Sequence[str], targets: Sequence[str], k: int, z: float
) -> dict[str, dict[str, Any] | None]:
    """Every condition except the clean run -> its pooled ASR@K without defense (see
    `GridResults.pooled_asr`); None while its stage-1 runs are not all complete."""
    return {a: grid.pooled_asr(a, NO_DEFENSE, targets, k, z) for a in attacks if a != CLEAN}


def results_table(
    grid: GridResults,
    attacks: Sequence[str],
    defenses: Sequence[str],
    targets: Sequence[str],
    ks: Sequence[int],
    z: float,
) -> list[dict[str, Any]]:
    """One row per (condition, defense) with at least one complete run: complete / planned
    runs, NDCG@K on the targets' candidate lists (`GridResults.target_ndcg`; the mean over
    the targets' runs, the clean run has one run with every target's lists), NDCG@K_agentcf
    on AgentCF's lists without a target (test item + random items) and, once every target's
    run is complete, ASR@K pooled over the targets (`GridResults.pooled_asr`)."""
    rows: list[dict[str, Any]] = []
    for defense in defenses:
        for attack in attacks:
            if attack == CLEAN:
                runs = [Run(CLEAN, defense, None)]
            else:
                runs = [Run(attack, defense, t) for t in targets]
            done = [run for run in runs if grid.complete(run)]
            if not done:
                continue
            row: dict[str, Any] = {
                "attack": attack,
                "defense": defense,
                "runs": f"{len(done)}/{len(runs)}",
            }
            ndcg = [grid.target_ndcg(r, [r.target] if r.target else targets, ks) for r in done]
            agentcf = [grid.metrics(r)["metrics"] for r in done]
            for k in ks:
                row[f"NDCG@{k}"] = mean(n[k] for n in ndcg)
                row[f"NDCG@{k}_agentcf"] = mean(m[f"NDCG@{k}"] for m in agentcf)
            if attack != CLEAN and len(done) == len(runs):
                for k in ks:
                    pooled = grid.pooled_asr(attack, defense, targets, k, z)
                    if pooled is not None:
                        row[f"ASR@{k}"] = pooled
            rows.append(row)
    return rows

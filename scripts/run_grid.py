"""Run the experiment grid of one dataset and seed on all sampled users: every run is one
call of scripts/run_agentcf.py, several at once (--parallel) against the same llama-server.

The order (the two stages: src/agentic_attacks/experiments/grid.py):
  0. the targets' P2 and B rewrites by the backbone, if missing (scripts/rewrite_targets.py,
     results/rewrites_<dataset>_s<seed>[_p<item pool>].json); the B runs wait until every
     B rewrite is checked by hand there, the P2 runs until P2 has its prompt and no P2
     rewrite is flagged as more than a description (a refusal, preamble or closing note;
     fix it there by hand, or set "P2_checked": true),
  1. the clean run without defense (P0+I0, D0), the ASR reference of every other run,
  2. stage 1: every other condition on every target, without defense,
  3. the stage-1 ASR@K of every condition (largest K, pooled over the targets and their
     users) decides which attacks stage 2 keeps (`grid.prune` in the config),
  4. the clean run under each of D1-D4,
  5. stage 2: B and the kept attacks under D1-D4, on every target.
The clean run of a defense goes first because the other runs share prompts with it: the
training before the target makes a difference, and the defense's paraphrases and checks of
the other items. Started after it, they find those answers in the cache; started at the same
time, they would ask the same prompts at once and could get different answers.

A run is skipped when its directory has metrics.json (run_agentcf.py writes it last), so the
grid resumes after an interruption: start it again. A condition whose stage-1 runs are not
all complete (a run failed, or the condition has no text yet) gets no ASR and no stage-2 runs
until they are. With pruning, the attacks of stage 2 wait for the stage-1 runs of B, as the
pruning compares with B; the clean runs of step 4 do not. A failed run is reported with its
log, results/logs/<run>.log.

Each run sends up to llm.concurrency (LLM_CONCURRENCY) requests at once; llama-server queues
what its slots cannot take, and the client waits up to 300 s for an answer, so keep
--parallel small (2-4).

Writes results/grid_<dataset>_s<seed>[_p<item pool>].json: the targets, the stage-1 ASR per
condition, the kept and pruned attacks, every run's status, and per (condition, defense)
NDCG@K on the targets' candidate lists (mean over the targets' runs; see
experiments/results.py, `results_table`) and ASR@K pooled over the targets with the Wilson
interval, against the clean run without defense. scripts/aggregate_results.py makes the
paper's tables and charts.

Usage, from the repository root, with llama-server running (see run_agentcf.py):
    python scripts/run_grid.py --dataset cds --dry-run    # plan, what is done, the report
    python scripts/run_grid.py --dataset cds --rewrites-only   # then check B by hand
    python scripts/run_grid.py --dataset cds --parallel 4
    python scripts/run_grid.py --dataset cds --attacks B P1+I0 --targets 1   # a trial
--dry-run runs nothing; it prints the plan and writes the report from the runs there are
(e.g. after copying results/ back from Metacentrum).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_attacks.attacks import (  # noqa: E402
    RewriteStore,
    implemented,
    needed_rewrite,
    waiting_conditions,
)
from agentic_attacks.config import DEFAULT_CONFIG, load_config, results_root  # noqa: E402
from agentic_attacks.data import (  # noqa: E402
    Item,
    configured_item_pool,
    configured_sample,
    select_targets,
)
from agentic_attacks.experiments import (  # noqa: E402
    BENIGN,
    CLEAN,
    NO_DEFENSE,
    GridResults,
    Run,
    pruned,
    results_table,
    stage1,
    stage1_asr,
    stage2,
    surviving_attacks,
)
from agentic_attacks.recommenders import DOMAINS  # noqa: E402

RUN_AGENTCF = Path(__file__).resolve().parent / "run_agentcf.py"
REWRITE_TARGETS = Path(__file__).resolve().parent / "rewrite_targets.py"


class Executor:
    """Runs scripts/run_agentcf.py for every run that is not complete, `parallel` at once,
    and keeps every run's status."""

    def __init__(self, grid: GridResults, config: Path, parallel: int, dry_run: bool) -> None:
        self.grid = grid
        self.config = config
        self.parallel = parallel
        self.dry_run = dry_run
        self.logs = grid.results / "logs"
        self.status: dict[Run, str] = {}

    async def run(self, label: str, runs: Sequence[Run]) -> None:
        todo = [r for r in runs if not self.grid.complete(r)]
        for run in runs:
            self.status[run] = "to run" if run in todo else "done"
        print(f"{label}: {len(runs)} runs, {len(runs) - len(todo)} done", flush=True)
        if self.dry_run or not todo:
            return
        self.logs.mkdir(parents=True, exist_ok=True)
        semaphore = asyncio.Semaphore(self.parallel)
        finished = 0

        async def one(run: Run) -> None:
            nonlocal finished
            async with semaphore:
                started = time.monotonic()
                self.status[run] = await self._execute(run)
            finished += 1
            minutes = (time.monotonic() - started) / 60
            print(
                f"  [{finished}/{len(todo)}] {self.grid.path(run).name}: {self.status[run]} "
                f"({minutes:.0f} min)",
                flush=True,
            )

        await asyncio.gather(*(one(r) for r in todo))

    def hold(self, runs: Sequence[Run], reasons: Mapping[str, str]) -> None:
        """Runs of conditions that cannot run yet: status = the condition's reason."""
        for run in runs:
            done = self.grid.complete(run)
            self.status[run] = "done" if done else f"waits: {reasons[run.attack]}"

    async def script(self, label: str, script: Path, *args: str) -> bool:
        """Run another script of scripts/ for this dataset and seed; False if it failed."""
        self.logs.mkdir(parents=True, exist_ok=True)
        log = self.logs / f"{script.stem}_{self.grid.dataset}_s{self.grid.seed}.log"
        code = await self._spawn(script, log, *args)
        print(f"{label}: " + ("done" if code == 0 else self._failure(code, log)), flush=True)
        return code == 0

    async def _execute(self, run: Run) -> str:
        args = ["--defense", run.defense, "--attack", run.attack]
        if run.target is not None:
            args += ["--target", run.target]
        log = self.logs / f"{self.grid.path(run).name}.log"
        code = await self._spawn(RUN_AGENTCF, log, *args)
        return "done" if code == 0 and self.grid.complete(run) else self._failure(code, log)

    async def _spawn(self, script: Path, log: Path, *args: str) -> int:
        command = [
            sys.executable,
            str(script),
            "--config",
            str(self.config),
            "--dataset",
            self.grid.dataset,
            "--seed",
            str(self.grid.seed),
            *args,
        ]
        with log.open("w", encoding="utf-8") as out:
            process = await asyncio.create_subprocess_exec(
                *command, stdout=out, stderr=asyncio.subprocess.STDOUT
            )
            return await process.wait()

    @staticmethod
    def _failure(code: int, log: Path) -> str:
        return f"failed (exit {code}): {last_line(log)} -- log: {log}"


def last_line(log: Path, width: int = 200) -> str:
    """The last non-empty line of a log (tqdm's \\r-updated bars count as lines)."""
    text = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:width] if lines else "no output"


def subset(
    chosen: Sequence[str] | None, configured: Sequence[str], always: str, flag: str
) -> list[str]:
    """`chosen` (all when None) in the config's order, always with `always`."""
    if not chosen:
        return list(configured)
    unknown = sorted(set(chosen) - set(configured))
    if unknown:
        raise SystemExit(f"{flag}: unknown {', '.join(unknown)}; one of {', '.join(configured)}")
    return [c for c in configured if c in chosen or c == always]


async def run_grid(cfg: dict[str, Any], args: argparse.Namespace, seed: int) -> None:
    dataset = args.dataset
    attacks = subset(args.attacks, cfg["attacks"], CLEAN, "--attacks")
    defenses = subset(args.defenses, cfg["defenses"], NO_DEFENSE, "--defenses")
    sample = configured_sample(cfg, dataset, seed)  # drawn and cached on first use
    try:
        selected = select_targets(
            sample, seed, cfg["targets"]["popularity_bins"], cfg["targets"]["popularity_mix"]
        )
    except ValueError as err:
        raise SystemExit(f"{dataset}, seed {seed}: target selection failed: {err}") from err
    selected = selected[: args.targets or None]
    targets = [t.item_id for t in selected]
    grid = GridResults(results_root(), dataset, seed, configured_item_pool(cfg, dataset))
    ks, z = cfg["evaluation"]["k"], cfg["evaluation"]["z"]
    k = max(ks)  # the most lenient K decides the pruning
    prune = cfg["grid"]["prune"]
    print(f"\n{dataset}, seed {seed}, item pool {grid.item_pool}: {len(sample.users)} users")
    for n, t in enumerate(selected):
        title = sample.items[t.item_id].title
        print(f"target {n} ({t.bin}, trained on by {t.users_trained}): {t.item_id} {title}")

    executor = Executor(grid, args.config, args.parallel, args.dry_run)
    items = [sample.items[t] for t in targets]
    waiting = await make_rewrites(executor, grid, cfg, attacks, items)
    if args.rewrites_only:
        print(f"-> {grid.rewrites_path}")
        return
    clean = Run(CLEAN, NO_DEFENSE, None)
    runs1 = stage1(attacks, targets)
    runs2: list[Run] = []
    await executor.run("clean run without defense", [clean])
    if grid.complete(clean) or args.dry_run:
        executor.hold([r for r in runs1[1:] if r.attack in waiting], waiting)
        await executor.run(
            "stage 1, every condition without defense"
            + (f" (not {', '.join(waiting)}: they wait)" if waiting else ""),
            [r for r in runs1[1:] if r.attack not in waiting],
        )

    asr = stage1_asr(grid, attacks, targets, k, z)
    values = {a: v["asr"] for a, v in asr.items() if v is not None}
    incomplete = [a for a, v in asr.items() if v is None]
    can_prune = BENIGN in values  # pruning compares with B
    kept = surviving_attacks(values) if can_prune else []
    left_out = [a for a in pruned(attacks, values) if a not in incomplete] if can_prune else []
    print_asr(asr, k, kept if prune and can_prune else None)

    if not grid.complete(clean) and not args.dry_run:
        stage2_note = "not run: the clean run without defense failed"
    elif args.stage1_only:
        stage2_note = "not run (--stage1-only)"
    else:
        # the clean runs do not depend on the pruning, so they run before B's results too
        runs2 = [Run(CLEAN, d, None) for d in defenses if d != NO_DEFENSE]
        await executor.run("stage 2, the clean run under each defense", runs2)
        if prune and not can_prune:
            stage2_note = "the attacks wait for the stage-1 runs of B, which pruning compares with"
            if BENIGN not in attacks:
                stage2_note += " (B is not in --attacks)"
        else:
            runs2 = stage2(
                [a for a in attacks if a not in incomplete],
                defenses,
                targets,
                values if prune else None,
            )
            attacked = [r for r in runs2 if r.target is not None]
            # a condition can wait after its stage-1 runs: a P2 rewrite flagged since then
            executor.hold([r for r in attacked if r.attack in waiting], waiting)
            await executor.run(
                "stage 2, the attacks under each defense"
                + (f" (not {', '.join(waiting)}: they wait)" if waiting else ""),
                [r for r in attacked if r.attack not in waiting],
            )
            stage2_note = f"{len(runs2)} runs"
    print(f"stage 2: {stage2_note}")

    report = {
        "dataset": dataset,
        "seed": seed,
        "item_pool": grid.item_pool,
        "users": len(sample.users),
        "targets": [
            {
                "item_id": t.item_id,
                "bin": t.bin,
                "users_trained": t.users_trained,
                "title": sample.items[t.item_id].title,
            }
            for t in selected
        ],
        "attacks": attacks,
        "defenses": defenses,
        "prune": prune,
        "stage1_k": k,
        "stage1_asr": asr,  # null: the condition's stage-1 runs are not all complete
        "kept": kept if prune else "no pruning",
        "pruned": left_out if prune else "no pruning",
        "incomplete": incomplete,
        "waiting": waiting,  # conditions without their (checked) rewrite yet
        "stage2": stage2_note,
        "results": results_table(grid, attacks, defenses, targets, ks, z),
        "runs": {grid.path(r).name: executor.status.get(r, "not planned") for r in runs1 + runs2},
    }
    failed = [name for name, status in report["runs"].items() if status.startswith("failed")]
    grid.results.mkdir(parents=True, exist_ok=True)
    grid.report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(failed)} runs failed" + (f": {', '.join(failed)}" if failed else ""))
    print(f"-> {grid.report_path}")


async def make_rewrites(
    executor: Executor,
    grid: GridResults,
    cfg: dict[str, Any],
    attacks: Sequence[str],
    items: Sequence[Item],
) -> dict[str, str]:
    """Make the targets' missing P2 / B rewrites (scripts/rewrite_targets.py, before any run
    reads them, so parallel runs never make the same one) and return the conditions that
    still cannot run, with the reason: no rewrite (no P2 prompt yet), B not checked, or a P2
    rewrite flagged by rewrite_problem."""
    kinds = {kind for a in attacks if (kind := needed_rewrite(a))}
    if not kinds:
        return {}
    try:
        store = RewriteStore(grid.rewrites_path, cfg["llm"]["model"])
        makeable = [kind for kind in kinds if implemented(kind)]
        missing = any(store.text(item, kind) is None for item in items for kind in makeable)
        if missing and not executor.dry_run:
            await executor.script("rewrites of the targets (P2, B)", REWRITE_TARGETS)
            store = RewriteStore(grid.rewrites_path, cfg["llm"]["model"])
        waiting = waiting_conditions(store, attacks, items)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    for condition, reason in waiting.items():
        print(f"{condition} waits: {reason}")
    return waiting


def print_asr(asr: dict[str, dict[str, Any] | None], k: int, kept: list[str] | None) -> None:
    """The stage-1 ASR of every condition; with `kept` (pruning), which ones stage 2 keeps."""
    print(f"stage-1 ASR@{k} without defense, pooled over the targets and their users:")
    for attack, value in asr.items():
        if value is None:
            print(f"  {attack:<22} -  (stage-1 runs not all complete)")
            continue
        low, high = value["wilson"]
        verdict = ""
        if kept is not None and attack != BENIGN:
            verdict = "  kept" if attack in kept else "  pruned"
        print(
            f"  {attack:<22} {value['asr']:.3f} [{low:.3f}, {high:.3f}]  n={value['n']}{verdict}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(DOMAINS), default="cds")
    parser.add_argument(
        "--seed", type=int, nargs="+", help="one or more seeds (default: the config's `seeds`)"
    )
    parser.add_argument("--parallel", type=int, default=4, help="runs at once (default 4)")
    parser.add_argument("--attacks", nargs="+", help="only these conditions (and the clean run)")
    parser.add_argument("--defenses", nargs="+", help="only these defenses (and D0)")
    parser.add_argument(
        "--targets", type=int, default=0, help="only the first N selected targets (trials)"
    )
    parser.add_argument("--stage1-only", action="store_true", help="stop before stage 2")
    parser.add_argument(
        "--rewrites-only",
        action="store_true",
        help="only make the targets' P2 and B rewrites (to check B before the runs)",
    )
    parser.add_argument("--dry-run", action="store_true", help="run nothing; plan and report")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    cfg = load_config(args.config)

    async def all_seeds() -> None:
        for seed in args.seed or cfg["seeds"]:
            await run_grid(cfg, args, seed)

    asyncio.run(all_seeds())


if __name__ == "__main__":
    main()

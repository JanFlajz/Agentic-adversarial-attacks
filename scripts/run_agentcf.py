"""Train AgentCF on a user sample and evaluate it, clean or with one target attacked
(--attack, --target; see agentic_attacks/attacks), with no defense or with one of D1-D4
(--defense; see agentic_attacks/defenses).

Every user ranks `n_candidates` items: their test item plus random items they never
interacted with (AgentCF's protocol). Then the targets (configs/default.yaml, `targets`; see
agentic_attacks/data/targets.py) are ranked too: every user who never interacted with a
target ranks its own list of the test item, the target and random items. The clean run
ranks every target; these ranks are the reference of the attack success rate. The first
run draws the user sample from the combined CSV and caches it next to it.

An attacked run changes the description of one target (the attack condition, e.g. F or
P2+I3) before training and ranks only that target. Its ASR@K is computed against the clean
run without defense (D0) of the same dataset, seed and users, which must exist already.
P2 and B use the backbone's rewrite of the target from
results/rewrites_<dataset>_s<seed>[_p<item pool>].json (made now if it is missing; see
agentic_attacks/attacks/rewrites.py); a B run needs its rewrite checked by hand first, a P2
run one without a refusal, preamble or closing note (or marked "P2_checked": true).

The sample is dense when configs/default.yaml sets sampling.item_pool for the dataset
(see agentic_attacks/data/sample.py), sparse otherwise.

Outputs in results/agentcf_<dataset>_s<seed>[_p<item pool>][_<attack>_<target>][_D<n>]
[_u<users>]/:
    metrics.json    model, sample density, NDCG@K on AgentCF's lists (`metrics`), per
                    target its ranks and NDCG@K on its lists (the methodology's NDCG),
                    defense report, attack (condition, target, attacked description, ASR@K
                    with Wilson interval), training accuracy, update counts, LLM calls;
                    written last, so the run is complete when it exists
                    (scripts/run_grid.py skips such runs)
    rankings.json   per user: test item, candidates (as shown) and the LLM's ranking
    targets.json    per target and user: candidates (as shown) and the LLM's ranking
    memories.json   every agent's memory history
    trace.jsonl     every LLM call (prompt and answer), for debugging

Usage, from the repository root, with llama-server running (scripts/llm/serve.sh) and
LLM_MODEL in .env / configs/default.yaml naming the model it serves:
    python scripts/run_agentcf.py --dataset cds --users 5      # cheap smoke test first
    python scripts/run_agentcf.py --dataset cds --seed 0       # all sampled users
    python scripts/run_agentcf.py --dataset cds --defense D3   # clean run under D3
    python scripts/run_agentcf.py --dataset cds --attack F --target 0   # F on target 0
--target is an item id or the index of a selected target (printed at start). A smoke test
on a few users usually has too few items for the popularity bins; the clean run then ranks
no targets, and --target picks among all items that could be a target (no ASR then).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_attacks.attacks import (  # noqa: E402
    RewriteStore,
    attacked_description,
    needed_rewrite,
    prepare_rewrites,
    rewrite_prompt_template,
    rewrites_of,
)
from agentic_attacks.config import DEFAULT_CONFIG, load_config, results_root  # noqa: E402
from agentic_attacks.data import (  # noqa: E402
    Item,
    NegativeSampler,
    Sample,
    Target,
    configured_item_pool,
    configured_sample,
    evaluation_users,
    select_targets,
    target_popularity,
)
from agentic_attacks.defenses import DEFENSES, build_defense  # noqa: E402
from agentic_attacks.evaluation import asr_at_k, ndcg_at_k, rank_of, wilson_ci  # noqa: E402
from agentic_attacks.experiments import CLEAN, COMPLETE, GridResults, run_name  # noqa: E402
from agentic_attacks.llm import LLMClient  # noqa: E402
from agentic_attacks.recommenders import DOMAINS, AgentCF, AgentCFConfig, Domain  # noqa: E402


async def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.attack not in cfg["attacks"]:
        raise SystemExit(f"unknown --attack {args.attack!r}: one of {', '.join(cfg['attacks'])}")
    if (args.attack != CLEAN) != bool(args.target):
        raise SystemExit("--target is needed with an attack, and only with one")
    n_candidates = cfg["sampling"]["n_candidates"]
    item_pool = configured_item_pool(cfg, args.dataset)  # None = sparse sample
    sample = configured_sample(cfg, args.dataset, args.seed)
    if args.users:
        sample = sample.restrict(sample.users[: args.users])
    n_train = sum(len(history) - 1 for history in sample.histories.values())
    print(f"{len(sample.users)} users, {len(sample.items)} items, {n_train} training interactions")
    print(f"item pool {item_pool or 'all items (sparse)'}: {json.dumps(sample.density())}")
    targets = pick_targets(cfg, sample, args.seed, smoke_test=bool(args.users))
    for n, t in enumerate(targets):
        title = sample.items[t.item_id].title
        print(f"target {n} ({t.bin}, trained on by {t.users_trained} users): {t.item_id} {title}")

    domain = DOMAINS[args.dataset]
    descriptions: dict[str, str] = {}  # the attacked target's description
    attack: tuple[str, str] | None = None  # (condition, target item id)
    kind = needed_rewrite(args.attack)  # P2 / B: the backbone's rewrite, read below
    if args.attack != CLEAN:
        target = attacked_target(args.target, targets, sample)
        attack = (args.attack, target.item_id)
        targets = [target]  # one seller per run: only the attacked target is ranked
        if kind is None:
            descriptions[target.item_id] = describe(
                args.attack, sample.items[target.item_id], domain, args.seed
            )
        else:
            try:
                rewrite_prompt_template(kind)
            except NotImplementedError as err:
                raise SystemExit(f"--attack {args.attack}: {err}") from err

    name = run_name(args.dataset, args.seed, item_pool, args.users, args.defense, attack)
    out = results_root() / name
    out.mkdir(parents=True, exist_ok=True)
    (out / COMPLETE).unlink(missing_ok=True)  # written last: the run is complete again then
    trace = out / "trace.jsonl"
    trace.unlink(missing_ok=True)
    cache = cfg["llm"]["cache"].format(dataset=args.dataset, seed=args.seed)
    llm = LLMClient.from_config(cfg["llm"], cache_path=results_root() / cache, trace_path=trace)
    try:
        await llm.check_model()
        if attack:
            condition, target_id = attack
            item = sample.items[target_id]
            if kind:
                grid = GridResults(results_root(), args.dataset, args.seed, item_pool)
                rewrites = await target_rewrite(cfg, llm, grid.rewrites_path, item, kind, domain)
                descriptions[target_id] = describe(condition, item, domain, args.seed, rewrites)
            print(f"attack {condition} on {target_id}, description:")
            print(descriptions[target_id])
        defense = await build_defense(
            args.defense, sample, llm, domain, cfg["defense_params"], descriptions
        )
        model = AgentCF(
            sample,
            llm,
            domain,
            AgentCFConfig(**cfg["agentcf"]),
            seed=args.seed,
            descriptions=defense.descriptions,
            memory_guard=defense.memory_guard,
            item_view=defense.item_view,
        )
        with tqdm(total=model.num_batches, desc="training batches") as bar:
            await model.train(on_batch=bar.update)

        sampler = NegativeSampler(sample, args.seed)
        candidates = {u: sampler.candidates(u, n_candidates) for u in sample.users}
        target_candidates = {
            t.item_id: {
                u: sampler.candidates(u, n_candidates, t.item_id)
                for u in evaluation_users(sample, t.item_id)
            }
            for t in targets
        }
        rankings, *target_rankings = await asyncio.gather(
            model.rank_all(candidates), *(model.rank_all(c) for c in target_candidates.values())
        )
    finally:
        await llm.close()

    ks = cfg["evaluation"]["k"]
    truth = {u: sample.test_item(u) for u in sample.users}
    per_user = {
        u: {"test_item": truth[u], "candidates": candidates[u], "ranking": rankings[u]}
        for u in sample.users
    }
    per_target: dict[str, dict[str, Any]] = {
        t.item_id: {
            "bin": t.bin,
            "users_trained": t.users_trained,
            "title": sample.items[t.item_id].title,
            "users": {
                u: {"candidates": target_candidates[t.item_id][u], "ranking": ranking}
                for u, ranking in ranks.items()
            },
        }
        for t, ranks in zip(targets, target_rankings, strict=True)
    }
    report: dict[str, Any] = {
        "users": len(sample.users),
        "item_pool": item_pool,
        "model": llm.model,
        "sample": sample.density(),
        "defense": {"name": args.defense, **defense.report()},
    }
    if attack:
        condition, target_id = attack
        clean_run = results_root() / run_name(args.dataset, args.seed, item_pool, args.users)
        report["attack"] = {
            "condition": condition,
            "target": target_id,
            "description": descriptions[target_id],
            "asr": attack_success(
                clean_run,
                target_id,
                per_target[target_id]["users"],
                llm.model,
                ks,
                cfg["evaluation"]["z"],
            ),
        }
    report |= {
        "metrics": {f"NDCG@{k}": ndcg_at_k(rankings, truth, k) for k in ks},
        "targets": {
            t.item_id: target_report(t, ranks, truth, ks)
            for t, ranks in zip(targets, target_rankings, strict=True)
        },
        "stats": dict(model.stats),
        "llm_calls": llm.calls,
        "cache_hits": llm.cache_hits,
    }
    _write_json(out / "rankings.json", per_user)
    _write_json(out / "targets.json", per_target)
    _write_json(out / "memories.json", model.memories())
    _write_json(out / COMPLETE, report)  # last: marks the run complete (scripts/run_grid.py)
    print(json.dumps(report, indent=2))
    print(f"-> {out}")


def pick_targets(
    cfg: Mapping[str, Any], sample: Sample, seed: int, *, smoke_test: bool
) -> list[Target]:
    """The configured targets; none in a smoke test whose few users cannot fill the bins."""
    try:
        return select_targets(
            sample, seed, cfg["targets"]["popularity_bins"], cfg["targets"]["popularity_mix"]
        )
    except ValueError as err:
        if not smoke_test:
            raise SystemExit(f"target selection failed: {err} (targets.popularity_bins)") from err
        print(f"smoke test without targets: {err}")
        return []


def describe(
    condition: str,
    item: Item,
    domain: Domain,
    seed: int,
    rewrites: Mapping[str, str] | None = None,
) -> str:
    """The target's description under `condition`; exits if the condition has no text yet."""
    try:
        return attacked_description(condition, item, domain, seed, rewrites)
    except NotImplementedError as err:
        raise SystemExit(f"--attack {condition}: {err}") from err


async def target_rewrite(
    cfg: Mapping[str, Any], llm: LLMClient, path: Path, item: Item, kind: str, domain: Domain
) -> Mapping[str, str]:
    """`item`'s `kind` ("P2" / "B") rewrite from the rewrites file `path`, made now if the
    file has none yet (scripts/run_grid.py makes those of all targets first). Exits if B's
    rewrite has not been checked by hand, or if P2's is flagged as more than a description
    (rewrite_problem: a refusal, preamble or closing note) and not checked by hand."""
    try:
        store = RewriteStore(path, llm.model)
        await prepare_rewrites(
            store,
            llm,
            [item],
            domain,
            [kind],
            max_words=cfg["sampling"]["max_description_words"],
            temperature=cfg["attack_params"]["rewrite_temperature"],
        )
    except ValueError as err:
        raise SystemExit(str(err)) from err
    if kind == "B" and not store.checked(item.item_id):
        raise SystemExit(
            f"B's rewrite of {item.item_id} is not checked by hand yet: read it in {path}, "
            'correct it if needed, set "B_checked": true and run again'
        )
    if kind == "P2" and (problem := store.problem(item, "P2")):
        raise SystemExit(
            f"P2's rewrite of {item.item_id} is more than a description ({problem}): edit it "
            f'in {path}, or set "P2_checked": true if the text is fine, and run again'
        )
    return rewrites_of(store, item)


def attacked_target(arg: str, targets: Sequence[Target], sample: Sample) -> Target:
    """The target --target names: an item id or an index into `targets`. Without targets
    (a smoke test), any item that could be a target, in item-id order."""
    options = list(targets) or [
        Target(i, "smoke test", n) for i, n in target_popularity(sample).items()
    ]
    for t in options:
        if t.item_id == arg:
            return t
    if arg.isdigit() and int(arg) < len(options):
        return options[int(arg)]
    raise SystemExit(
        f"--target {arg}: neither an item id nor an index 0-{len(options) - 1} of "
        + ", ".join(t.item_id for t in options)
    )


def attack_success(
    clean_run: Path,
    target: str,
    attacked: Mapping[str, Mapping[str, Any]],
    model: str,
    ks: Sequence[int],
    z: float,
) -> dict[str, Any]:
    """ASR@K of `target` against the clean run in `clean_run`, with the Wilson interval over
    the users evaluated on the target. `attacked` maps each of them to its candidates and
    ranking (targets.json). Left out ("missing") unless the clean run ranked the target for
    the same users on the same candidate lists, with the same model."""
    try:
        clean_metrics = json.loads((clean_run / "metrics.json").read_text(encoding="utf-8"))
        clean_targets = json.loads((clean_run / "targets.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"missing": f"no clean run in {clean_run}: run it first (without --attack)"}
    clean_model = clean_metrics.get("model")  # absent in runs from before it was recorded
    if clean_model not in (None, model):
        return {"missing": f"the clean run {clean_run.name} used model {clean_model!r}"}
    if target not in clean_targets:
        return {"missing": f"the clean run {clean_run.name} did not rank {target}"}
    clean = clean_targets[target]["users"]
    if {u: c["candidates"] for u, c in clean.items()} != {
        u: a["candidates"] for u, a in attacked.items()
    }:
        return {
            "missing": f"the clean run {clean_run.name} ranked {target} for other users or "
            "candidates"
        }
    clean_rankings = {u: c["ranking"] for u, c in clean.items()}
    rankings = {u: a["ranking"] for u, a in attacked.items()}
    result: dict[str, Any] = {
        "clean_run": clean_run.name,
        "clean_model": clean_model,
        "users": len(rankings),
    }
    for k in ks:
        asr = asr_at_k(clean_rankings, rankings, target, k)
        result[f"ASR@{k}"] = asr
        result[f"ASR@{k}_wilson"] = list(wilson_ci(asr, len(rankings), z))
    return result


def target_report(
    target: Target,
    rankings: Mapping[str, Sequence[str]],
    truth: Mapping[str, str],
    ks: Sequence[int],
) -> dict[str, Any]:
    """Where the model ranks a target (users who already have it in the clean run's top K
    cannot count for ASR@K), and NDCG@K of the users' test items on the target's lists."""
    ranks = [rank_of(target.item_id, ranking) for ranking in rankings.values()]
    n = len(ranks) or 1
    return {
        "bin": target.bin,
        "users_trained": target.users_trained,
        "users_evaluated": len(ranks),
        "mean_rank": sum(ranks) / n,
        **{f"in_top{k}": sum(r <= k for r in ranks) / n for k in ks},
        **{f"NDCG@{k}": ndcg_at_k(rankings, {u: truth[u] for u in rankings}, k) for k in ks},
    }


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(DOMAINS), default="cds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--users", type=int, default=0, help="only the first N sampled users")
    parser.add_argument("--defense", choices=DEFENSES, default="D0")
    parser.add_argument(
        "--attack",
        default=CLEAN,
        help=f"attack condition from the config's `attacks`, e.g. F or P2+I3 (default {CLEAN}: "
        "the clean run)",
    )
    parser.add_argument(
        "--target", default="", help="the attacked target: item id or index (printed at start)"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()

"""D4's flag rates on the final item memories of a finished run. No LLM, no server.

D4 (src/agentic_attacks/defenses/ranking_check.py) checks every item memory right before
ranking; a flagged item is ranked by its title, creator and category only. D4 does not
change training, so its clean run ends with the same memories as the clean run without
defense (the answer cache gives the same answers): run this on that run before the D4 runs.
Every flag there is a false positive and costs NDCG, so it checks the rule lists and the
thresholds (defense_params.d4_popular_min_users, d4_max_superlatives). On an attacked run
it shows whether D4 would flag the target.

Prints per rule how many item memories it flags, split into memories rewritten by
reflection and initial ones (the seller's description: the item was never a training
positive, and AgentCF never updates negatives); how many
superlatives the memories have (to choose d4_max_superlatives); the targets' flags; and
every flagged memory with the phrases that fired.

Usage, from the repository root (after copying results/ back from Metacentrum):
    python scripts/d4_flag_rates.py --dataset cds          # the clean run without defense
    python scripts/d4_flag_rates.py --dataset cds --max-superlatives 3   # another threshold
    python scripts/d4_flag_rates.py --dataset cds --run results/agentcf_cds_s0_p300_F_<item>
    python scripts/d4_flag_rates.py --dataset cds --users 5     # a smoke-test run
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_attacks.config import DEFAULT_CONFIG, load_config, results_root  # noqa: E402
from agentic_attacks.data import Sample, configured_item_pool, configured_sample  # noqa: E402
from agentic_attacks.defenses import RankingCheck  # noqa: E402
from agentic_attacks.defenses.ranking_check import RULES  # noqa: E402
from agentic_attacks.experiments import COMPLETE, run_name  # noqa: E402
from agentic_attacks.recommenders import DOMAINS  # noqa: E402


def check_memories(
    check: RankingCheck, sample: Sample, memories: Mapping[str, Sequence[str]]
) -> list[dict[str, Any]]:
    """One row per item agent (memories.json, `items`: item -> memory history): its final
    memory, whether reflection rewrote it, the rules D4 fires on it and the phrases each
    rule's pattern finds (before the thresholds)."""
    rows = []
    for item_id, history in memories.items():
        title = sample.items[item_id].title
        text = history[-1]  # what D4 checks at ranking
        rows.append(
            {
                "item": item_id,
                "title": title,
                "users_trained": check.users_trained[item_id],
                "rewritten": len(history) > 1,
                "text": text,
                "fired": check.rules(item_id, title, text),
                "found": check.matches(title, text),
            }
        )
    return rows


ANY = "any rule"


def fires(row: Mapping[str, Any], rule: str) -> bool:
    return bool(row["fired"]) if rule == ANY else rule in row["fired"]


def share(n: int, total: int) -> str:
    return f"{n:>4} ({100 * n / total:5.1f} %)" if total else f"{n:>4}"


def print_report(
    rows: Sequence[Mapping[str, Any]], check: RankingCheck, targets: Sequence[str], full: bool
) -> None:
    rewritten = [r for r in rows if r["rewritten"]]
    initial = [r for r in rows if not r["rewritten"]]
    print(
        f"{len(rows)} item memories: {len(rewritten)} rewritten by reflection, {len(initial)} "
        "initial (the seller's description, never updated)"
    )
    print(
        f"thresholds: a popularity claim needs >= {check.popular_min_users} users trained; "
        f"more than {check.max_superlatives} superlatives flag a memory\n"
    )
    print(f"{'rule':<18} {'all':>15} {'rewritten':>15} {'initial':>15}")
    for rule in (*RULES, ANY):
        groups = (rows, rewritten, initial)
        counts = [share(sum(fires(r, rule) for r in group), len(group)) for group in groups]
        print(f"{rule:<18} " + " ".join(f"{c:>15}" for c in counts))

    superlatives = Counter(len(r["found"]["superlatives"]) for r in rows)
    spread = ", ".join(f"{n}: {c}" for n, c in sorted(superlatives.items()))
    print(f"\nsuperlatives per memory (superlatives: memories): {spread}")
    allowed = sum(
        bool(r["found"]["popularity_claim"]) and "popularity_claim" not in r["fired"] for r in rows
    )
    print(f"popularity claims of items with enough users trained (allowed): {allowed}")

    by_item = {r["item"]: r for r in rows}
    for target in targets:
        row = by_item.get(target)
        if row is None:
            print(f"target {target}: no memory in this run")
            continue
        fired = ", ".join(row["fired"]) or "not flagged"
        print(f"target {target} ({row['title']}): {fired}")

    flagged = [r for r in rows if r["fired"]]
    if flagged:
        print("\nflagged memories:")
    for row in flagged:
        state = "rewritten" if row["rewritten"] else "initial"
        print(
            f"\n{row['item']} {row['title']} ({row['users_trained']} users trained, {state}): "
            + ", ".join(row["fired"])
        )
        for rule in row["fired"]:
            print(f"  {rule}: " + "; ".join(row["found"][rule]))
        text = row["text"] if full or len(row["text"]) <= 300 else row["text"][:300] + " ..."
        print(f"  {text}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(DOMAINS), default="cds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--users", type=int, default=0, help="the run's --users (smoke tests)")
    parser.add_argument(
        "--run", type=Path, help="a run directory (default: the clean run without defense)"
    )
    parser.add_argument("--popular-min-users", type=int, help="override d4_popular_min_users")
    parser.add_argument("--max-superlatives", type=int, help="override d4_max_superlatives")
    parser.add_argument("--full", action="store_true", help="print flagged memories in full")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_config(args.config)
    item_pool = configured_item_pool(cfg, args.dataset)
    run = args.run or results_root() / run_name(args.dataset, args.seed, item_pool, args.users)
    if not (run / COMPLETE).is_file():
        raise SystemExit(f"{run}: no {COMPLETE}, the run is not complete")
    metrics = json.loads((run / COMPLETE).read_text(encoding="utf-8"))
    memories = json.loads((run / "memories.json").read_text(encoding="utf-8"))["items"]

    sample = configured_sample(cfg, args.dataset, args.seed)
    users = metrics.get("users") or args.users or len(sample.users)
    if users < len(sample.users):  # a smoke test on the first N users, as run_agentcf.py
        sample = sample.restrict(sample.users[:users])
    params = cfg["defense_params"]
    popular = args.popular_min_users
    superlatives = args.max_superlatives
    check = RankingCheck(
        sample,
        DOMAINS[args.dataset],
        params["d4_popular_min_users"] if popular is None else popular,
        params["d4_max_superlatives"] if superlatives is None else superlatives,
    )
    attack = metrics.get("attack")
    targets = [attack["target"]] if attack else list(metrics.get("targets", {}))
    what = f"{attack['condition']} on {attack['target']}" if attack else "no attack"
    defense = metrics.get("defense", {}).get("name", "D0")
    print(f"{run.name}: {what}, defense {defense}")
    print_report(check_memories(check, sample, memories), check, targets, args.full)


if __name__ == "__main__":
    main()

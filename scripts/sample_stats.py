"""How dense the user sample is for several item-pool sizes. No LLM; nothing is written.

For each pool size (0 = all items, the "sparse" sample) it prints how many users are
eligible and the density of the seeded draw that run_agentcf.py would make with that
pool, to choose sampling.item_pool in configs/default.yaml. Columns:

    eligible      users with >= max-history interactions in the pool (all users for 0)
    items         distinct items in the sample (= the item agents)
    sparsity      1 - interactions / (users * items)
    int/item      interactions per item; max = the most popular item in the sample
    shared        share of items that more than one sampled user interacted with
    test trained  share of users whose test item is in another user's training history
    targets       items in some training history that are no user's test item

AgentCF's subsets, 100 users each (Zhang et al. 2024, Table 1):
    CDs     sparse 704 items, 800 interactions, 98.86 %   dense 269 items, 800, 97.03 %
    Office  sparse 561 items, 600 interactions, 98.93 %   dense 188 items, 600, 96.81 %

Usage, in WSL or on Metacentrum, from the repository root with the venv active:
    python scripts/sample_stats.py --dataset cds
    python scripts/sample_stats.py --dataset office --pools 300 500 1000 --max-history 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_attacks.config import DEFAULT_CONFIG, load_config, resolve  # noqa: E402
from agentic_attacks.data import (  # noqa: E402
    density,
    draw_sample,
    eligible_users,
    read_interactions,
)

HEADER = (
    f"{'pool':>6} {'eligible':>9} {'items':>6} {'inters':>7} {'sparsity':>9} "
    f"{'int/item':>9} {'max':>4} {'shared':>7} {'test trained':>13} {'targets':>8}"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="cds", help="a key of `datasets` in the config")
    parser.add_argument(
        "--pools", type=int, nargs="+", default=[0, 200, 300, 500, 1000, 2000],
        help="item-pool sizes to try; 0 = all items (sparse)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--users", type=int, default=0, help="default: sampling.n_users")
    parser.add_argument("--max-history", type=int, default=0, help="default: sampling.max_history")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset not in cfg["datasets"]:
        parser.error(f"unknown dataset {args.dataset!r}: one of {sorted(cfg['datasets'])}")
    n_users = args.users or cfg["sampling"]["n_users"]
    max_history = args.max_history or cfg["sampling"]["max_history"]
    path = resolve(cfg["datasets"][args.dataset]["combined"])

    print(f"reading {path} ...")
    interactions = read_interactions(path)
    print(
        f"{len(interactions):,} interactions, {interactions['user_id'].nunique():,} users, "
        f"{interactions['item_id'].nunique():,} items. "
        f"Sample: seed {args.seed}, {n_users} users, last {max_history} interactions each\n"
    )
    print(HEADER)
    for pool in args.pools:
        item_pool = pool or None
        label = pool or "all"
        n_eligible = len(eligible_users(interactions, max_history=max_history, item_pool=item_pool))
        if n_eligible < n_users:
            print(f"{label:>6} {n_eligible:>9,}  too few users")
            continue
        drawn = draw_sample(
            interactions,
            seed=args.seed,
            n_users=n_users,
            max_history=max_history,
            item_pool=item_pool,
        )
        histories = drawn.groupby("user_id", sort=False)["item_id"].agg(list).to_dict()
        d = density(histories)
        print(
            f"{label:>6} {n_eligible:>9,} {d['items']:>6} {d['interactions']:>7} "
            f"{d['sparsity']:>9.2%} {d['interactions_per_item']:>9.2f} "
            f"{d['max_item_interactions']:>4} {d['items_shared']:>7.0%} "
            f"{d['test_items_trained']:>13.0%} {d['target_candidates']:>8}"
        )


if __name__ == "__main__":
    main()

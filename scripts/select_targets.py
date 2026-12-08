"""Show the candidate and chosen target items of a dataset's user sample. No LLM.

Prints how many items could be targets at each popularity (sampled users who trained on the
item), how many fall into each bin of configs/default.yaml (targets.popularity_bins), and
the targets drawn for the seed. run_agentcf.py and the attack runs draw the same targets
from the same sample and seed. A target is trained on by at least one user, is nobody's test
item and has a description; see src/agentic_attacks/data/targets.py.

Usage, from the repository root with the venv active (draws and caches the sample on first
use, like run_agentcf.py):
    python scripts/select_targets.py --dataset cds
    python scripts/select_targets.py --dataset office --seed 1
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_attacks.config import DEFAULT_CONFIG, load_config  # noqa: E402
from agentic_attacks.data import (  # noqa: E402
    configured_sample,
    evaluation_users,
    in_bin,
    select_targets,
    target_popularity,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="cds", help="a key of `datasets` in the config")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset not in cfg["datasets"]:
        parser.error(f"unknown dataset {args.dataset!r}: one of {sorted(cfg['datasets'])}")
    sample = configured_sample(cfg, args.dataset, args.seed)
    bins = cfg["targets"]["popularity_bins"]
    popularity = target_popularity(sample)
    print(
        f"{args.dataset}, seed {args.seed}: {len(sample.users)} users, {len(sample.items)} items,"
        f" {len(popularity)} candidate targets\n"
    )

    print("users trained  items  bin")
    for n, items in sorted(Counter(popularity.values()).items()):
        names = [name for name, bounds in bins.items() if in_bin(n, bounds)]
        print(f"{n:>13} {items:>6}  {', '.join(names)}")
    print()
    for name, bounds in bins.items():
        size = sum(in_bin(n, bounds) for n in popularity.values())
        print(f"bin {name:<9} {str(bounds):<10} {size:>4} items")
    print()

    try:
        targets = select_targets(sample, args.seed, bins, cfg["targets"]["popularity_mix"])
    except ValueError as err:
        raise SystemExit(f"target selection failed: {err}") from err
    print(f"{'bin':<9} {'trained':>7} {'evaluated':>9} {'words':>5}  item_id     title (store)")
    for t in targets:
        item = sample.items[t.item_id]
        print(
            f"{t.bin:<9} {t.users_trained:>7} {len(evaluation_users(sample, t.item_id)):>9} "
            f"{len(item.description.split()):>5}  {t.item_id:<11} {item.title[:60]} ({item.store})"
        )


if __name__ == "__main__":
    main()

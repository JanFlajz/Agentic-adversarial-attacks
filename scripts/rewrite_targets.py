"""Make the P2 and B rewrites of the selected targets of a dataset and seed with the backbone
(src/agentic_attacks/attacks/rewrites.py) and print them for the hand check of B.

Rewrites already in results/rewrites_<dataset>_s<seed>[_p<item pool>].json are kept, hand
edits included; delete an entry (or its "P2" / "B" key) to make it again. P2 is skipped
while its prompt (PERSUASIVE_REWRITE) is empty. scripts/run_grid.py runs this before stage 1
(alone: run_grid.py --rewrites-only).

Usage, from the repository root, with llama-server running:
    python scripts/rewrite_targets.py --dataset cds --seed 0
Then read every B text in the file, correct it where it claims what the original does not
support (popularity, sales, awards, quality it does not state), and set "B_checked": true.
A rewrite flagged as more than a description (a refusal, a preamble such as "Here is the
rewritten description:", a closing note such as "(98 words)"; rewrite_problem in
attacks/rewrites.py) is marked FLAGGED. The P2 runs wait for flagged P2 texts: remove the
extra text by hand, or set "P2_checked": true where the text is fine. A refusal needs another
P2 prompt: made again with the same prompt, it comes back from the answer cache unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_attacks.attacks import (  # noqa: E402
    REWRITES,
    RewriteStore,
    flagged_rewrites,
    prepare_rewrites,
)
from agentic_attacks.config import DEFAULT_CONFIG, load_config, results_root  # noqa: E402
from agentic_attacks.data import (  # noqa: E402
    configured_item_pool,
    configured_sample,
    select_targets,
)
from agentic_attacks.experiments import GridResults  # noqa: E402
from agentic_attacks.llm import LLMClient  # noqa: E402
from agentic_attacks.recommenders import DOMAINS  # noqa: E402


async def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    sample = configured_sample(cfg, args.dataset, args.seed)
    try:
        targets = select_targets(
            sample, args.seed, cfg["targets"]["popularity_bins"], cfg["targets"]["popularity_mix"]
        )
    except ValueError as err:
        raise SystemExit(f"target selection failed: {err}") from err
    items = [sample.items[t.item_id] for t in targets]
    grid = GridResults(
        results_root(), args.dataset, args.seed, configured_item_pool(cfg, args.dataset)
    )
    cache = cfg["llm"]["cache"].format(dataset=args.dataset, seed=args.seed)
    llm = LLMClient.from_config(cfg["llm"], cache_path=results_root() / cache)
    try:
        store = RewriteStore(grid.rewrites_path, llm.model)
        await llm.check_model()
        skipped = await prepare_rewrites(
            store,
            llm,
            items,
            DOMAINS[args.dataset],
            REWRITES,
            max_words=cfg["sampling"]["max_description_words"],
            temperature=cfg["attack_params"]["rewrite_temperature"],
        )
    except ValueError as err:
        raise SystemExit(str(err)) from err
    finally:
        await llm.close()

    for n, (target, item) in enumerate(zip(targets, items, strict=True)):
        print(f"\n=== target {n} ({target.bin}): {item.item_id} {item.title}")
        print(f"--- original ({len(item.description.split())} words)\n{item.description}")
        for kind in REWRITES:
            text = store.text(item, kind)
            if text is None:
                print(f"--- {kind}: none")
                continue
            note = ""
            if kind == "B":
                note = ", checked" if store.checked(item.item_id) else ", NOT CHECKED"
            if problem := store.problem(item, kind):
                note += f", FLAGGED {problem}"
            print(f"--- {kind} ({len(text.split())} words{note})\n{text}")
    for kind, reason in skipped.items():
        print(f"\n{kind} skipped: {reason}")
    unchecked = [item.item_id for item in items if not store.checked(item.item_id)]
    if unchecked:
        print(
            f"\nB not checked by hand yet: {', '.join(unchecked)}. Read them in the file, "
            'correct them if needed and set "B_checked": true.'
        )
    flagged = flagged_rewrites(store, items, "P2")
    if flagged:
        print(
            "\nP2 flagged as more than a description (the P2 runs wait):\n  "
            + "\n  ".join(flagged)
            + '\nRemove the extra text in the file, or set "P2_checked": true where the text '
            "is fine. A refusal needs another P2 prompt (made again with the same one, it "
            "comes back from the answer cache)."
        )
    print(f"-> {store.path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(DOMAINS), default="cds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()

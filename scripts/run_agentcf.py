"""Train AgentCF on a user sample and evaluate the clean model (no attack, no defense).

Every user ranks `n_candidates` items: their test item plus random items they never
interacted with (AgentCF's protocol; the target item is added in the attack experiments).
The first run draws the user sample from the combined CSV and caches it next to it.

Outputs in results/agentcf_<dataset>_s<seed>[_u<users>]/:
    metrics.json    NDCG@K, training accuracy, update counts, LLM calls
    rankings.json   per user: test item, candidates (as shown) and the LLM's ranking
    memories.json   every agent's memory history
    trace.jsonl     every LLM call (prompt and answer), for debugging

Usage, from the repository root, with llama-server running (scripts/llm/serve.sh) and
LLM_MODEL in .env / configs/default.yaml naming the model it serves:
    python scripts/run_agentcf.py --dataset cds --users 5      # cheap smoke test first
    python scripts/run_agentcf.py --dataset cds --seed 0       # all sampled users
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_attacks.config import DEFAULT_CONFIG, load_config, resolve  # noqa: E402
from agentic_attacks.data import NegativeSampler, load_sample  # noqa: E402
from agentic_attacks.evaluation import ndcg_at_k  # noqa: E402
from agentic_attacks.llm import LLMClient  # noqa: E402
from agentic_attacks.recommenders import DOMAINS, AgentCF, AgentCFConfig  # noqa: E402


async def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    sampling = cfg["sampling"]
    sample = load_sample(
        resolve(cfg["datasets"][args.dataset]["combined"]),
        seed=args.seed,
        n_users=sampling["n_users"],
        max_history=sampling["max_history"],
        max_description_words=sampling["max_description_words"],
    )
    if args.users:
        sample = sample.restrict(sample.users[: args.users])
    n_train = sum(len(history) - 1 for history in sample.histories.values())
    print(f"{len(sample.users)} users, {len(sample.items)} items, {n_train} training interactions")

    name = f"agentcf_{args.dataset}_s{args.seed}" + (f"_u{args.users}" if args.users else "")
    out = resolve("results") / name
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "trace.jsonl"
    trace.unlink(missing_ok=True)
    llm = LLMClient.from_config(
        cfg["llm"], cache_path=resolve(cfg["llm"]["cache"]), trace_path=trace
    )
    try:
        await llm.check_model()
        model = AgentCF(
            sample, llm, DOMAINS[args.dataset], AgentCFConfig(**cfg["agentcf"]), seed=args.seed
        )
        with tqdm(total=model.num_batches, desc="training batches") as bar:
            await model.train(on_batch=bar.update)

        sampler = NegativeSampler(sample, args.seed)
        candidates = {
            u: sampler.candidates(
                set(sample.histories[u]), sample.test_item(u), sampling["n_candidates"]
            )
            for u in sample.users
        }
        rankings = await model.rank_all(candidates)
    finally:
        await llm.close()

    truth = {u: sample.test_item(u) for u in sample.users}
    report = {
        "users": len(sample.users),
        "metrics": {f"NDCG@{k}": ndcg_at_k(rankings, truth, k) for k in cfg["evaluation"]["k"]},
        "stats": dict(model.stats),
        "llm_calls": llm.calls,
        "cache_hits": llm.cache_hits,
    }
    per_user = {
        u: {"test_item": truth[u], "candidates": candidates[u], "ranking": rankings[u]}
        for u in sample.users
    }
    _write_json(out / "metrics.json", report)
    _write_json(out / "rankings.json", per_user)
    _write_json(out / "memories.json", model.memories())
    print(json.dumps(report, indent=2))
    print(f"-> {out}")


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(DOMAINS), default="cds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--users", type=int, default=0, help="only the first N sampled users")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()

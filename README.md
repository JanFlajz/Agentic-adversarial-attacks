# Agentic-adversarial-attacks
NI-PML project: how well do defenses protect an LLM-powered recommender agent (AgentCF) against
manipulated item descriptions? A ladder of attacks (persuasion × prompt injection, forged
reflection records, plus a benign control) is run against five defense settings on two Amazon
Reviews subsets. Full design: [metodology.txt](metodology.txt) and [configs/default.yaml](configs/default.yaml).

## Layout
```
configs/                 experiment design (datasets, attacks, defenses, metrics)
data/raw/                Amazon Reviews 2023 JSONL dumps (git-ignored, see below)
data/processed/          filtered interaction CSVs, samples (git-ignored)
results/                 run outputs (git-ignored)
scripts/prepare_data.py  reviews + metadata JSONL -> one filtered CSV per dataset
scripts/run_agentcf.py   train + evaluate clean AgentCF on a 100-user sample
src/agentic_attacks/
  data/                  loading, 100-user sampling, leave-last-out split, candidates
  llm/                   client for the backbone LLM endpoint
  agents/                user & item agents with text memory + reflection
  recommenders/          AgentCF training loop and ranking
  attacks/               P0-P2, I0-I3, F, B
  defenses/              D0-D4
  evaluation/            ASR@K (+ Wilson CI), NDCG@K
tests/
```

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Metacentrum: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # point LLM_BASE_URL at the served backbone model
pytest                   # pytest.ini puts src/ on the import path
```

## Data
Put the Amazon Reviews 2023 reviews and item metadata in `data/raw/`
(`<Dataset>.jsonl` and `meta_<Dataset>.jsonl` for `CDs_and_Vinyl` and `Office_Products`),
then combine and filter them into one CSV per dataset:
```bash
python scripts/prepare_data.py            # -> data/processed/<Dataset>_5core.csv
```
One row per interaction: `user_id, item_id (parent_asin), rating, timestamp (Unix ms)` plus
the item's `title, categories, store, description, features, average_rating, rating_number`
and `item_interactions`. Duplicates removed, items without a title dropped, 5-core filtered
(`--k` to change). See the script's docstring for details.

## AgentCF (clean run)
Serve the backbone model behind an OpenAI-compatible endpoint (vLLM) and point `LLM_BASE_URL`
in `.env` at it. Then:
```bash
python scripts/run_agentcf.py --dataset cds --users 5    # smoke test on 5 users
python scripts/run_agentcf.py --dataset cds              # all 100 sampled users
```
The first run draws the seeded 100-user sample and caches it in `data/processed/`. All LLM
answers are cached in `results/llm_cache.sqlite`, so identical prompts are never paid twice.
Prompts are adapted from the official AgentCF implementation
([RUCAIBox/AgentCF](https://github.com/RUCAIBox/AgentCF), Apache-2.0).


Note: The entire readme was generated with claude code
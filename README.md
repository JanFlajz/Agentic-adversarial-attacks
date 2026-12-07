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
scripts/llm/             install + start llama.cpp's llama-server (profiles: configs/llm/)
scripts/metacentrum/     one-time setup + PBS job for Metacentrum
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
cp .env.example .env     # LLM endpoint and model name, see "Backbone LLM" below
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

## Backbone LLM (llama.cpp)
The model is served by llama.cpp's `llama-server` (OpenAI-compatible API), one profile per
model in `configs/llm/`. In WSL / Linux:
```bash
bash scripts/llm/install_llama_cpp.sh                   # pinned build -> tools/ (CUDA 12.8
                                                        # with an NVIDIA GPU, else CPU)
bash scripts/llm/serve.sh qwen3-1.7b-q8_0               # smoke tests (small GPU + CPU)
bash scripts/llm/serve.sh nemotron-3-nano-30b-a3b-q8_0  # experiments (GPU >= 45 GB)
bash scripts/llm/wait_ready.sh                          # in another shell: until loaded
```
The GGUF is downloaded on first start. llama.cpp formats the prompts with the chat template
embedded in the GGUF, with thinking switched off. `LLM_MODEL` (in `.env`, default in
`configs/default.yaml`) must name the served model; it is part of the answer-cache key.

## AgentCF (clean run)
With the server running:
```bash
python scripts/run_agentcf.py --dataset cds --users 5    # smoke test on 5 users
python scripts/run_agentcf.py --dataset cds              # all 100 sampled users
```
The first run draws the seeded 100-user sample and caches it in `data/processed/`. All LLM
answers are cached in `results/llm_cache.sqlite`, so identical prompts are never paid twice.
Prompts are adapted from the official AgentCF implementation
([RUCAIBox/AgentCF](https://github.com/RUCAIBox/AgentCF), Apache-2.0).

## Metacentrum
The nodes run Debian 12, too old for llama.cpp's prebuilt CUDA binaries, so the job runs the
official llama.cpp CUDA image of the same release under Singularity. Python is a conda
environment in `.venv/`.
```bash
# 1. laptop (WSL), from the repository root: the code, then the dataset's CSV
rsync -av --exclude /.git --exclude /.venv --exclude /.env --exclude /tools --exclude /data/raw \
      --exclude '/data/processed/*' --exclude '/results/*' \
      ./ <user>@tarkil.metacentrum.cz:Agentic-adversarial-attacks/
scp data/processed/CDs_and_Vinyl_5core.csv \
    <user>@tarkil.metacentrum.cz:Agentic-adversarial-attacks/data/processed/
# 2. frontend (ssh <user>@tarkil.metacentrum.cz), once: Python environment + llama.cpp image
cd Agentic-adversarial-attacks && bash scripts/metacentrum/setup.sh
# 3. test job: Nemotron Q8_0 on one GPU with >= 45 GB, cds, 5 users (options: see the script)
qsub scripts/metacentrum/agentcf_job.sh
qstat -u <user>                          # Q = waiting, R = running; qstat -xu for finished
```
The job writes `agentcf.o<job id>` (its output) in the repository root and copies
`results/` back: the run, `results/logs/llama-server_*.log` and the answer cache. The first
job downloads the GGUF into `tools/llama.cpp/models/`; later jobs reuse it.


Note: The entire readme was generated with claude code
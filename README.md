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
scripts/run_agentcf.py   train + evaluate AgentCF on a 100-user sample, clean or one target attacked
scripts/run_grid.py      the attack x defense x target grid of a dataset and seed (runs run_agentcf.py)
scripts/rewrite_targets.py  the targets' P2 and B rewrites by the backbone, for the hand check of B
scripts/aggregate_results.py  results/ -> CSV + LaTeX tables and the bar charts (PDF) for the paper
scripts/d4_flag_rates.py  what D4's rules flag in a finished run's item memories (no LLM)
scripts/sample_stats.py  density of the user sample for several item-pool sizes (no LLM)
scripts/select_targets.py  candidate and chosen target items per popularity bin (no LLM)
scripts/llm/             install + start llama.cpp's llama-server (profiles: configs/llm/)
scripts/metacentrum/     one-time setup + PBS job for Metacentrum
src/agentic_attacks/
  data/                  loading, 100-user sampling, leave-last-out split, candidates
  llm/                   client for the backbone LLM endpoint
  agents/                user & item agents with text memory + reflection
  recommenders/          AgentCF training loop and ranking
  attacks/               P0-P2, I0-I3, F, B; conditions.py: condition -> attacked description
  defenses/              D0-D4
  evaluation/            ASR@K (+ Wilson CI), NDCG@K
  experiments/           the attack x defense x target grid, two-stage pruning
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

The 100-user samples are dense: only the `sampling.item_pool` most-interacted items of a
dataset are kept, so users share items (see `src/agentic_attacks/data/sample.py`). To see
how dense a sample is for several pool sizes, without the LLM:
```bash
python scripts/sample_stats.py --dataset cds    # 0 = all items (sparse), 200, 300, ...
```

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
python scripts/run_agentcf.py --dataset cds --attack F --target 0   # attack target 0 with F
```
An attacked run (`--attack` = a condition of `configs/default.yaml`, `--target` = item id
or index of the targets printed at start) changes that target's description before training
and computes its ASR@K against the clean run of the same dataset, seed and users, so run the
clean one first. P2 and B use the backbone's rewrite of the target, made once per target and
kept in `results/rewrites_<dataset>_s<seed>_p<pool>.json`; B runs only after every B text
there is checked by hand (`"B_checked": true`). P2 needs its prompt (`PERSUASIVE_REWRITE` in
`src/agentic_attacks/attacks/rewrites.py`). To make and print the rewrites of all targets:
```bash
python scripts/rewrite_targets.py --dataset cds --seed 0
```
The first run draws the seeded 100-user sample and caches it in `data/processed/`. All LLM
answers are cached in `results/llm_cache_<dataset>_s<seed>.sqlite`, so identical prompts are
never paid twice.

## Experiment grid
`scripts/run_grid.py` runs the whole grid of one dataset and seed: the clean run, every
condition on every target without defense (stage 1), then the clean run and B under D1-D4,
and the other attacks under D1-D4 only if their stage-1 ASR@5 beats B's (stage 2, see
`src/agentic_attacks/experiments/grid.py`). Several runs share one server (`--parallel`).
Complete runs are skipped, so an interrupted grid resumes when started again.
```bash
python scripts/run_grid.py --dataset cds --dry-run      # the plan and what is done already
python scripts/run_grid.py --dataset cds --parallel 4
```
It writes `results/grid_<dataset>_s<seed>_p<pool>.json`: the stage-1 ASR per condition, the
kept and pruned attacks, every run's status, and NDCG@K and pooled ASR@K (Wilson interval)
per condition and defense. On Metacentrum: `qsub -v GRID=1,DATASET=cds -l walltime=24:00:00
scripts/metacentrum/agentcf_job.sh`, one job per dataset and seed at a time. The job stops the
runs 20 minutes before its walltime (`MARGIN`) to copy the results back, then exits with 124:
submit it again until the grid is done (stopped runs replay their answers from the cache).

## Results
Once `results/` is back from Metacentrum (no LLM or data files needed):
```bash
python scripts/aggregate_results.py      # -> results/aggregate/
```
Per dataset, condition and defense: NDCG@K and ASR@K pooled over the targets' users against
the clean run without defense, with the Wilson interval (`summary.csv`, per popularity bin
`by_bin.csv`, every run `per_run.csv`). NDCG@K is measured, as in the methodology, on the
candidate lists that contain the target (test item, target, 8 random items): an attacked
run on its target's lists, a clean run on every target's lists, averaged over the targets.
The CSV files also give `NDCG@K_agentcf`, on AgentCF's lists without a target. Booktabs tables
(`asr_<dataset>_k<K>.tex`, `ndcg_<dataset>_k<K>.tex`) and horizontal bar charts as PDF, one
per dataset and K: ASR and NDCG without defense (all conditions), and under D0-D4 (the
conditions run under the defenses). `--k 5` for one K, `--width 7.0` for full-width charts.

Before the D4 runs, check what D4's rules would flag in the clean run's final item memories
(every flag there is a false positive that costs NDCG), and try other thresholds:
```bash
python scripts/d4_flag_rates.py --dataset cds
python scripts/d4_flag_rates.py --dataset cds --max-superlatives 3
```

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
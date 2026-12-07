# TODO

## 1. Verify the AgentCF implementation
- [x] Code review against the official RUCAIBox/AgentCF code (2026-12-07): batches no longer
      hold a user twice; item-only update after the last round now matches the official code;
      parser fixes; new stats `choice_format_failures` and `rank_unnamed_candidates`
- [x] `pytest`: parsers, prompts, sampling and the training loop with a fake LLM
- [x] Smoke test (2026-12-07): on Metacentrum with Nemotron Q8_0 instead of Qwen on the PC
      (job 26377823, `agentcf_job.sh`, cds, 5 users). Ran end to end; counts consistent
      (30 training interactions, round 1 17/30 correct, round 2 28/30, 32 user / 60 item
      updates, 157 LLM calls); no parse or choice-format failures; but
      `rank_unnamed_candidates` 9 / 50 (see the trace check below).
- [x] Trace check of the smoke test (2026-12-07): Nemotron follows all four output formats;
      reasoning is off (no thinking text in any of the 157 answers). Two parser bugs, fixed:
      - the 9 "unnamed" candidates were all in one answer that put `Rank:` on every line
        (`Rank: 2. A` / `Rank: 9. B` ...); the parser read only after the last `Rank:`.
        Every answer named all 10 titles. Numbers in such lists are not ranks; the line
        order is (it fits the user's profile).
      - item descriptions starting with the quoted title ("'Ultimate Collection' offers ...")
        lost the first quote, which went into the item memories.
      Model behaviour, not a bug: choice explanations claim preferences the self-introduction
      does not state (e.g. "explicitly states ... country ballads" for the initial
      "I enjoy listening to CDs very much").
- [x] Re-run with the fixed parsers (2026-12-07): `rank_unnamed_candidates` 0 (the
      `Rank:`-on-every-line answer came again and is now read whole), 34 item memories start
      with the quoted title, none broken; no parse failures; 158 calls, 75 from the cache.
      NDCG@1/3/5 = 0.2/0.3/0.3 (5 users: no meaning yet).

## 2. Resolve the open AgentCF / data decisions
- [ ] **Sample density**: uniform user sampling from the 5-core data gives almost no item overlap
      between users (AgentCF's "sparse" setting), so item agents rarely learn from more than one
      user. Decide between sparse and a "dense" sample (users sharing items) and implement it.
- [ ] **Target must go through reflection**: a target only appears in training if it is in some
      user's training history or is drawn as a negative. Define target selection (2 rare,
      2 moderate, 1 popular; popularity bins still TODO) so that this is guaranteed, and so that
      a target is never a test item.
- [ ] **Caps**: confirm or change `max_history: 8` (interactions kept per user) and
      `max_description_words: 100` in `configs/default.yaml`.
- [x] **Nemotron reasoning switch**: `chat_template_kwargs: {enable_thinking: false}` per the
      Nemotron-3-Nano model card (same switch as Qwen3); llama-server also runs with
      `--reasoning off` and separates any reasoning itself (`--reasoning-format deepseek`).
      Still to see in the smoke-test trace.

## 3. llama.cpp server
- [x] Smoke-test model: Qwen3-1.7B Q8_0 (Qwen3 has no 1.5B), run on the PC with a 3 GB NVIDIA
      GPU (server AND Python there; the laptop has no usable GPU). GPU layers `auto` with
      `--fit on`: what does not fit on the GPU runs on the CPU. Profile
      `configs/llm/qwen3-1.7b-q8_0.env`.
- [x] llama.cpp build: `install_llama_cpp.sh` picks CUDA 12.8 for any NVIDIA GPU (includes
      Pascal / GTX 10xx; CUDA 13 starts at Turing) and checks driver >= 570.26 and
      glibc >= 2.39 (prebuilt CUDA binaries are built on Ubuntu 24.04).
- [x] Nemotron quantization: Q8_0 (bartowski GGUF, 33.5 GB), the closest to the FP8 checkpoint;
      needs a GPU with >= 45 GB. Fallback Q4_K_M (24.7 GB). Profile
      `configs/llm/nemotron-3-nano-30b-a3b-q8_0.env`.
- [x] Scripts (written, not yet run): `scripts/llm/install_llama_cpp.sh` (pinned release b13043:
      b13045 has no Docker image, which Metacentrum needs, so both use b13043),
      `scripts/llm/serve.sh <model>`, `scripts/llm/wait_ready.sh` (polls `/health`).
      `run_agentcf.py` stops at start if the server's model is not `LLM_MODEL`.
- [x] `configs/default.yaml`: `base_url` port 8080, `model` = profile name / `--alias`.
- [ ] (Optional now that Metacentrum works) On the PC: repo + Python venv (`requirements.txt`) + `data/processed/CDs_and_Vinyl_5core.csv`
      (git-ignored, copy it over), then `install_llama_cpp.sh`, `serve.sh qwen3-1.7b-q8_0`,
      `wait_ready.sh` and the smoke test of section 1
      (`.env`: `LLM_MODEL=qwen3-1.7b-q8_0`, `LLM_CONCURRENCY=4`).
- [ ] Paper: the methodology says the FP8 checkpoint served by vLLM; now Q8_0 GGUF on
      llama.cpp (release b13043). Also report llama-server's sampling defaults
      (top_k 40, top_p 0.95, min_p 0.05) next to the AgentCF temperatures.

## 4. Metacentrum job scripts
- [x] Scripts (written, not yet run): `scripts/metacentrum/setup.sh` (once, on a frontend) and
      the PBS job `scripts/metacentrum/agentcf_job.sh` (llama-server + `run_agentcf.py` on one
      GPU node, against a free localhost port; results copied back from scratch).
      The nodes run Debian 12 (glibc 2.36 < 2.39 of the prebuilt binaries), so llama-server runs
      from the official image `ghcr.io/ggml-org/llama.cpp:server-cuda-b13043` (Ubuntu 24.04,
      CUDA 12.8) under Singularity. Default resources: 1 GPU with `gpu_mem=45gb`, 48 GB RAM, 2 h.
- [x] Python environment: conda env (mambaforge module, Python 3.12) in `.venv/`, made by setup.sh.
- [x] Test job 26377823 (2026-12-07): ran on bee1.cerit-sc.cz, H100 NVL 96 GB, driver 610.57
      (>= 570, fine for CUDA 12.8); the GGUF download from Hugging Face works from the nodes.
      Fixed on the way: cache mounted at /mnt in the container, /app on LD_LIBRARY_PATH,
      scp from Windows leaves read-only directories (`chmod -R u+w`).
- [ ] Runtime plan: 7 batches (5 users) took 3:47, ~32 s per batch. A 100-user run has ~35
      batches, so roughly 30 min per run (estimate, not measured). The full grid is
      15 attacks × 5 defenses × 5 targets = 375 runs per dataset and seed. Batches run one
      after another and the server has 32 slots, so several runs could share one server.
- [ ] Data transfer for the full runs: once `<csv>_sample_s<seed>_u100_h8.csv` exists next to
      the 5-core CSV, only the sample is read, so it can replace the big CSV on Metacentrum.
- [ ] LLM answer cache: the job copies `results/llm_cache.sqlite` to scratch and back, so two
      jobs at once overwrite each other's new entries. Decide for the full grid (e.g. one cache
      per job, merged afterwards).

## Later
- [ ] Target selection and per-target candidate lists (test item + target + 8 random)
- [ ] Attacks: P0–P2 × I0–I3, forged reflection F, benign control B (hand-check B rewrites)
- [ ] Defenses: D1 paraphrasing, D2 known-answer + perplexity filter, D3 memory-write check,
      D4 rule-based ranking check (hooks already in `AgentCF`)
- [ ] Experiment runner over the full grid (attacks × defenses × targets × seeds × datasets)
- [ ] Results: ASR@K with Wilson CI, NDCG@K, per dataset
- [ ] Open methodology gaps: number of seeds, popularity bins, which LM computes D2 perplexity
- [ ] Paper: Data section (Amazon Reviews 2023, not Ni et al. 2019 / AgentCF's preprocessed
      data), model quantization, Experiments, Conclusion, abstract

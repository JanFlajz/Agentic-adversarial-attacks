# TODO

## 1. Verify the AgentCF implementation (written, not yet run)
- [ ] `pytest`: parsers, prompts, sampling and the training loop with a fake LLM
- [ ] Smoke test against a live endpoint: `python scripts/run_agentcf.py --dataset cds --users 5`
- [ ] Read `results/agentcf_cds_s0_u5/trace.jsonl`: does the model follow the output formats
      (`Choice:` / `My updated self-introduction:` / `The updated description of the second ...` / `Rank:`)?
      Check `*_parse_failures` in `metrics.json`.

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
- [ ] **Nemotron reasoning switch**: confirm how to disable reasoning output for
      Nemotron-3-Nano (currently `chat_template_kwargs: {enable_thinking: false}`, unverified).

## 3. llama.cpp script for quantized Nemotron
- [ ] Pick a GGUF quantization of NVIDIA-Nemotron-3-Nano-30B-A3B that fits the target GPU
      (quality vs. memory trade-off, e.g. Q8_0 vs Q4_K_M).
- [ ] Script that starts `llama-server` with the OpenAI-compatible API (works with the existing
      `LLMClient`): model path, context size, GPU offload, parallel slots matching
      `llm.concurrency`, reasoning disabled.
- [ ] Health check / wait-until-ready step before experiments start.
- [ ] Update `configs/default.yaml` (`llm.model`, `base_url`) and the paper: the methodology
      currently says the FP8 checkpoint.

## 4. Metacentrum job scripts
- [ ] PBS job script: request a GPU node, set up llama.cpp (module or container), start the
      server on the node, wait for it, run the experiment against `localhost`, copy results back
      from scratch storage.
- [ ] Python environment on Metacentrum (`venv` + `requirements.txt`).
- [ ] Data transfer: `data/` is git-ignored, so copy the needed CSVs (ideally just the cached
      100-user samples) to Metacentrum storage.
- [ ] Decide where the LLM answer cache (`results/llm_cache.sqlite`) lives so that runs reuse it.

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

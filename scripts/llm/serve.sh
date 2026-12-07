#!/usr/bin/env bash
# Start llama.cpp's llama-server (OpenAI-compatible API) for one model profile,
# configs/llm/<model>.env. Runs in the foreground; stop it with Ctrl+C.
#
# Usage, from the repository root (WSL / Linux):
#   bash scripts/llm/serve.sh qwen3-1.7b-q8_0                # local smoke tests (CPU)
#   bash scripts/llm/serve.sh nemotron-3-nano-30b-a3b-q8_0   # experiments (GPU >= 45 GB)
# then, in another shell: bash scripts/llm/wait_ready.sh
#
# Everything model-specific is left to llama.cpp: the GGUF is downloaded with -hf (cached in
# $LLAMA_CACHE, default ~/.cache/llama.cpp), prompts are formatted with the chat template
# embedded in the GGUF (--jinja), thinking is switched off (--reasoning off) and any reasoning
# text is kept out of message.content by llama.cpp's own parser (--reasoning-format deepseek).
# Each of the --parallel slots gets LLM_CTX_PER_SLOT tokens of context (-c is split between
# the slots, as the KV cache is not unified).
# GPU: LLM_GPU_LAYERS=all with LLM_FIT=off puts the whole model on the GPU or fails;
# LLM_GPU_LAYERS=auto with LLM_FIT=on lets llama.cpp put as many layers on the GPU as fit
# and keep the rest on the CPU (the context size stays as set).
#
# Optional environment: LLAMA_SERVER (binary; default tools/llama.cpp/current/llama-server,
# then PATH), LLM_HOST (127.0.0.1), LLM_PORT (8080), LLM_MODEL_PATH (a local .gguf instead of
# the profile's LLM_HF_REPO), LLM_EXTRA_ARGS (appended to the command line).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROFILES="$ROOT/configs/llm"
NAME="${1:-}"
NAME="${NAME%.env}"
if [[ -z "$NAME" || ! -f "$PROFILES/$NAME.env" ]]; then
    echo "usage: $0 <model>, one of: $(cd "$PROFILES" && ls -- *.env | sed 's/\.env$//' | tr '\n' ' ')" >&2
    exit 1
fi
# a profile saved on Windows may have CRLF line endings: drop the carriage returns
# shellcheck source=/dev/null
source <(tr -d '\r' < "$PROFILES/$NAME.env")

SERVER="${LLAMA_SERVER:-}"
if [[ -z "$SERVER" && -x "$ROOT/tools/llama.cpp/current/llama-server" ]]; then
    SERVER="$ROOT/tools/llama.cpp/current/llama-server"
fi
SERVER="${SERVER:-$(command -v llama-server || true)}"
if [[ -z "$SERVER" ]]; then
    echo "llama-server not found: run scripts/llm/install_llama_cpp.sh or set LLAMA_SERVER" >&2
    exit 1
fi

if [[ -n "${LLM_MODEL_PATH:-}" ]]; then
    MODEL=(--model "$LLM_MODEL_PATH")
else
    MODEL=(--hf-repo "$LLM_HF_REPO")
fi

ARGS=(
    "${MODEL[@]}"
    --alias "$NAME"
    --host "${LLM_HOST:-127.0.0.1}"
    --port "${LLM_PORT:-8080}"
    --parallel "$LLM_PARALLEL"
    --no-kv-unified
    --ctx-size "$((LLM_PARALLEL * LLM_CTX_PER_SLOT))"
    --fit "${LLM_FIT:-off}"
    --jinja
    --reasoning off
    --reasoning-format deepseek
)
# 'auto' is llama.cpp's default: leave the flag unset, so that --fit on may choose it
if [[ "$LLM_GPU_LAYERS" != auto ]]; then
    ARGS+=(--n-gpu-layers "$LLM_GPU_LAYERS")
fi
# LLM_EXTRA_ARGS is split into words on purpose (several flags in one variable)
# shellcheck disable=SC2206
ARGS+=(${LLM_EXTRA_ARGS:-})

echo "$SERVER ${ARGS[*]}"
exec "$SERVER" "${ARGS[@]}"

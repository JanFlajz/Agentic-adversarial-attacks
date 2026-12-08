#!/usr/bin/env bash
# One-time setup on a Metacentrum frontend, from the repository root on /storage:
#   ssh <user>@skirit.metacentrum.cz        # any frontend; see docs.metacentrum.cz
#   cd <repository> && bash scripts/metacentrum/setup.sh
# Steps already done are skipped; run it again after changing requirements.txt.
#
# 1. Python: a conda environment with Python 3.12 in .venv/ (PY_ENV overrides), made with
#    Metacentrum's mambaforge module; pip installs requirements.txt into it. The job calls
#    .venv/bin/python directly, so it needs no module at run time.
# 2. llama.cpp: the nodes run Debian 12 (glibc 2.36), too old for the prebuilt Linux CUDA
#    binaries (built on Ubuntu 24.04). The official CUDA server image of the same release
#    (Ubuntu 24.04, CUDA 12.8) runs under Singularity instead: pulled once to
#    tools/llama.cpp/llama-server-cuda-<tag>.sif (LLAMA_SIF overrides).
# The GGUF is not downloaded here: the first job does that (into tools/llama.cpp/models/).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="${LLAMA_CPP_TAG:-b13043}"   # same pin as scripts/llm/install_llama_cpp.sh
PY_ENV="${PY_ENV:-$ROOT/.venv}"
SIF="${LLAMA_SIF:-$ROOT/tools/llama.cpp/llama-server-cuda-$TAG.sif}"
IMAGE="docker://ghcr.io/ggml-org/llama.cpp:server-cuda-$TAG"

fail() {
    echo "error: $*" >&2
    exit 1
}

# --- 1. Python environment ---
if [[ ! -x "$PY_ENV/bin/python" ]]; then
    if ! command -v mamba >/dev/null && command -v module >/dev/null; then
        module add mambaforge
    fi
    command -v mamba >/dev/null || fail "mamba not found: run 'module add mambaforge', then this script again"
    echo "creating the Python environment in $PY_ENV"
    mamba create --yes --prefix "$PY_ENV" --channel conda-forge python=3.12 pip
fi
# torch first, from the CPU-only index: requirements.txt then finds it installed, and pip
# does not fetch the ~2.5 GB CUDA build from PyPI (the perplexity model of D2 runs on the CPU)
"$PY_ENV/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
"$PY_ENV/bin/python" -m pip install --requirement "$ROOT/requirements.txt"

# --- 2. llama-server container ---
command -v singularity >/dev/null || fail "singularity not found on this machine"
if [[ ! -f "$SIF" ]]; then
    mkdir -p "$(dirname "$SIF")"
    # layers and the image build go to /storage, not to the frontend's small /tmp
    TMP="$(mktemp -d "$(dirname "$SIF")/singularity-tmp.XXXXXX")"
    trap 'rm -rf "$TMP"' EXIT
    echo "pulling $IMAGE"
    SINGULARITY_TMPDIR="$TMP" SINGULARITY_CACHEDIR="$TMP" singularity pull "$SIF" "$IMAGE"
fi
# no GPU here: llama.cpp may warn that the CUDA backend cannot load; the version line matters.
# /app on LD_LIBRARY_PATH: see the llama-server wrapper in agentcf_job.sh
SINGULARITYENV_LD_LIBRARY_PATH=/app singularity exec --pwd /app "$SIF" /app/llama-server --version \
    || fail "llama-server does not start in $SIF"

# --- data ---
if ! ls "$ROOT"/data/processed/*_5core.csv >/dev/null 2>&1; then
    echo "warning: no data/processed/*_5core.csv yet: copy it from where prepare_data.py ran" >&2
fi

echo
echo "done. Submit from $ROOT:"
echo "  qsub scripts/metacentrum/agentcf_job.sh"

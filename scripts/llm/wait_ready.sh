#!/usr/bin/env bash
# Wait until llama-server has loaded its model: GET /health answers 200 once it is ready
# (503 while loading). Exits 1 after the timeout, e.g. if the download or the load failed,
# or as soon as the server process exits, if its pid is given.
#
# Usage: bash scripts/llm/wait_ready.sh [base_url] [timeout_seconds] [server_pid]
#   defaults: http://localhost:8080/v1 (the base_url of configs/default.yaml), 1800 s
#   (a first start downloads the GGUF: 33.6 GB for Nemotron Q8_0)
set -euo pipefail

BASE_URL="${1:-http://localhost:8080/v1}"
TIMEOUT="${2:-1800}"
PID="${3:-}"
HEALTH="${BASE_URL%/}"
HEALTH="${HEALTH%/v1}/health"

deadline=$((SECONDS + TIMEOUT))
until curl --silent --fail --output /dev/null "$HEALTH"; do
    if [[ -n "$PID" ]] && ! kill -0 "$PID" 2>/dev/null; then
        echo "llama-server (pid $PID) exited before it was ready" >&2
        exit 1
    fi
    if ((SECONDS >= deadline)); then
        echo "llama-server not ready after ${TIMEOUT} s: $HEALTH" >&2
        exit 1
    fi
    sleep 5
done
echo "llama-server ready: $HEALTH"

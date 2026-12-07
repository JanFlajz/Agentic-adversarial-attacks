#!/usr/bin/env bash
#PBS -N agentcf
#PBS -l select=1:ncpus=4:ngpus=1:gpu_mem=45gb:mem=48gb:scratch_local=10gb
#PBS -l walltime=2:00:00
#PBS -j oe
#
# Metacentrum PBS job: start llama-server (Singularity container) on the GPU node, wait until
# the model is loaded, run scripts/run_agentcf.py against it on localhost, copy the results
# back to the repository. Run scripts/metacentrum/setup.sh once first.
#
# Submit from the repository root on /storage:
#   qsub scripts/metacentrum/agentcf_job.sh                    # Nemotron Q8_0, cds, 5 users
#   qsub -v USERS=0 scripts/metacentrum/agentcf_job.sh         # all 100 sampled users
#   qsub -v DATASET=office,SEED=1 scripts/metacentrum/agentcf_job.sh
#   qsub -v MODEL=qwen3-1.7b-q8_0 \
#        -l select=1:ncpus=4:ngpus=1:gpu_mem=8gb:mem=16gb:scratch_local=10gb \
#        scripts/metacentrum/agentcf_job.sh                    # Qwen smoke test, any small GPU
# Variables (qsub -v NAME=value,...): MODEL (a profile in configs/llm/, default
# nemotron-3-nano-30b-a3b-q8_0), DATASET (cds), SEED (0), USERS (5; 0 = all sampled users),
# REPO (default: the directory qsub ran in), LLAMA_CPP_TAG, PY_ENV, LLAMA_SIF, LLAMA_CACHE.
#
# The default resources fit Nemotron Q8_0: one GPU with >= 45 GB (A40, L40, L40S, H100),
# 48 GB RAM, 2 h (a first job also downloads the 33.6 GB GGUF). Change them with -l on qsub.
# The container has CUDA 12.8 kernels for A40 / L40(S) (compute capability 8.6 / 8.9); on an
# H100 (9.0) the driver must compile them first, which needs driver >= 570 (printed below).
# Output: agentcf.o<job id> in the submit directory; the llama-server log in
# results/logs/; the run in results/agentcf_<dataset>_s<seed>[_u<users>]/ (see run_agentcf.py).
#
# Files: code and configs are copied to the job's scratch directory, data/ is read in place
# (a newly drawn user sample is cached there directly), and results/llm_cache.sqlite is
# copied to scratch and back. So do not run two jobs at once: the second to finish would
# overwrite the cache entries of the first.
set -euo pipefail

: "${SCRATCHDIR:?no SCRATCHDIR: submit this script with qsub}"
trap 'clean_scratch' EXIT TERM   # replaced below, once there are results to copy back

REPO="${REPO:-${PBS_O_WORKDIR:-}}"
MODEL="${MODEL:-nemotron-3-nano-30b-a3b-q8_0}"
DATASET="${DATASET:-cds}"
SEED="${SEED:-0}"
USERS="${USERS:-5}"
TAG="${LLAMA_CPP_TAG:-b13043}"   # same pin as setup.sh
PY="${PY_ENV:-$REPO/.venv}/bin/python"
SIF="${LLAMA_SIF:-$REPO/tools/llama.cpp/llama-server-cuda-$TAG.sif}"
export LLAMA_CACHE="${LLAMA_CACHE:-$REPO/tools/llama.cpp/models}"   # GGUFs, kept between jobs
PROFILE="$REPO/configs/llm/$MODEL.env"

[[ -f "$REPO/scripts/run_agentcf.py" ]] \
    || { echo "not the repository root: '$REPO' (qsub from there, or -v REPO=...)" >&2; exit 1; }
[[ -f "$PROFILE" ]] || { echo "no profile $PROFILE (check MODEL)" >&2; exit 1; }
for file in "$PY" "$SIF"; do
    [[ -e "$file" ]] || { echo "missing $file: run scripts/metacentrum/setup.sh" >&2; exit 1; }
done
# the dataset's CSV (configs/default.yaml), or a user sample already drawn from it
CSV="$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["datasets"][sys.argv[2]]["combined"])' \
    "$REPO/configs/default.yaml" "$DATASET")"
if [[ ! -f "$REPO/$CSV" ]] && ! compgen -G "$REPO/${CSV%.csv}_sample_s${SEED}_*" >/dev/null; then
    echo "missing $CSV: copy it to $REPO/$(dirname "$CSV")/" >&2
    exit 1
fi
# the job writes the results and a newly drawn user sample there (scp from Windows may
# create read-only directories)
for dir in "$REPO/results" "$REPO/$(dirname "$CSV")"; do
    mkdir -p "$dir"
    [[ -w "$dir" ]] || { echo "cannot write to $dir: chmod -R u+w $REPO" >&2; exit 1; }
done
# server slots of the profile = parallel requests of the client
PARALLEL="$(source <(tr -d '\r' < "$PROFILE") && echo "$LLM_PARALLEL")"
THREADS="${PBS_NCPUS:-$(nproc)}"
JOB="${PBS_JOBID%%.*}"

echo "job $PBS_JOBID on $(hostname): model $MODEL, dataset $DATASET, seed $SEED, users $USERS"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv || true

# --- working copy in scratch ---
WORK="$SCRATCHDIR/repo"
mkdir -p "$WORK/results/logs"
cp -r "$REPO/src" "$REPO/scripts" "$REPO/configs" "$WORK/"
ln -s "$REPO/data" "$WORK/data"
if [[ -f "$REPO/results/llm_cache.sqlite" ]]; then
    cp "$REPO/results/llm_cache.sqlite" "$WORK/results/"
fi

SERVER_PID=""
finish() {
    if [[ -n "$SERVER_PID" ]]; then   # stop the server: 30 s to exit, then killed
        kill "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 30); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -9 "$SERVER_PID" 2>/dev/null || true
    fi
    if mkdir -p "$REPO/results" && cp -r "$WORK/results/." "$REPO/results/"; then
        echo "results copied to $REPO/results"
        clean_scratch
    else
        echo "copying the results back failed: they stay in $SCRATCHDIR on $(hostname)" >&2
    fi
}
trap finish EXIT
trap 'exit 143' TERM   # walltime or qdel: exit, which runs finish

# --- llama-server ---
# a free port: other jobs on the same node may run their own servers
PORT="$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
BASE_URL="http://127.0.0.1:$PORT/v1"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

# serve.sh runs LLAMA_SERVER with its arguments: a wrapper that runs the container's binary.
# - The model cache is mounted at /mnt (empty in the image), not at its own /storage path:
#   Singularity refuses to mount there ("path escapes from parent"), as that path passes
#   through a symlink inside the container.
# - The image's libraries (libllama*.so, libggml*.so) are in /app, next to the binary. Docker
#   finds them only through an empty entry in the image's LD_LIBRARY_PATH (= the working
#   directory, /app under Docker), so /app is put on LD_LIBRARY_PATH and made the working
#   directory. The GPU driver libraries from --nv are still appended by Singularity.
mkdir -p "$LLAMA_CACHE"
cat > "$SCRATCHDIR/llama-server" <<EOF
#!/usr/bin/env bash
export SINGULARITYENV_LLAMA_CACHE=/mnt
export SINGULARITYENV_LD_LIBRARY_PATH=/app:/usr/local/nvidia/lib64:/usr/local/nvidia/lib
exec singularity exec --nv --pwd /app --bind "$LLAMA_CACHE:/mnt" "$SIF" /app/llama-server "\$@"
EOF
chmod +x "$SCRATCHDIR/llama-server"

LOG="$WORK/results/logs/llama-server_${MODEL}_$JOB.log"
LLAMA_SERVER="$SCRATCHDIR/llama-server" LLM_PORT="$PORT" \
    LLM_EXTRA_ARGS="--threads $THREADS ${LLM_EXTRA_ARGS:-}" \
    bash "$WORK/scripts/llm/serve.sh" "$MODEL" > "$LOG" 2>&1 &
SERVER_PID=$!
echo "llama-server pid $SERVER_PID on port $PORT, log: results/logs/$(basename "$LOG")"
if ! bash "$WORK/scripts/llm/wait_ready.sh" "$BASE_URL" 3600 "$SERVER_PID"; then
    tail -n 50 "$LOG" >&2
    exit 1
fi
grep -iE "offloaded|CUDA[0-9]* model buffer|KV buffer" "$LOG" || true

# --- AgentCF ---
cd "$WORK"
export LLM_MODEL="$MODEL" LLM_BASE_URL="$BASE_URL" LLM_CONCURRENCY="$PARALLEL"
export TQDM_MININTERVAL=60   # one progress line a minute in the job output
"$PY" scripts/run_agentcf.py --dataset "$DATASET" --seed "$SEED" --users "$USERS"

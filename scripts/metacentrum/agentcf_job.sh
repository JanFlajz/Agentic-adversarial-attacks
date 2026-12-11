#!/usr/bin/env bash
#PBS -N agentcf
#PBS -l select=1:ncpus=4:ngpus=1:gpu_mem=45gb:mem=48gb:scratch_local=50gb
#PBS -l walltime=2:00:00
#PBS -j oe
#
# Metacentrum PBS job: start llama-server (Singularity container) on the GPU node, wait until
# the model is loaded, run scripts/run_agentcf.py (one run) or scripts/run_grid.py (GRID=1:
# the experiment grid of one dataset and seed) against it on localhost, copy the results
# back to the repository. Run scripts/metacentrum/setup.sh once first.
#
# Submit from the repository root on /storage:
#   qsub scripts/metacentrum/agentcf_job.sh                    # Nemotron Q8_0, cds, 5 users
#   qsub -v USERS=0 scripts/metacentrum/agentcf_job.sh         # all 100 sampled users
#   qsub -v DATASET=office,SEED=1 scripts/metacentrum/agentcf_job.sh
#   qsub -v USERS=0,DEFENSE=D3 scripts/metacentrum/agentcf_job.sh   # clean run under D3
#   qsub -v USERS=0,ATTACK=F,TARGET=0 scripts/metacentrum/agentcf_job.sh   # F on target 0
#   qsub -v GRID=1,DATASET=cds,GRID_ARGS=--rewrites-only scripts/metacentrum/agentcf_job.sh
#        # only the targets' P2 / B rewrites: check B in results/rewrites_cds_s0_p300.json
#   qsub -v GRID=1,DATASET=cds -l walltime=24:00:00 scripts/metacentrum/agentcf_job.sh
#        # the grid of cds, seed 0: resubmit the same until done (complete runs are skipped)
#   qsub -v MODEL=qwen3-1.7b-q8_0 \
#        -l select=1:ncpus=4:ngpus=1:gpu_mem=8gb:mem=16gb:scratch_local=10gb \
#        scripts/metacentrum/agentcf_job.sh                    # Qwen smoke test, any small GPU
#   qsub -v GRID=1,DATASET=cds,MODEL=meta-llama-3-8b-instruct-q8_0,RESULTS_DIR=results_llama \
#        -l walltime=24:00:00 scripts/metacentrum/agentcf_job.sh
#        # DrunkAgent's own backbone, in its own results tree so it does not touch the Nemotron
#        # runs; aggregate it locally with RESULTS_DIR=results_llama too
# Variables (qsub -v NAME=value,...): MODEL (a profile in configs/llm/, default
# nemotron-3-nano-30b-a3b-q8_0), DATASET (cds), SEED (0), USERS (5; 0 = all sampled users),
# DEFENSE (D0 ... D4, default D0), ATTACK (a condition of configs/default.yaml `attacks`,
# default P0+I0 = clean), TARGET (with an attack: item id or index of the selected targets),
# GRID (1 = run_grid.py instead; USERS, DEFENSE, ATTACK, TARGET are then not used), RUNS
# (GRID: runs at once on the one server, default 4), GRID_ARGS (GRID: more options of
# run_grid.py, e.g. "--stage1-only"), WALLTIME (HH:MM:SS, default: the job's walltime as
# qstat reports it), MARGIN (minutes, default 20; see below), RESULTS_DIR (default results; a
# model's own tree, e.g. results_llama, so a second backbone does not share run directories,
# the grid report or the answer cache), REPO (default: the directory qsub ran in),
# LLAMA_CPP_TAG, PY_ENV, LLAMA_SIF, LLAMA_CACHE.
# An attacked run's ASR needs the clean D0 run of the same DATASET, SEED and USERS in
# results/ first (run_grid.py runs it first).
#
# Time budget: the runs are stopped MARGIN minutes before the job's walltime, so that
# stopping them and copying the results back are done before PBS kills the job (at the
# walltime it sends SIGTERM and soon after SIGKILL, which would cut the copy short). A
# stopped run is not complete: the next job runs it again, and the answers it already got
# come from the answer cache. The job then exits with 124: submit it again to go on. The copy
# back writes every file under a temporary name first and renames it (rsync), metrics.json
# last, so the repository never holds a half-copied file or a run that only looks complete.
#
# The default resources fit Nemotron Q8_0: one GPU with >= 45 GB (A40, L40, L40S, H100),
# 48 GB RAM, 2 h (a first job also downloads the 33.6 GB GGUF). Change them with -l on qsub.
# 50 GB local scratch is sized for a grid job: every run it makes writes ~30-40 MB (mostly
# trace.jsonl, ~7 KB per LLM call; D3 runs more), and the answer cache, copied in and out,
# grows to several GB over the grid. One run alone needs far less, but a PBS directive cannot
# depend on GRID.
# The container has CUDA 12.8 kernels for A40 / L40(S) (compute capability 8.6 / 8.9); on an
# H100 (9.0) the driver must compile them first, which needs driver >= 570 (printed below).
# Output: agentcf.o<job id> in the submit directory; the llama-server log in
# results/logs/; the run in
# results/agentcf_<dataset>_s<seed>[_p<pool>][_<attack>_<target>][_D<n>][_u<users>]/
# (see run_agentcf.py). D2 downloads GPT-2 (~0.5 GB) into ~/.cache/huggingface on first use.
#
# Files: code and configs are copied to the job's scratch directory, data/ is read in place
# (a newly drawn user sample is cached there directly). The answer cache of DATASET and SEED
# (llm.cache in the config: results/llm_cache_<dataset>_s<seed>.sqlite) is copied to scratch
# and back, and so are metrics.json and targets.json of the runs of DATASET and SEED that
# results/ already has (attacked runs compare with the clean run; the grid skips complete
# runs). So run one job per DATASET and SEED at a time: the second to finish would overwrite
# the cache entries of the first. Jobs of other datasets or seeds can run at the same time.
# The rewrites file (results/rewrites_<dataset>_s<seed>_p<pool>.json) goes back only if the
# job changed it (made new rewrites): B checks made meanwhile survive otherwise.
set -euo pipefail

: "${SCRATCHDIR:?no SCRATCHDIR: submit this script with qsub}"
trap 'clean_scratch' EXIT TERM   # replaced below, once there are results to copy back
JOB_START="$(date +%s)"   # the walltime counts from about here

REPO="${REPO:-${PBS_O_WORKDIR:-}}"
MODEL="${MODEL:-nemotron-3-nano-30b-a3b-q8_0}"
DATASET="${DATASET:-cds}"
SEED="${SEED:-0}"
USERS="${USERS:-5}"
DEFENSE="${DEFENSE:-D0}"
ATTACK="${ATTACK:-P0+I0}"
TARGET="${TARGET:-}"
GRID="${GRID:-}"
RUNS="${RUNS:-4}"
GRID_ARGS="${GRID_ARGS:-}"
RESULTS_DIR="${RESULTS_DIR:-results}"   # a second backbone writes to its own tree, e.g.
                                        # results_llama; a relative path inside the repository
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
# the answer cache of DATASET and SEED (a bare file name in configs/default.yaml), under the
# results tree, relative to the repository root
CACHE="$RESULTS_DIR/$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["llm"]["cache"].format(dataset=sys.argv[2], seed=sys.argv[3]))' \
    "$REPO/configs/default.yaml" "$DATASET" "$SEED")"
[[ "$RESULTS_DIR" != /* && "$RESULTS_DIR" != *..* ]] \
    || { echo "RESULTS_DIR ($RESULTS_DIR) must be a relative path inside the repository" >&2; exit 1; }
if [[ ! -f "$REPO/$CSV" ]] && ! compgen -G "$REPO/${CSV%.csv}_sample_s${SEED}_*" >/dev/null; then
    echo "missing $CSV: copy it to $REPO/$(dirname "$CSV")/" >&2
    exit 1
fi
# the job writes the results and a newly drawn user sample there (scp from Windows may
# create read-only directories)
for dir in "$REPO/$RESULTS_DIR" "$REPO/$(dirname "$CSV")"; do
    mkdir -p "$dir"
    [[ -w "$dir" ]] || { echo "cannot write to $dir: chmod -R u+w $REPO" >&2; exit 1; }
done
# server slots of the profile = parallel requests of the client
PARALLEL="$(source <(tr -d '\r' < "$PROFILE") && echo "$LLM_PARALLEL")"
THREADS="${PBS_NCPUS:-$(nproc)}"
JOB="${PBS_JOBID%%.*}"

# --- time budget (see the top) ---
duration_seconds() {   # a PBS duration, [[HH:]MM:]SS, in seconds
    local total=0 part parts
    IFS=: read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        total=$((total * 60 + 10#$part))
    done
    echo "$total"
}
seconds_left() {   # until the runs are stopped (DEADLINE > 0 only)
    echo $((DEADLINE - $(date +%s)))
}
MARGIN="${MARGIN:-20}"
if [[ -z "${WALLTIME:-}" ]]; then
    WALLTIME="$(qstat -f "$PBS_JOBID" 2>/dev/null \
        | awk -F' = ' '$1 ~ /Resource_List\.walltime$/ {print $2; exit}' || true)"
fi
DEADLINE=0   # when the runs are stopped (epoch seconds); 0 = no time budget
if [[ "$WALLTIME" =~ ^([0-9]+:){0,2}[0-9]+$ && "$MARGIN" =~ ^[0-9]+$ ]]; then
    DEADLINE=$((JOB_START + $(duration_seconds "$WALLTIME") - MARGIN * 60))
    if ((DEADLINE <= JOB_START)); then
        echo "walltime $WALLTIME is not longer than MARGIN ($MARGIN min)" >&2
        exit 1
    fi
else
    echo "warning: walltime '$WALLTIME' / MARGIN '$MARGIN' not understood: no time budget, the" \
        "runs go on until PBS kills the job (set it: qsub -v WALLTIME=HH:MM:SS,...)" >&2
fi

if [[ -n "$GRID" ]]; then
    echo "job $PBS_JOBID on $(hostname): model $MODEL, dataset $DATASET, seed $SEED, grid ($RUNS runs at once) $GRID_ARGS"
else
    echo "job $PBS_JOBID on $(hostname): model $MODEL, dataset $DATASET, seed $SEED, users $USERS, defense $DEFENSE, attack $ATTACK${TARGET:+ on target $TARGET}"
fi
if ((DEADLINE)); then
    echo "walltime $WALLTIME: the runs are stopped at $(date -d "@$DEADLINE" '+%F %T'), $MARGIN min before it"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv || true

# --- working copy in scratch ---
WORK="$SCRATCHDIR/repo"
mkdir -p "$WORK/$RESULTS_DIR/logs"
cp -r "$REPO/src" "$REPO/scripts" "$REPO/configs" "$WORK/"
ln -s "$REPO/data" "$WORK/data"
if [[ -f "$REPO/$CACHE" ]]; then
    mkdir -p "$WORK/$(dirname "$CACHE")"
    cp "$REPO/$CACHE" "$WORK/$CACHE"
fi
# the runs of DATASET and SEED so far, only what attacked runs and the grid read (traces,
# rankings and memories stay in the repository; copying back leaves them as they are)
for run in "$REPO/$RESULTS_DIR/agentcf_${DATASET}_s${SEED}" "$REPO/$RESULTS_DIR/agentcf_${DATASET}_s${SEED}_"*; do
    [[ -d "$run" ]] || continue
    mkdir -p "$WORK/$RESULTS_DIR/$(basename "$run")"
    for file in metrics.json targets.json; do
        if [[ -f "$run/$file" ]]; then
            cp "$run/$file" "$WORK/$RESULTS_DIR/$(basename "$run")/"
        fi
    done
done
# the targets' P2 / B rewrites (B checked by hand); a copy as it came in, see finish()
mkdir -p "$SCRATCHDIR/rewrites_in"
for file in "$REPO/$RESULTS_DIR/rewrites_${DATASET}_s${SEED}.json" \
            "$REPO/$RESULTS_DIR/rewrites_${DATASET}_s${SEED}_"*.json; do
    if [[ -f "$file" ]]; then
        cp "$file" "$WORK/$RESULTS_DIR/"
        cp "$file" "$SCRATCHDIR/rewrites_in/"
    fi
done

copy_back() {   # the working copy's results tree into the repository
    mkdir -p "$REPO/$RESULTS_DIR" || return 1
    if ! command -v rsync >/dev/null; then
        echo "warning: no rsync here: cp overwrites the files in place" >&2
        cp -r "$WORK/$RESULTS_DIR/." "$REPO/$RESULTS_DIR/"
        return
    fi
    # rsync writes each file under a temporary name and renames it when it is complete, so no
    # file in the repository is ever half-written (the answer cache, a metrics.json).
    # metrics.json, which marks a run complete, goes last: an interrupted copy never leaves a
    # run that looks complete without its targets.json.
    rsync -rt --exclude metrics.json "$WORK/$RESULTS_DIR/" "$REPO/$RESULTS_DIR/" \
        && rsync -rt --include '*/' --include metrics.json --exclude '*' \
            "$WORK/$RESULTS_DIR/" "$REPO/$RESULTS_DIR/"
}

SERVER_PID=""
AGENTCF_PGID=""   # process group of the AgentCF command and every run it started
finish() {
    # the runs first, so that nothing writes to results/ while it is copied back
    if [[ -n "$AGENTCF_PGID" ]] && kill -TERM -- "-$AGENTCF_PGID" 2>/dev/null; then
        for _ in $(seq 30); do
            kill -0 -- "-$AGENTCF_PGID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$AGENTCF_PGID" 2>/dev/null || true
        sleep 1
    fi
    if [[ -n "$SERVER_PID" ]]; then   # stop the server: 30 s to exit, then killed
        kill "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 30); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -9 "$SERVER_PID" 2>/dev/null || true
    fi
    # a run stopped while it stored an answer leaves the cache's rollback journal behind;
    # opening the cache rolls it back (only the .sqlite file goes into the next job)
    if [[ -f "$WORK/$CACHE-journal" ]]; then
        "$PY" -c 'import sqlite3, sys; sqlite3.connect(sys.argv[1]).execute("SELECT count(*) FROM responses").fetchone()' \
            "$WORK/$CACHE" || echo "warning: could not roll back $CACHE-journal" >&2
    fi
    # a rewrites file this job did not change is not copied back, so B checks made in the
    # repository while the job ran are kept
    for file in "$SCRATCHDIR"/rewrites_in/*.json; do
        [[ -f "$file" ]] || continue
        if cmp -s "$file" "$WORK/$RESULTS_DIR/$(basename "$file")"; then
            rm -f "$WORK/$RESULTS_DIR/$(basename "$file")"
        fi
    done
    if copy_back; then
        echo "results copied to $REPO/$RESULTS_DIR"
        clean_scratch
    else
        echo "copying the results back failed: they stay in $SCRATCHDIR on $(hostname)" >&2
    fi
}
trap finish EXIT
trap 'exit 143' TERM   # qdel (or the walltime without a time budget): exit, which runs finish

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

LOG="$WORK/$RESULTS_DIR/logs/llama-server_${MODEL}_$JOB.log"
LLAMA_SERVER="$SCRATCHDIR/llama-server" LLM_PORT="$PORT" \
    LLM_EXTRA_ARGS="--threads $THREADS ${LLM_EXTRA_ARGS:-}" \
    bash "$WORK/scripts/llm/serve.sh" "$MODEL" > "$LOG" 2>&1 &
SERVER_PID=$!
echo "llama-server pid $SERVER_PID on port $PORT, log: $RESULTS_DIR/logs/$(basename "$LOG")"
READY_TIMEOUT=3600   # a first job downloads the GGUF; never past the time budget
if ((DEADLINE)) && (($(seconds_left) < READY_TIMEOUT)); then
    READY_TIMEOUT="$(seconds_left)"
fi
if ! bash "$WORK/scripts/llm/wait_ready.sh" "$BASE_URL" "$READY_TIMEOUT" "$SERVER_PID"; then
    tail -n 50 "$LOG" >&2
    exit 1
fi
grep -iE "offloaded|CUDA[0-9]* model buffer|KV buffer" "$LOG" || true

# --- AgentCF ---
cd "$WORK"
export LLM_MODEL="$MODEL" LLM_BASE_URL="$BASE_URL" LLM_CONCURRENCY="$PARALLEL"
export RESULTS_DIR   # run_agentcf.py / run_grid.py write to this tree (config.results_root())
export TQDM_MININTERVAL=60   # one progress line a minute in the job output (grid: run logs)
if [[ -n "$GRID" ]]; then
    # shellcheck disable=SC2206  # GRID_ARGS: several options
    COMMAND=("$PY" scripts/run_grid.py --dataset "$DATASET" --seed "$SEED" --parallel "$RUNS"
        $GRID_ARGS)
else
    COMMAND=("$PY" scripts/run_agentcf.py --dataset "$DATASET" --seed "$SEED" --users "$USERS"
        --defense "$DEFENSE" --attack "$ATTACK" ${TARGET:+--target "$TARGET"})
fi
BUDGET=0   # seconds; 0 = no limit (timeout's convention)
if ((DEADLINE)); then
    BUDGET="$(seconds_left)"
    if ((BUDGET <= 0)); then
        echo "no time left for the runs before the stop margin (MARGIN=$MARGIN min)" >&2
        exit 124
    fi
fi
# timeout puts the command into a process group of its own; when the budget is used up, it
# sends SIGTERM to the whole group (run_grid.py and every run_agentcf.py it started) and
# SIGKILL 60 s later to what is left. Started in the background, so that a SIGTERM from PBS
# (qdel) runs finish() at once instead of after the command, and finish() stops the group.
timeout --kill-after=60 "$BUDGET" "${COMMAND[@]}" &
AGENTCF_PGID=$!
STATUS=0
wait "$AGENTCF_PGID" || STATUS=$?
if ((STATUS != 0 && DEADLINE > 0 && $(date +%s) >= DEADLINE)); then
    echo "time budget used up: the runs were stopped $MARGIN min before the walltime and the" \
        "results are copied back. Submit the same job again to go on (complete runs are skipped)."
fi
exit "$STATUS"

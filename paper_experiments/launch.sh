#!/usr/bin/env bash
# Run a job list in parallel. Each line of the job file: <env> <runner arguments...>
#   env = qlh (qlearn + HGQ2 + conifer) or qlk (qlearn + qkeras-v3); they must be separate environments.
# Required environment variables: QLH_PY, QLK_PY (interpreters), OUT (result folder).
# Optional: QLH_PYTHONPATH, QLK_PYTHONPATH, QLEARN_PE_PYLIB, QLEARN_PE_CACHE, JOBS (parallel jobs, default 4),
#           THREADS_PER_JOB (default 2).
# Runs that finished are skipped by the runner, so the same job file can be launched again after a stop.
set -u
JOBFILE=${1:?usage: launch.sh jobs.txt}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/logs"
export KERAS_BACKEND=jax
# a few threads per job; restricting XLA to a single thread made some JAX compiles take most of an hour
export OMP_NUM_THREADS=${THREADS_PER_JOB:-2} OPENBLAS_NUM_THREADS=${THREADS_PER_JOB:-2} MKL_NUM_THREADS=${THREADS_PER_JOB:-2}

run_one() {
    local env=$1; shift
    local name
    name=$(echo "$@" | sed -E 's/--([a-z-]+) /\1=/g; s/ /__/g')
    if [ "$env" = qlh ]; then py=$QLH_PY; pp=${QLH_PYTHONPATH:-}; else py=$QLK_PY; pp=${QLK_PYTHONPATH:-}; fi
    PATH="$(dirname "$py"):$PATH" PYTHONPATH="$pp" "$py" "$HERE/runner.py" "$@" --out "$OUT" \
        > "$OUT/logs/$name.log" 2>&1
    local rc=$?
    echo "$(date +%H:%M:%S) exit=$rc $env $*" >> "$OUT/logs/_progress.txt"
}
export -f run_one
export HERE

grep -v '^\s*#' "$JOBFILE" | grep -v '^\s*$' | xargs -P "${JOBS:-4}" -L 1 bash -c 'run_one "$@"' _
echo "$(date +%H:%M:%S) all jobs finished" >> "$OUT/logs/_progress.txt"

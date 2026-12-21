#!/usr/bin/env bash
# Pack this folder for a Zenodo upload: code, pinned environments, Dockerfile, baselines.
# Data, environments and caches are left out; add results/ and figures/ with INCLUDE_RESULTS=1.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
name=${1:-qlearn-paper-experiments}
ex=(--exclude='./data' --exclude='./envs' --exclude='*/__pycache__' --exclude='*.pyc' --exclude='./.ruff_cache'
    --exclude='*/.gm_tmp' --exclude='./*.tar.gz')
[ "${INCLUDE_RESULTS:-0}" = 1 ] || ex+=(--exclude='./results' --exclude='./figures')
tar -C "$HERE" "${ex[@]}" --transform "s,^\.,$name," -czf "/tmp/$name.tar.gz" .
mv "/tmp/$name.tar.gz" "$HERE/"
tar -tzf "$HERE/$name.tar.gz" | sed 's/^/  /'
ls -l "$HERE/$name.tar.gz"

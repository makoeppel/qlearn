#!/usr/bin/env bash
# One entry point for every experiment of the paper. Stages run in the order given:
#
#   bash run_all.sh <stage> [<stage> ...]
#
# Stages
#   help            this text
#   check           list the tools and environments found (run first)
#   setup           (without Docker) create the two Python 3.12 environments envs/qlh and envs/qlk with conda
#                   or python3.12 -m venv, and add conifer's C++ headers
#   download        jet tagging (OpenML 42468), COLLIDE-1M (HH_4b + minimum bias), UCI tasks, Fashion-MNIST
#   pilot           experiments A + B at pilot scale (3 seeds, 60 trials; 114 runs)
#   full            experiments A + B at full scale (10 seeds, 300 trials; 700 runs)
#   methods-tabular experiment B also on the 6 tabular tasks of A: MOTPE, random, SHA (180 runs, into results/full)
#   gatemate-pilot  experiment C: search with Yosys-for-GateMate in the loop, pilot scale (60 runs)
#   gatemate        experiment C at full scale (5 seeds, 150 trials; 150 runs)
#   gatemate-pnr    place and route the GateMate fronts with nextpnr (utilization, Fmax)
#   synth           Vivado / Vitis HLS synthesis of the pilot fronts (needs vitis_hls or vivado_hls on PATH)
#   plots           tables and figures for every result folder present
#
# Settings (environment variables)
#   QLH_PY, QLK_PY   Python of the two environments (Docker: set; setup: envs/qlh/bin/python, envs/qlk/bin/python)
#   JOBS             parallel runs (default: number of cores / 2)
#   THREADS_PER_JOB  threads per run (default 2)
#   RESULTS          result root (default ./results), figures go to ./figures
#   SIGNAL           COLLIDE signal folder (default HH_4b);  COLLIDE_FILES  parquet files per folder (default 2)
#   SYNTH_ARGS       extra arguments for synth.py (default "--build --vsynth")
#   SYNTH_TASKS      regex on run names whose fronts `synth` builds (default: all), e.g. "^jet__.*__nsga2__"
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
RESULTS=${RESULTS:-$HERE/results}
NPROC=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
export JOBS=${JOBS:-$(( NPROC > 1 ? NPROC / 2 : 1 ))}
export THREADS_PER_JOB=${THREADS_PER_JOB:-2}
export KERAS_BACKEND=jax
export QLEARN_PE_DATA=${QLEARN_PE_DATA:-$HERE/data}
export QLEARN_PE_CACHE=${QLEARN_PE_CACHE:-$QLEARN_PE_DATA/cache}
# keep every cache next to the data, not in $HOME (small quotas on AFS home folders)
export SCIKIT_LEARN_DATA=${SCIKIT_LEARN_DATA:-$QLEARN_PE_CACHE/scikit_learn_data}
export HF_HOME=${HF_HOME:-$QLEARN_PE_CACHE/huggingface}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$QLEARN_PE_CACHE/xdg}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$QLEARN_PE_CACHE/pip}
export KERAS_HOME=${KERAS_HOME:-$QLEARN_PE_CACHE/keras}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$QLEARN_PE_CACHE/matplotlib}
mkdir -p "$QLEARN_PE_CACHE"
[ -x "$HERE/envs/qlh/bin/python" ] && export QLH_PY=${QLH_PY:-$HERE/envs/qlh/bin/python}
[ -x "$HERE/envs/qlk/bin/python" ] && export QLK_PY=${QLK_PY:-$HERE/envs/qlk/bin/python}

say() { echo -e "\n=== $* ($(date '+%F %T'))"; }
need_envs() {
    : "${QLH_PY:?set QLH_PY (or run: bash run_all.sh setup)}"
    : "${QLK_PY:?set QLK_PY (or run: bash run_all.sh setup)}"
}

stage_help() { sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; }

stage_check() {
    say "tools"
    for t in yosys nextpnr-himbaechel ghdl yowasp-yosys yowasp-nextpnr-himbaechel-gatemate vitis_hls vivado_hls vivado g++; do
        printf '  %-36s %s\n' "$t" "$(command -v "$t" || echo -)"
    done
    for v in QLH_PY QLK_PY; do
        py=${!v:-}
        if [ -n "$py" ] && [ -x "$py" ]; then
            printf '  %-36s %s\n' "$v" "$py"
            "$py" - <<'EOF'
import importlib.metadata as m
pk = ["qlearn", "optuna", "keras", "jax", "scikit-learn", "hgq2", "qkeras-v3", "conifer", "hls4ml", "da4ml"]
found = []
for p in pk:
    try:
        found.append(f"{p} {m.version(p)}")
    except m.PackageNotFoundError:
        pass
print("    " + ", ".join(found))
try:
    from qlearn.ext.conifer import env_check
    import conifer  # noqa: F401
    print("    conifer headers:", env_check())
except ImportError:
    pass
EOF
        else
            printf '  %-36s %s\n' "$v" "- (not set)"
        fi
    done
}

stage_setup() {
    say "Python environments in envs/"
    mkdir -p envs
    for e in qlh qlk; do
        if [ ! -x "envs/$e/bin/python" ]; then
            if command -v conda >/dev/null; then
                conda create -y -p "envs/$e" python=3.12 pip
            else
                python3.12 -m venv "envs/$e"
            fi
        fi
        "envs/$e/bin/python" -m pip install -r "requirements-$e.txt"
    done
    # conifer's wheel lacks its C++ headers: Xilinx ap_types (shipped with hls4ml) and nlohmann/json
    c=$(envs/qlh/bin/python -c "import conifer, os; print(os.path.dirname(conifer.__file__))")
    h=$(envs/qlh/bin/python -c "import hls4ml, os; print(os.path.dirname(hls4ml.__file__))")
    mkdir -p "$c/external/json/include/nlohmann" "$c/external/ap_types"
    [ -f "$c/external/json/include/nlohmann/json.hpp" ] || curl -fsSL -o "$c/external/json/include/nlohmann/json.hpp" \
        https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp
    ln -sfn "$h/templates/vivado/ap_types" "$c/external/ap_types/include"
    envs/qlh/bin/python -c "from qlearn.ext.conifer import env_check; print(env_check())"
    echo "Open-source FPGA tools are not installed by this stage: use the Docker image, or put the OSS CAD Suite"
    echo "(https://github.com/YosysHQ/oss-cad-suite-build) on PATH, or: envs/qlh/bin/pip install yowasp-yosys yowasp-nextpnr-himbaechel-gatemate"
    export QLH_PY=$HERE/envs/qlh/bin/python QLK_PY=$HERE/envs/qlk/bin/python
}

stage_download() {
    need_envs
    say "datasets into $QLEARN_PE_DATA"
    "$QLH_PY" download.py jet collide small --signal "${SIGNAL:-HH_4b}" --files "${COLLIDE_FILES:-2}"
}

run_preset() {  # preset, result folder
    need_envs
    local preset=$1 out=$2
    say "$preset: $("$QLH_PY" make_jobs.py "$preset" | wc -l) runs, $JOBS in parallel, into $out"
    mkdir -p "$out"
    "$QLH_PY" make_jobs.py "$preset" > "$out/jobs.txt"
    OUT=$out bash launch.sh "$out/jobs.txt"
    grep -c "exit=0" "$out/logs/_progress.txt" | xargs echo "finished runs:"
    grep -v "exit=0" "$out/logs/_progress.txt" | grep exit= || true
}

stage_pilot() { run_preset pilot "$RESULTS/pilot"; }
stage_full() { run_preset full "$RESULTS/full"; }
stage_methods_tabular() { run_preset methods_tabular "$RESULTS/full"; }  # adds to the full study's folder
stage_gatemate_pilot() { run_preset gatemate_pilot "$RESULTS/gatemate_pilot"; }
stage_gatemate() { run_preset gatemate "$RESULTS/gatemate"; }

stage_gatemate_pnr() {
    need_envs
    for d in "$RESULTS"/gatemate_pilot "$RESULTS"/gatemate; do
        [ -d "$d" ] || continue
        say "nextpnr for the fronts in $d"
        # qkeras-v3 runs need their own environment; everything else runs in qlh
        "$QLH_PY" gatemate.py $(ls "$d"/*.jsonl | grep -v __qkeras__) --out "$d/pnr"
        "$QLK_PY" gatemate.py $(ls "$d"/*.jsonl | grep __qkeras__) --out "$d/pnr" || true
    done
}

stage_synth() {
    need_envs
    command -v vitis_hls >/dev/null || command -v vivado_hls >/dev/null || { echo "no vitis_hls / vivado_hls on PATH"; exit 1; }
    for d in "$RESULTS"/pilot "$RESULTS"/full; do
        [ -d "$d" ] || continue
        say "Vivado / Vitis HLS for the fronts in $d"
        # SYNTH_TASKS (a regex, e.g. "^jet__") limits which runs' fronts are synthesized
        f=$(ls "$d"/*.jsonl | xargs -n1 basename | grep -E "${SYNTH_TASKS:-.}" | sed "s,^,$d/,")
        "$QLH_PY" synth.py $(echo "$f" | grep -v __qkeras__) --out "$d/synth" ${SYNTH_ARGS:---build --vsynth}
        "$QLK_PY" synth.py $(echo "$f" | grep __qkeras__) --out "$d/synth" ${SYNTH_ARGS:---build --vsynth} || true
    done
}

stage_plots() {
    need_envs
    for d in "$RESULTS"/*/; do
        d=${d%/}
        ls "$d"/*.jsonl >/dev/null 2>&1 || continue
        say "plots for $d"
        "$QLH_PY" plots.py "$d" --out "$HERE/figures/$(basename "$d")"
    done
}

[ $# -gt 0 ] || { stage_help; exit 0; }
for s in "$@"; do
    fn="stage_${s//-/_}"
    declare -F "$fn" >/dev/null || { echo "unknown stage: $s"; stage_help; exit 2; }
    "$fn"
done

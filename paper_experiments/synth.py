"""Synthesize the validation Pareto fronts of finished runs and compare with qlearn's resource estimates.

For every front member the model is rebuilt from its recorded family and hyperparameters (optuna's FixedTrial
replays the same choices) and retrained on the same split with the run's seed. The rebuilt validation score is
recorded next to the original one, so a mismatch shows up in the output. Then the model is written as a
firmware project and, with --build, synthesized:

    native qlearn models  -> qlearn HLS C++ project, built with our Tcl script (vitis_hls or vivado_hls)
    conifer trees         -> conifer xilinxhls project, built by conifer
    HGQ2 / qkeras-v3 nets -> hls4ml project (io_parallel), built by hls4ml

All use one FPGA part and clock (default: the VU9P at 5 ns, as in the HGQ paper's jet-tagging table). With
--vsynth, Vivado logic synthesis runs after HLS for the qlearn and hls4ml projects, which gives post-synthesis
LUT / FF / DSP numbers instead of HLS estimates. Each result is one line of <out>/synth.jsonl:
the HLS report's LUT, FF, DSP, BRAM and latency (and the Vivado ones with --vsynth) beside qlearn's estimate.

Usage
    python synth.py results/pilot/*.jsonl --out synth/ --build [--vsynth] [--max 10]
Run it in the environment of the runs' family (qkeras-v3 runs need the qkeras-v3 environment).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("KERAS_BACKEND", "jax")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.environ.get("QLEARN_PE_PYLIB"):
    sys.path.insert(0, os.environ["QLEARN_PE_PYLIB"])

import numpy as np  # noqa: E402

from analysis import front_records, load  # noqa: E402
from data import load_task  # noqa: E402
from runner import MAX_TRAIN, TREE_FAMILIES, score_chunked  # noqa: E402


def hls_tool():
    for t in ("vitis_hls", "vivado_hls"):
        if shutil.which(t):
            return t
    return None


def rebuild(rec, task, nn_epochs, qat_epochs, tree_max_train):
    import optuna

    from qlearn.automl import FAMILIES, Ctx
    from qlearn.fixed import FixedType

    # the run's own settings, where it recorded them (runs from before they were recorded: the arguments)
    nn_epochs = int(rec.get("nn_epochs") or nn_epochs)
    qat_epochs = int(rec.get("qat_epochs") or qat_epochs)
    if rec.get("tree_max_train") is not None and rec.get("tree_max_train") == rec.get("tree_max_train"):
        tree_max_train = int(rec["tree_max_train"])
    params = dict(rec["params"], family=rec["family"])
    n_classes = len(np.unique(task.y_train)) if task.kind == "classify" else 0
    ctx = Ctx(FixedType.parse(task.input_type), task.kind, int(np.prod(task.X_train.shape[1:])), n_classes,
              int(rec["seed"]), qat_epochs, nn_epochs, tuple(task.X_train.shape[1:]), None, None)  # fmt: skip
    trial = optuna.trial.FixedTrial(params)
    fam = trial.suggest_categorical("family", [rec["family"]])
    X, y = task.X_train, task.y_train
    cap = tree_max_train if fam in TREE_FAMILIES and tree_max_train else MAX_TRAIN.get(fam)
    if cap and len(y) > cap:
        idx = np.random.default_rng(int(rec["seed"]) + 11).permutation(len(y))[:cap]
        X, y = X[idx], y[idx]
    model = FAMILIES[fam]["fn"](trial, ctx)
    model.fit(X, y)
    return model


def kind_of(family):
    if family.endswith("_net") or "_mlp" in family:
        return "hls4ml"
    if family.startswith("conifer"):
        return "conifer"
    return "qlearn"


QLEARN_TCL = """open_project -reset prj
set_top {name}
add_files {name}.cpp
open_solution -reset sol1
set_part {{{part}}}
create_clock -period {clock} -name default
csynth_design
{vsynth}exit
"""


def build(model, kind, prj, part, clock, vsynth, do_build):
    os.makedirs(prj, exist_ok=True)
    if kind == "hls4ml":
        hm = model.to_hls4ml(prj, part=part, clock_period=clock)
        hm.write()
        if do_build:
            hm.build(csim=False, synth=True, vsynth=vsynth)
    elif kind == "conifer":
        model.export("hls", prj, build=do_build)
    else:
        model.export("hls", prj, "qmodel")
        with open(os.path.join(prj, "build.tcl"), "w") as f:
            f.write(QLEARN_TCL.format(name="qmodel", part=part, clock=clock,
                                      vsynth="export_design -flow syn -rtl verilog\n" if vsynth else ""))  # fmt: skip
        if do_build:
            tool = hls_tool()
            if tool is None:
                raise RuntimeError("neither vitis_hls nor vivado_hls is on PATH")
            with open(os.path.join(prj, "build.log"), "w") as log:
                subprocess.run([tool, "-f", "build.tcl"], cwd=prj, stdout=log, stderr=subprocess.STDOUT, check=True)


def _num(node, path):
    e = node.find(path)
    try:
        return float(e.text) if e is not None and e.text not in (None, "undef") else None
    except ValueError:
        return None


def read_reports(prj):
    """HLS estimate from csynth.xml (top function), and Vivado post-synthesis numbers where a report exists."""
    out = {}
    xmls = sorted(glob.glob(os.path.join(prj, "**", "syn", "report", "csynth.xml"), recursive=True))
    if xmls:
        r = ET.parse(xmls[0]).getroot()
        out["hls"] = {
            "luts": _num(r, "AreaEstimates/Resources/LUT"),
            "ffs": _num(r, "AreaEstimates/Resources/FF"),
            "dsps": _num(r, "AreaEstimates/Resources/DSP") or _num(r, "AreaEstimates/Resources/DSP48E"),
            "brams": _num(r, "AreaEstimates/Resources/BRAM_18K"),
            "latency_cycles": _num(r, "PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency"),
            "ii": _num(r, "PerformanceEstimates/SummaryOfOverallLatency/Interval-max"),
            "clock_ns": _num(r, "PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"),
        }
    rpts = sorted(glob.glob(os.path.join(prj, "**", "*export.rpt"), recursive=True)) + sorted(
        glob.glob(os.path.join(prj, "**", "vivado_synth.rpt"), recursive=True)
    )
    if rpts:
        txt = open(rpts[0], errors="replace").read()

        def grab(pattern):
            m = re.search(pattern, txt)
            return float(m.group(1)) if m else None

        out["vivado"] = {
            "luts": grab(r"\|\s*CLB LUTs\*?\s*\|\s*(\d+)") or grab(r"\bLUT:\s*(\d+)"),
            "ffs": grab(r"\|\s*CLB Registers\s*\|\s*(\d+)") or grab(r"\bFF:\s*(\d+)"),
            "dsps": grab(r"\|\s*DSPs\s*\|\s*(\d+)") or grab(r"\bDSP:\s*(\d+)"),
            "report": os.path.relpath(rpts[0], prj),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_files", nargs="+")
    p.add_argument("--out", default="synth")
    p.add_argument("--build", action="store_true", help="run HLS synthesis (else only write the projects)")
    p.add_argument("--vsynth", action="store_true", help="also run Vivado logic synthesis (slower)")
    p.add_argument("--part", default="xcvu9p-flgb2104-2-e")
    p.add_argument("--clock", type=float, default=5.0, help="clock period in ns")
    p.add_argument("--nn-epochs", type=int, default=20)
    p.add_argument("--qat-epochs", type=int, default=30)
    p.add_argument("--tree-max-train", type=int, default=30000)
    p.add_argument("--max", type=int, default=10, help="at most this many front members per run")
    p.add_argument("--families", default=None, help="only these families (comma-separated), e.g. qkeras_net")
    a = p.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    out_file = os.path.join(a.out, "synth.jsonl")
    done = set()
    if os.path.exists(out_file):
        done = {json.loads(l)["name"] for l in open(out_file) if l.strip()}
    want = set(a.families.split(",")) if a.families else None
    tasks = {}
    for path in a.run_files:
        df = load([path])
        if df.empty or not df.complete.all():
            continue
        name0 = df.task.iloc[0]
        task = tasks.setdefault(name0, load_task(name0))
        fr = front_records(df[df.fidelity >= 1.0]).sort_values("lut_eq")
        if want:
            fr = fr[fr.family.isin(want)]
        # spread the members along the front when it is longer than --max
        if len(fr) > a.max:
            fr = fr.iloc[np.unique(np.linspace(0, len(fr) - 1, a.max).round().astype(int))]
        for _, rec in fr.iterrows():
            rec = rec.to_dict()
            name = f"{rec['run']}__n{rec['n']}__{rec['family']}"
            if name in done:
                continue
            row = dict(name=name, run=rec["run"], task=rec["task"], family=rec["family"], seed=rec["seed"],
                       recorded_val=rec["val_score"], recorded_test=rec["test_score"], estimate=rec["cost"],
                       part=a.part, clock_ns=a.clock)  # fmt: skip
            prj = os.path.join(a.out, name)
            try:
                model = rebuild(rec, task, a.nn_epochs, a.qat_epochs, a.tree_max_train)
                row["rebuilt_val"] = score_chunked(model, task.X_val, task.y_val, task.kind)
                row["kind"] = kind_of(rec["family"])
                build(model, row["kind"], prj, a.part, a.clock, a.vsynth, a.build)
                row.update(read_reports(prj))
                row["error"] = None
            except Exception as e:  # keep going with the next model
                row["error"] = f"{type(e).__name__}: {e}"
            with open(out_file, "a") as f:
                f.write(json.dumps(row, default=float) + "\n")
            hls = row.get("hls") or {}
            print(f"{name}: val {rec['val_score']:.4f} -> rebuilt {row.get('rebuilt_val', float('nan')):.4f}; "
                  f"estimate LUT {rec['cost']['luts']:.0f} DSP {rec['cost']['dsps']:.0f}; "
                  f"HLS LUT {hls.get('luts')} DSP {hls.get('dsps')}" + (f"; ERROR {row['error']}" if row["error"] else ""),
                  flush=True)  # fmt: skip


if __name__ == "__main__":
    main()

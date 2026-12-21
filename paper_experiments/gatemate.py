"""Synthesize and place-and-route search results on a Cologne Chip GateMate FPGA with open-source tools only.

Flow per front member (rebuilt from its recorded hyperparameters, like synth.py does):

    HGQ2 networks                   -> da4ml (``trace_model``) -> Verilog
    dense qkeras-v3 nets, linear models -> qlearn integer graph -> da4ml (graph_da4ml.py) -> Verilog
    other qlearn models             -> qlearn VHDL -> GHDL (``ghdl synth --out=verilog``)
    conifer trees                   -> conifer VHDL -> GHDL
  Every da4ml design is checked bit-exact against the model's own arithmetic. Like HGQ2, the da4ml designs output
  the scores before the head (argmax / threshold); the VHDL designs include it.
    then Yosys ``synth_gatemate`` -> nextpnr-himbaechel (GateMate) -> utilization and Fmax

The same HDL routes give ``runner.py --cost gatemate`` its cost: there every candidate of the search is
synthesized with Yosys for GateMate (``gatemate_cost``), so the search optimizes real GateMate cell counts
instead of qlearn's Xilinx estimate. This script then places and routes the resulting fronts.

Two numbers are recorded per design:

* ``dut``: Yosys cell counts of the model alone (LUT trees, full adders, multipliers, flip-flops, RAM), which
  is the like-for-like resource count;
* ``pnr``: nextpnr's utilization and maximum frequency of the model inside a small harness: the inputs are
  shifted in serially and the outputs shifted out, with registers around the model, so that even models with
  hundreds of input bits fit the device's pins and timing is measured register to register. The harness adds
  (input bits + output bits) x 2 flip-flops.

Tools: ``yosys`` (or ``yowasp-yosys``), ``nextpnr-himbaechel`` (or ``yowasp-nextpnr-himbaechel-gatemate``) and
``ghdl`` must be on PATH; the Dockerfile next to this script installs all of them.

Usage
    python gatemate.py results/pilot/*.jsonl --out gatemate/ [--device CCGM1A1] [--freq 100] [--max 10]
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

os.environ.setdefault("KERAS_BACKEND", "jax")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.environ.get("QLEARN_PE_PYLIB"):
    sys.path.insert(0, os.environ["QLEARN_PE_PYLIB"])

import numpy as np  # noqa: E402

from analysis import front_records, load  # noqa: E402
from data import load_task  # noqa: E402
from runner import score_chunked  # noqa: E402
from synth import rebuild  # noqa: E402


def tool(*names):
    for n in names:
        if shutil.which(n):
            return n
    raise RuntimeError(f"none of {names} is on PATH")


def toolchain():
    """(yosys, nextpnr) from one distribution, so that Yosys' netlist matches nextpnr's cell library: the native
    pair (OSS CAD Suite) if nextpnr-himbaechel is on PATH, else the YoWASP pair, else a lone native Yosys (enough
    for the search cost, not for place and route). GATEMATE_YOSYS / GATEMATE_NEXTPNR override the choice."""
    if os.environ.get("GATEMATE_YOSYS"):
        return os.environ["GATEMATE_YOSYS"], os.environ.get("GATEMATE_NEXTPNR")
    if shutil.which("nextpnr-himbaechel") and shutil.which("yosys"):
        return "yosys", "nextpnr-himbaechel"
    if shutil.which("yowasp-yosys"):
        return "yowasp-yosys", shutil.which("yowasp-nextpnr-himbaechel-gatemate") and "yowasp-nextpnr-himbaechel-gatemate"
    return tool("yosys"), None


def run(cmd, cwd, log):
    with open(os.path.join(cwd, log), "w") as f:
        r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        tail = open(os.path.join(cwd, log), errors="replace").read()[-1500:]
        raise RuntimeError(f"{cmd[0]} failed (exit {r.returncode}); end of {log}:\n{tail}")


# ---- HDL generation ------------------------------------------------------------------------------------------
def _ghdl_to_verilog(vhd_files, top, prj):
    """Elaborate VHDL with GHDL and write it as one Verilog netlist (works with any Yosys, no GHDL plugin)."""
    ghdl = tool("ghdl")
    rel = [os.path.relpath(f, prj) for f in vhd_files]
    with open(os.path.join(prj, f"{top}_ghdl.v"), "w") as out, open(os.path.join(prj, "ghdl.log"), "w") as log:
        r = subprocess.run([ghdl, "synth", "--std=08", "--out=verilog", *rel, "-e", top], cwd=prj, stdout=out, stderr=log)
    if r.returncode:
        raise RuntimeError("ghdl synth failed:\n" + open(os.path.join(prj, "ghdl.log")).read()[-1500:])
    return [f"{top}_ghdl.v"]


def _ports(verilog_file, top):
    """Port list of module ``top``: [(direction, width, name)]."""
    txt = open(verilog_file).read()
    m = re.search(rf"module\s+{re.escape(top)}\b(.*?);", txt, re.S)
    if not m:
        raise RuntimeError(f"module {top} not found in {verilog_file}")
    head = m.group(1)
    ports = []
    for d, w, n in re.findall(r"\b(input|output)\s+(?:wire\s+|reg\s+)?(?:\[(\d+):0\]\s*)?(\w+)", head):
        ports.append((d, int(w) + 1 if w else 1, n))
    return ports


DA4ML_LATENCY_CUTOFF = -1.0  # -1: one combinational block; a positive value inserts pipeline registers


QLEARN_ROUTE = "da4ml"  # qlearn graphs (linear models, dense qkeras-v3 nets): "da4ml" where supported, else "vhdl"


def _write_da4ml(inp, out, prj):
    from da4ml.codegen import RTLModel
    from da4ml.trace import comb_trace

    sol = comb_trace(inp, out)
    if DA4ML_LATENCY_CUTOFF > 0:
        from da4ml.trace.pipeline import to_pipeline

        sol_rtl = to_pipeline(sol, DA4ML_LATENCY_CUTOFF)
    else:
        sol_rtl = sol
    RTLModel(sol_rtl, "dut", os.path.join(prj, "da4ml"), flavor="verilog", latency_cutoff=DA4ML_LATENCY_CUTOFF).write()
    src = os.path.join(prj, "da4ml", "src")
    files = [os.path.join(src, "dut_wrapper.v"), os.path.join(src, "dut.v")]
    files += sorted(glob.glob(os.path.join(src, "dut_stage*.v")))  # pipelined designs
    mem = os.path.join(src, "memfiles")
    uses_lut = bool(os.listdir(mem)) if os.path.isdir(mem) else False
    for f in sorted(glob.glob(os.path.join(src, "static", "*.v"))):
        if f.endswith("lookup_table.v") and not uses_lut:
            continue
        files.append(f)
    return [os.path.relpath(f, prj) for f in files], "dut_wrapper", DA4ML_LATENCY_CUTOFF > 0, sol


def uses_da4ml(model, family) -> bool:
    if family == "hgq2_net":
        return True
    graph = getattr(model, "graph_", None)
    if graph is None or family.startswith("conifer") or QLEARN_ROUTE != "da4ml":
        return False
    import graph_da4ml as gd

    return gd.supported(graph)


def make_hdl(model, family, prj):
    """Write the model's HDL into ``prj``.

    Returns (Verilog files relative to prj, top module, clocked, check) where ``check(X)`` returns
    (design output, reference) for inputs X when the design is a da4ml one, else None.
    """
    os.makedirs(prj, exist_ok=True)
    if family == "hgq2_net":
        from da4ml.converter import trace_model

        files, top, clocked, sol = _write_da4ml(*trace_model(model.model_), prj)

        def check(X):
            Xq = model._qx(X)
            return np.asarray(sol.predict(Xq)), np.asarray(model.model_.predict(Xq, verbose=0))

        return files, top, clocked, check
    if family.startswith("conifer"):
        vdir = os.path.join(prj, "conifer_vhdl")
        model.export("vhdl", vdir)
        vhd = sorted(glob.glob(os.path.join(vdir, "**", "*.vhd"), recursive=True))
        top = "BDTTop"
        return _ghdl_to_verilog(vhd, top, prj), top, True, None
    graph = getattr(model, "graph_", None)
    if graph is None:
        raise NotImplementedError(f"{family}: no VHDL or da4ml route for this model (convolutional qkeras-v3 nets)")
    import graph_da4ml as gd

    if QLEARN_ROUTE == "da4ml" and gd.supported(graph):
        files, top, clocked, sol = _write_da4ml(*gd.trace_graph(graph), prj)

        def check(X):
            return np.asarray(sol.predict(gd.quantized_inputs(graph, X))), gd.reference_scores(graph, X)

        return files, top, clocked, check
    from qlearn.backends.vhdl import write_vhdl

    paths = write_vhdl(graph, os.path.join(prj, "vhdl"), "qmodel")
    return _ghdl_to_verilog([paths["pkg"], paths["design"]], "qmodel", prj), "qmodel", True, None


HARNESS = """// serial-in / serial-out harness: registers on both sides of the model, few pins
module harness (input clk, input din, input load, output dout);
  reg  [{ni}-1:0] sin;
  reg  [{ni}-1:0] x;
  wire [{no}-1:0] y;
  reg  [{no}-1:0] yr;
  reg  [{no}-1:0] sout;
  always @(posedge clk) begin
    sin  <= {{sin[{ni}-2:0], din}};
    x    <= sin;
    yr   <= y;
    sout <= load ? yr : {{sout[{no}-2:0], 1'b0}};
  end
  assign dout = sout[{no}-1];
  {top} dut ({conn});
endmodule
"""


def make_harness(files, top, clocked, prj):
    ports = _ports(os.path.join(prj, files[0]), top)
    ins = [p for p in ports if p[0] == "input" and p[2] not in ("clk", "clock", "in_valid", "rst", "reset")]
    outs = [p for p in ports if p[0] == "output" and p[2] != "out_valid"]
    ni, no = sum(p[1] for p in ins), sum(p[1] for p in outs)
    conn, lo = [], 0
    for _, w, n in ins:
        conn.append(f".{n}(x[{lo + w - 1}:{lo}])")
        lo += w
    lo = 0
    for _, w, n in outs:
        conn.append(f".{n}(y[{lo + w - 1}:{lo}])")
        lo += w
    names = {p[2] for p in ports}
    if clocked or "clk" in names:
        conn.append(".clk(clk)")
    if "in_valid" in names:
        conn.append(".in_valid(1'b1)")
    with open(os.path.join(prj, "harness.v"), "w") as f:
        f.write(HARNESS.format(ni=max(ni, 2), no=max(no, 2), top=top, conn=", ".join(conn)))
    return ni, no


# ---- tools ---------------------------------------------------------------------------------------------------
CELL_GROUPS = {
    "lut_trees": ("CC_L2T4", "CC_L2T5", "CC_LUT1", "CC_LUT2", "CC_LUT3", "CC_LUT4"),
    "adders": ("CC_ADDF",),
    "multipliers": ("CC_MULT",),
    "muxes": ("CC_MX2", "CC_MX4", "CC_MX8"),
    "ffs": ("CC_DFF", "CC_DLT"),
    "rams": ("CC_BRAM_20K", "CC_BRAM_40K", "CC_FIFO_40K"),
}


def yosys_stat(log_text):
    """Cell counts from the last 'Printing statistics' block of a Yosys log."""
    block = log_text.rsplit("Printing statistics", 1)[-1]
    cells = {}  # newer Yosys prints "<count> <cell>", older ones "<cell> <count>"
    for m in re.finditer(r"^\s+(?:(\d+)\s+(CC_\w+|\$\w+)|(CC_\w+|\$\w+)\s+(\d+))\s*$", block, re.M):
        name, n = (m.group(2), m.group(1)) if m.group(1) else (m.group(3), m.group(4))
        cells[name] = int(n)
    out = {g: sum(cells.get(c, 0) for c in cs) for g, cs in CELL_GROUPS.items()}
    out["cells"] = cells
    return out


SYNTH_OPTS = "-luttree -nomx8"


def _mult_cpes(json_path):
    """GateMate multipliers (CC_MULT) are built from CPEs in multiplier mode, 2 x 2 bits each:
    about ceil(A/2) * ceil(B/2) CPEs for an A x B multiplier."""
    try:
        mods = json.load(open(json_path))["modules"]
    except (OSError, ValueError, KeyError):
        return 0
    n = 0
    for m in mods.values():
        for c in m.get("cells", {}).values():
            if c.get("type") == "CC_MULT":
                p = c.get("parameters", {})
                a, b = (int(str(p.get(k, "0")), 2) if set(str(p.get(k, "0"))) <= {"0", "1"} else int(p.get(k, 0))
                        for k in ("A_WIDTH", "B_WIDTH"))  # fmt: skip
                n += -(-a // 2) * -(-b // 2)
    return n


def synth_dut(prj, files, top):
    """Yosys cell counts of the model alone (no IO pads): the like-for-like resource count."""
    ys = toolchain()[0]
    run([ys, "-p", f"read_verilog {' '.join(files)}; synth_gatemate -top {top} {SYNTH_OPTS} -noiopad -json dut.json; stat"],
        prj, "yosys_dut.log")  # fmt: skip
    out = yosys_stat(open(os.path.join(prj, "yosys_dut.log")).read())
    out["mult_cpes"] = _mult_cpes(os.path.join(prj, "dut.json"))
    return out


def cell_cost(dut):
    """One number for the search: GateMate cells (LUT trees, adders, muxes, flip-flops), the CPEs of the
    multipliers, and 50 per block RAM. A proxy for the CPE count; gatemate.py places and routes the fronts."""
    return dut["lut_trees"] + dut["adders"] + dut["muxes"] + dut["ffs"] + dut.get("mult_cpes", 0) + 50 * dut["rams"]


def gatemate_cost(model, family, workdir):
    """Search-time cost: write the model's HDL and synthesize it for GateMate with Yosys (seconds); the project
    folder is removed afterwards. Returns the cell counts with their total under "cells_total"."""
    import tempfile

    os.makedirs(workdir, exist_ok=True)
    prj = tempfile.mkdtemp(prefix="gm_", dir=workdir)
    try:
        files, top, _, _ = make_hdl(model, family, prj)
        dut = synth_dut(prj, files, top)
        dut["cells_total"] = cell_cost(dut)
        return dut
    finally:
        shutil.rmtree(prj, ignore_errors=True)


def synth(prj, files, top, device, freq):
    ys, npr = toolchain()
    if not npr:
        raise RuntimeError("no nextpnr-himbaechel (OSS CAD Suite) or yowasp-nextpnr-himbaechel-gatemate on PATH")
    rd = " ".join(files)
    # 1. the model alone: like-for-like resource count
    dut = synth_dut(prj, files, top)
    dut["cells_total"] = cell_cost(dut)
    # 2. the harness: place and route for utilization and Fmax
    run([ys, "-p", f"read_verilog {rd} harness.v; synth_gatemate -top harness {SYNTH_OPTS} -json harness.json"],
        prj, "yosys_harness.log")  # fmt: skip
    run([npr, "--device", device, "--json", "harness.json", "--freq", str(freq), "--report", "report.json",
         "-o", "out=harness_impl.txt", "-o", "allow-unconstrained", "--timing-allow-fail"], prj, "nextpnr.log")  # fmt: skip
    rep = json.load(open(os.path.join(prj, "report.json")))
    fmax = {k: v.get("achieved") for k, v in rep.get("fmax", {}).items()}
    util = {k: v for k, v in rep.get("utilization", {}).items() if v.get("used")}
    # the harness clock is the only clock; its slowest domain is the design's Fmax
    return dut, {"fmax_mhz": min(fmax.values()) if fmax else None, "fmax_by_clock": fmax, "utilization": util}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_files", nargs="+")
    p.add_argument("--out", default="gatemate")
    p.add_argument("--device", default="CCGM1A1")
    p.add_argument("--freq", type=float, default=100.0, help="target clock in MHz for nextpnr")
    p.add_argument("--nn-epochs", type=int, default=20)
    p.add_argument("--qat-epochs", type=int, default=30)
    p.add_argument("--tree-max-train", type=int, default=30000)
    p.add_argument("--max", type=int, default=10)
    p.add_argument("--no-pnr", action="store_true", help="only Yosys (no place and route)")
    p.add_argument("--qlearn-route", default="da4ml", choices=["da4ml", "vhdl"],
                   help="linear models and dense qkeras-v3 nets: da4ml adder graphs (default) or qlearn's VHDL")
    p.add_argument("--da4ml-latency-cutoff", type=float, default=-1.0,
                   help="HGQ2 nets: -1 for one combinational block (default), else da4ml's pipeline cutoff")  # fmt: skip
    a = p.parse_args(argv)
    global DA4ML_LATENCY_CUTOFF, QLEARN_ROUTE
    DA4ML_LATENCY_CUTOFF, QLEARN_ROUTE = a.da4ml_latency_cutoff, a.qlearn_route

    os.makedirs(a.out, exist_ok=True)
    out_file = os.path.join(a.out, "gatemate.jsonl")
    done = {json.loads(l)["name"] for l in open(out_file) if l.strip()} if os.path.exists(out_file) else set()
    tasks = {}
    for path in a.run_files:
        df = load([path])
        if df.empty or not df.complete.all():
            continue
        task = tasks.setdefault(df.task.iloc[0], load_task(df.task.iloc[0]))
        fr = front_records(df[df.fidelity >= 1.0]).sort_values("lut_eq")
        if len(fr) > a.max:
            fr = fr.iloc[np.unique(np.linspace(0, len(fr) - 1, a.max).round().astype(int))]
        for _, rec in fr.iterrows():
            rec = rec.to_dict()
            name = f"{rec['run']}__n{rec['n']}__{rec['family']}"
            if name in done:
                continue
            prj = os.path.abspath(os.path.join(a.out, name))
            row = dict(name=name, run=rec["run"], task=rec["task"], family=rec["family"], seed=rec["seed"],
                       recorded_val=rec["val_score"], recorded_test=rec["test_score"], estimate=rec["cost"],
                       device=a.device)  # fmt: skip
            try:
                model = rebuild(rec, task, a.nn_epochs, a.qat_epochs, a.tree_max_train)
                row["rebuilt_val"] = score_chunked(model, task.X_val, task.y_val, task.kind)
                files, top, clocked, check = make_hdl(model, rec["family"], prj)
                row["route"] = "da4ml" if check else "vhdl"
                if check is not None:  # da4ml: its integer emulation must equal the model's own arithmetic
                    got, ref = check(task.X_val[:500])
                    row["da4ml_bit_exact"] = bool(np.array_equal(got.reshape(ref.shape), ref))
                row["in_bits"], row["out_bits"] = make_harness(files, top, clocked, prj)
                if a.no_pnr:
                    row["dut"] = synth_dut(prj, files, top)
                    row["dut"]["cells_total"] = cell_cost(row["dut"])
                else:
                    row["dut"], row["pnr"] = synth(prj, files, top, a.device, a.freq)
                row["error"] = None
            except Exception as e:  # keep going
                row["error"] = f"{type(e).__name__}: {e}"
            with open(out_file, "a") as f:
                f.write(json.dumps(row, default=float) + "\n")
            d = row.get("dut") or {}
            print(f"{name}: LUT trees {d.get('lut_trees')} adders {d.get('adders')} mult {d.get('multipliers')} "
                  f"FF {d.get('ffs')} | Fmax {((row.get('pnr') or {}).get('fmax_mhz'))}"
                  + (f" | ERROR {row['error'][:300]}" if row["error"] else ""), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()

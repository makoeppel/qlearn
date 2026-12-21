"""Tables and figures from a result folder of runner.py (SciencePlots "science" + "ieee" style when installed).

    python plots.py results/pilot --out figures/pilot [--budgets 10,20,30,40,50,60] [--baselines baselines_jet.csv]

Writes
    hv_final.csv         test HV of the validation front at the full budget, mean / std / n per task x family set x method
    hv_curves.csv        the same at every budget step
    composition.csv      share of each family on the validation fronts of the joint searches
    fronts_<task>.png    validation-chosen fronts (test scores) of each family set, seed 0
    hv_methods.png       test HV against budget for each search method, one panel per task
    jet_vs_published.png jet-tagging fronts against the published results (when jet runs and the CSV exist)
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import composition, front_records, load, summarize, union_runs  # noqa: E402

COLORS = {"all": "#000000", "all+qkeras": "#000000", "native": "#0C5DA5", "conifer": "#00B945", "hgq2": "#FF9500",
          "qkeras": "#FF2C00", "random": "#845B97", "nsga2": "#0C5DA5", "motpe": "#00B945", "sha": "#FF2C00"}  # fmt: skip
MARKERS = {"all": "o", "all+qkeras": "o", "native": "s", "conifer": "^", "hgq2": "D", "qkeras": "v"}


def style():
    try:
        import scienceplots  # noqa: F401

        plt.style.use(["science", "ieee", "no-latex"])
    except ImportError:
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    plt.rcParams.update({"savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})


def cost_label(df):
    gm = df.run.str.contains("__gatemate__").any()
    return "GateMate cells (Yosys)" if gm else "LUT + 50 x DSP (qlearn estimate)"


def plot_fronts(df, task, out):
    d = df[(df.task == task) & (df.seed == 0) & (df.method == "nsga2") & (df.fidelity >= 1.0)]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for fs in ["native", "conifer", "hgq2", "qkeras", "all+qkeras"]:
        fr = front_records(d[d.families == fs]).sort_values("lut_eq")
        if fr.empty:
            continue
        ax.step(fr.lut_eq, fr.test_score, where="post", color=COLORS[fs], lw=1, label=fs)
        ax.plot(fr.lut_eq, fr.test_score, MARKERS[fs], color=COLORS[fs], ms=3)
    ax.set_xscale("log")
    ax.set_xlabel(cost_label(d))
    ax.set_ylabel("Test accuracy" if d.task.iloc[0] not in ("abalone", "diabetes") else "Test $R^2$")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=6, title=f"{task}, seed 0",
              title_fontsize=7, alignment="left")  # fmt: skip
    fig.savefig(out)
    plt.close(fig)


def plot_methods(curves, out):
    # experiment B searches the joint space ("all"), networks only ("hgq2") for image tasks
    d = curves[curves.families == np.where(curves.task.isin(["digits", "fashion14"]), "hgq2", "all")]
    tasks = [t for t in sorted(d.task.unique()) if d[d.task == t].method.nunique() > 1]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(min(7.2, 1.9 * len(tasks)), 2.2), squeeze=False)
    for ax, t in zip(axes[0], tasks, strict=True):
        g = d[d.task == t].groupby(["method", "budget"]).hv.agg(["mean", "std"]).reset_index()
        for m, gm in g.groupby("method"):
            ax.plot(gm.budget, gm["mean"], color=COLORS.get(m, "k"), lw=1, label=m)
            ax.fill_between(gm.budget, gm["mean"] - gm["std"].fillna(0), gm["mean"] + gm["std"].fillna(0),
                            color=COLORS.get(m, "k"), alpha=0.15, lw=0)  # fmt: skip
        ax.set_title(t, fontsize=7, loc="left")
        ax.set_xlabel("Budget (full evaluations)")
    axes[0][0].set_ylabel("Test hypervolume")
    axes[0][0].legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.12), ncol=4)
    fig.savefig(out)
    plt.close(fig)


def plot_jet(df, baselines, out):
    d = df[(df.task == "jet") & (df.fidelity >= 1.0)]
    if d.empty or not os.path.exists(baselines):
        return
    b = pd.read_csv(baselines)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for fs in ["native", "conifer", "hgq2", "qkeras"]:
        for s, g in d[(d.families == fs) & (d.method == "nsga2")].groupby("seed"):
            fr = front_records(g).sort_values("lut_eq")
            if not fr.empty:
                ax.step(fr.lut_eq, fr.test_score, where="post", color=COLORS[fs], lw=0.8, alpha=0.8,
                        label=fs if s == d.seed.min() else None)  # fmt: skip
    lut = b.get("lut", b.get("luts"))
    dsp = b.get("dsp", b.get("dsps", 0))
    acc = b.get("accuracy_pct", b.get("accuracy"))
    if lut is not None and acc is not None:
        ax.plot(lut + 50 * dsp, acc / (100 if acc.max() > 1 else 1), "k*", ms=4, label="published (synthesis)")
    ax.set_xscale("log")
    ax.set_xlabel("LUT + 50 x DSP (ours: estimate)")
    ax.set_ylabel("Test accuracy")
    ax.legend(fontsize=6, loc="lower right")
    fig.savefig(out)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results")
    p.add_argument("--out", default="figures")
    p.add_argument("--budgets", default="")
    p.add_argument("--baselines", default=os.path.join(HERE, "baselines_jet.csv"))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    style()
    df = load(sorted(glob.glob(os.path.join(a.results, "*.jsonl"))))
    df = df[df.complete.astype("boolean").fillna(False).astype(bool)]
    if df.empty:
        raise SystemExit("no finished runs")
    # the qkeras-v3 runs come from another environment: merge them with the joint ("all") runs
    df = pd.concat([df, union_runs(df[df.method == "nsga2"], "all", "qkeras", "all+qkeras")])
    full_budget = int(df[df.fidelity >= 1.0].groupby("run").budget_used.max().median())
    steps = [int(x) for x in a.budgets.split(",")] if a.budgets else sorted({max(1, full_budget * k // 6) for k in range(1, 7)})
    curves = summarize(df, steps)
    curves.to_csv(os.path.join(a.out, "hv_curves.csv"), index=False)
    final = curves[curves.budget == steps[-1]].groupby(["task", "families", "method"]).hv.agg(["mean", "std", "count"])
    final.round(4).to_csv(os.path.join(a.out, "hv_final.csv"))
    print(final.round(3).to_string())
    composition(df[df.families.isin(["all", "all+qkeras"])]).to_csv(os.path.join(a.out, "composition.csv"), index=False)
    for t in sorted(df.task.unique()):
        plot_fronts(df, t, os.path.join(a.out, f"fronts_{t}.png"))
    plot_methods(curves, os.path.join(a.out, "hv_methods.png"))
    plot_jet(df, a.baselines, os.path.join(a.out, "jet_vs_published.png"))
    print(f"tables and figures in {a.out}")


if __name__ == "__main__":
    main()

"""Hypervolume and front composition from the runner's JSONL files.

Objectives (both minimized): error = 1 - score (accuracy, or R^2 for regression; clipped to [0, 1]) and
normalized log cost c = log10(LUT + 50 x DSP + 1) / 7 (clipped to [0, 1]; 10^7 LUT-equivalents is far beyond
any candidate here). Reference point (1, 1), so the hypervolume lies in [0, 1].

The search sees only validation scores. At each budget step the front is chosen on validation scores, and its
hypervolume is reported on the test scores of the chosen candidates ("test HV of the validation front"), so
selection noise on small validation sets counts against a method instead of for it.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

COST_SCALE = 7.0


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            recs = [json.loads(l) for l in f if l.strip()]
        done = bool(recs) and recs[-1].get("done")
        for r in recs:
            if r.get("done"):
                continue
            r["complete"] = done
            rows.append(r)
    df = pd.DataFrame(rows)
    return df


def objectives(score, lut_eq):
    err = np.clip(1.0 - np.asarray(score, float), 0.0, 1.0)
    c = np.clip(np.log10(np.asarray(lut_eq, float) + 1.0) / COST_SCALE, 0.0, 1.0)
    return err, c


def nondominated(err, c):
    idx = np.argsort(c, kind="stable")
    keep, best = [], np.inf
    for i in idx:
        if err[i] < best - 1e-12:
            keep.append(i)
            best = err[i]
    return np.array(keep, int)


def hypervolume(err, c, ref=(1.0, 1.0)):
    """2D hypervolume (both minimized) dominated by the points, bounded by ref."""
    if len(err) == 0:
        return 0.0
    k = nondominated(np.asarray(err), np.asarray(c))
    pts = sorted(zip(np.asarray(c)[k], np.asarray(err)[k]))
    hv = 0.0
    # sweep in increasing cost: each front point adds a rectangle up to the next point's cost
    for j, (cj, ej) in enumerate(pts):
        c_next = pts[j + 1][0] if j + 1 < len(pts) else ref[0]
        hv += max(0.0, c_next - cj) * max(0.0, ref[1] - ej)
    return hv


def front_records(full):
    """Validation-chosen front among full-fidelity, successful records."""
    ok = full[full.error.isna()]
    if ok.empty:
        return ok
    e, c = objectives(ok.val_score, ok.lut_eq)
    return ok.iloc[nondominated(e, c)]


def test_hv(recs):
    fr = front_records(recs)
    if fr.empty:
        return 0.0
    e, c = objectives(fr.test_score, fr.lut_eq)
    return hypervolume(e, c)


def curve(run_df, steps):
    """Test HV of the validation front after each budget step (budget in full-fidelity evaluations)."""
    full = run_df[run_df.fidelity >= 1.0]
    return [test_hv(full[full.budget_used <= b + 1e-9]) for b in steps]


def summarize(df, steps):
    out = []
    for run, g in df.groupby("run"):
        hv = curve(g, steps)
        meta = g.iloc[0]
        for b, h in zip(steps, hv, strict=True):
            out.append(
                dict(run=run, task=meta.task, families=meta.families, method=meta.method, seed=meta.seed, budget=b, hv=h)
            )
    return pd.DataFrame(out)


def union_runs(df, a, b, name):
    """Union of two family sets' runs per task, method and seed (each counts its own budget; the union
    spends both)."""
    rows = []
    for (task, method, seed), g in df[df.families.isin([a, b])].groupby(["task", "method", "seed"]):
        if set(g.families) != {a, b}:
            continue
        g = g.copy()
        g["families"] = name
        g["run"] = f"{task}__{name}__{method}__s{seed}"
        rows.append(g)
    return pd.concat(rows) if rows else df.iloc[:0]


def composition(df):
    """Share of the final validation front contributed by each family, per task and family set."""
    rows = []
    for run, g in df.groupby("run"):
        fr = front_records(g[g.fidelity >= 1.0])
        meta = g.iloc[0]
        for fam, n in fr.family.value_counts().items():
            rows.append(dict(task=meta.task, families=meta.families, method=meta.method, seed=meta.seed, family=fam,
                             n=int(n), share=n / len(fr)))  # fmt: skip
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    paths = sorted(glob.glob(os.path.join(sys.argv[1] if len(sys.argv) > 1 else "results/pilot", "*.jsonl")))
    d = load(paths)
    s = summarize(d, [10, 20, 30, 40, 50, 60])
    print(s.groupby(["task", "families", "method", "budget"]).hv.agg(["mean", "std", "count"]).round(4))

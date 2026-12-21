"""One search run of the qlearn paper experiments: task x family set x search method x seed.

Every evaluated candidate is appended to a JSONL file as soon as it finishes (validation and test score,
cost, family, hyperparameters, fidelity, timings), so the analysis never needs the fitted models and a crashed
run can be restarted. A run whose file ends with a ``"done"`` record is skipped.

The loop reuses qlearn's own search components (``qlearn.automl.FAMILIES``, ``Ctx``, ``_cost_dict``), so every
candidate is built, trained, scored with its firmware arithmetic and costed exactly as ``qlearn.search`` does;
only the order in which candidates are proposed differs between methods.

Methods
    random   independent random sampling (qlearn's ``RandomTrial``)
    nsga2    optuna NSGA-II (qlearn's default sampler, same population size rule)
    motpe    optuna multi-objective TPE
    sha      cost-aware successive halving: candidates are first trained at low fidelity (a fraction of the
             training data and epochs); only the best by Pareto rank on (validation error, log cost) are
             trained again at full fidelity. Budgets are counted in full-fidelity evaluations.

Usage
    python runner.py --task jet --families all --method nsga2 --seed 0 --trials 60 --out results/pilot
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
import warnings

os.environ.setdefault("KERAS_BACKEND", "jax")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.environ.get("QLEARN_PE_PYLIB"):  # e.g. a copy of conifer with its C++ headers
    sys.path.insert(0, os.environ["QLEARN_PE_PYLIB"])

from data import load_task  # noqa: E402

FAMILY_SETS = {
    # qkeras-v3 and HGQ2 cannot share an environment: "all" is every family of the running environment
    "native": "native",
    "conifer": ["conifer_gbdt", "conifer_gbdt_reg"],
    "hgq2": ["hgq2_net"],
    "qkeras": ["qkeras_net"],
    "all": "all",
}


# Kernel methods scale quadratically or worse with the training set (and their firmware emulation with the
# support vectors, which ran out of memory on jet tagging at 5,000): train them on at most this many samples.
MAX_TRAIN = {"svc_rbf": 2000, "svr_rbf": 2000, "knn": 2000}
TREE_FAMILIES = ("conifer_gbdt", "conifer_gbdt_reg", "conifer_rf")


class TrialTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise TrialTimeout("trial exceeded the per-trial time limit")


def resolve_families(name, kind, spatial):
    from qlearn.automl import FAMILIES, list_families

    avail = list_families(kind, inputs="any" if spatial else None)
    default = [f for f in avail if FAMILIES[f]["default"]]
    spec = FAMILY_SETS.get(name, name.split(","))
    if spec == "all":
        fams = default
    elif spec == "native":
        fams = [f for f in default if FAMILIES[f]["requires"] is None]
    else:
        fams = [f for f in spec if f in avail]
    if not fams:
        raise SystemExit(f"no family of set {name!r} is available for {kind} task (available: {avail})")
    return fams


def score_chunked(model, X, y, kind, chunk=2000):
    """The model's own score, computed on chunks: the firmware emulation of kernel models (one row per
    support vector) does not fit in memory for tens of thousands of samples at once."""
    pred = np.concatenate([np.asarray(model.predict(X[i : i + chunk])) for i in range(0, len(X), chunk)])
    if kind == "classify":
        return float(np.mean(pred == np.asarray(y)))
    from sklearn.metrics import r2_score

    return float(r2_score(y, pred.reshape(len(y), -1)[:, 0] if np.ndim(y) == 1 else pred))


def lut_eq(cost):
    return cost["luts"] + 50 * cost["dsps"]


def error_of(score):
    return float(min(1.0, max(0.0, 1.0 - score))) if np.isfinite(score) else 1.0


def pareto_rank(points):
    """Non-dominated sorting rank (0 = front) of (error, log cost) pairs, both minimized."""
    pts = np.asarray(points, float)
    n = len(pts)
    rank = np.full(n, -1)
    remaining = set(range(n))
    r = 0
    while remaining:
        front = [
            i
            for i in remaining
            if not any(
                (pts[j] <= pts[i]).all() and (pts[j] < pts[i]).any() for j in remaining if j != i
            )
        ]
        for i in front:
            rank[i] = r
        remaining -= set(front)
        r += 1
    return rank


class Run:
    def __init__(self, args):
        self.a = args
        self.task = load_task(args.task)
        t = self.task
        self.spatial = t.X_train.ndim > 2
        self.fams = resolve_families(args.families, t.kind, self.spatial)
        gm = "__gatemate" if args.cost == "gatemate" else ""
        self.run_id = f"{args.task}__{args.families}{gm}__{args.method}__s{args.seed}"
        os.makedirs(args.out, exist_ok=True)
        self.path = os.path.join(args.out, self.run_id + ".jsonl")
        self.t0 = time.time()
        self.n_eval = 0
        self.budget_used = 0.0

    # ---------------------------------------------------------------------------------------------
    def ctx(self, fidelity):
        from qlearn.automl import Ctx
        from qlearn.fixed import FixedType

        t = self.task
        n_classes = len(np.unique(t.y_train)) if t.kind == "classify" else 0
        return Ctx(
            FixedType.parse(t.input_type),
            t.kind,
            int(np.prod(t.X_train.shape[1:])),
            n_classes,
            self.a.seed,
            max(2, int(round(self.a.qat_epochs * fidelity))),
            max(2, int(round(self.a.nn_epochs * fidelity))),
            tuple(t.X_train.shape[1:]),
            None,
            None,
        )

    def train_subset(self, fidelity):
        t = self.task
        n = len(t.y_train)
        if fidelity >= 1.0:
            return t.X_train, t.y_train
        m = max(min(n, 2000), int(n * fidelity))
        rng = np.random.default_rng(self.a.seed + 7)
        idx = rng.permutation(n)[:m]
        return t.X_train[idx], t.y_train[idx]

    def evaluate(self, trial, fidelity=1.0, number=None, parent=None):
        from qlearn.automl import FAMILIES, _cost_dict

        t = self.task
        fam = trial.suggest_categorical("family", self.fams)
        X, y = self.train_subset(fidelity)
        cap = MAX_TRAIN.get(fam)
        if fam in TREE_FAMILIES and self.a.tree_max_train:
            cap = self.a.tree_max_train
        if cap and len(y) > cap:
            idx = np.random.default_rng(self.a.seed + 11).permutation(len(y))[:cap]
            X, y = X[idx], y[idx]
        rec = dict(
            run=self.run_id,
            task=self.a.task,
            families=self.a.families,
            method=self.a.method,
            seed=self.a.seed,
            n=self.n_eval if number is None else number,
            family=fam,
            fidelity=fidelity,
            parent=parent,
            nn_epochs=self.a.nn_epochs,
            qat_epochs=self.a.qat_epochs,
            tree_max_train=self.a.tree_max_train,
        )
        start = time.time()
        if self.a.trial_timeout:
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(int(self.a.trial_timeout))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = FAMILIES[fam]["fn"](trial, self.ctx(fidelity))
                model.fit(X, y)
                val = score_chunked(model, t.X_val, t.y_val, t.kind)
                cost = _cost_dict(model, None)
                test = score_chunked(model, t.X_test, t.y_test, t.kind) if fidelity >= 1.0 else None
                if self.a.cost == "gatemate":  # synthesize the candidate for GateMate; its cells are the cost
                    from gatemate import gatemate_cost, uses_da4ml

                    if not uses_da4ml(model, fam) and lut_eq(cost) > self.a.gatemate_max_estimate:
                        raise RuntimeError(f"too large for GateMate: estimate {lut_eq(cost):.0f} LUT-eq, not synthesized")
                    gm = gatemate_cost(model, fam, os.path.join(self.a.out, ".gm_tmp"))
                    cost = dict(cost, xilinx_estimate_lut_eq=lut_eq(cost), gatemate=gm)
            c = cost["gatemate"]["cells_total"] if self.a.cost == "gatemate" else lut_eq(cost)
            rec.update(val_score=val, test_score=test, cost=cost, lut_eq=c, error=None)
        except Exception as e:  # keep searching, as qlearn.search does
            rec.update(val_score=None, test_score=None, cost=None, lut_eq=None, error=f"{type(e).__name__}: {e}"[:2000])
            if self.a.verbose > 1:
                traceback.print_exc()
        finally:
            if self.a.trial_timeout:
                signal.alarm(0)
        rec["params"] = {k: v for k, v in trial.params.items() if k != "family"}
        rec["fit_seconds"] = time.time() - start
        rec["wall"] = time.time() - self.t0
        self.budget_used += fidelity
        rec["budget_used"] = self.budget_used
        self.n_eval += 1
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        if self.a.verbose:
            s = "failed " + rec["error"][:80] if rec["error"] else f"val {rec['val_score']:.4f} lut_eq {rec['lut_eq']:.0f}"
            print(f"[{self.run_id} {rec['n']:3d} r={fidelity:.2f}] {fam:14s} {s} ({rec['fit_seconds']:.1f}s)", flush=True)
        return rec

    @staticmethod
    def objectives(rec):
        if rec["error"] is not None:
            return None
        return rec["val_score"], math.log10(rec["lut_eq"] + 1.0)

    # ---------------------------------------------------------------------------------------------
    def run_random(self):
        from qlearn.automl import RandomTrial

        rng = np.random.default_rng(self.a.seed)
        for _ in range(self.a.trials):
            self.evaluate(RandomTrial(rng))

    def run_optuna(self, sampler):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(directions=["maximize", "minimize"], sampler=sampler)
        for _ in range(self.a.trials):
            trial = study.ask()
            rec = self.evaluate(trial)
            obj = self.objectives(rec)
            if obj is None:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            else:
                study.tell(trial, list(obj))

    def run_sha(self, eta=3, r0=None):
        """Two-rung successive halving with Pareto-rank promotion, in batches so that later batches can
        still be sampled after earlier promotions (budget counted in full-fidelity evaluations)."""
        import optuna

        from qlearn.automl import RandomTrial

        r0 = r0 or 1.0 / eta
        rng = np.random.default_rng(self.a.seed)
        budget = float(self.a.trials)
        batch = max(eta * 3, 9)
        low = []  # (rec, params)
        promoted = set()
        while self.budget_used + r0 < budget - 1e-9:
            # low-fidelity batch
            for _ in range(batch):
                if self.budget_used + r0 > budget - 1e-9:
                    break
                tr = RandomTrial(rng)
                rec = self.evaluate(tr, fidelity=r0)
                low.append((rec, dict(tr.params)))
            # promote the best 1/eta of all low-fidelity results so far, by Pareto rank then error
            ok = [(i, r, p) for i, (r, p) in enumerate(low) if r["error"] is None and i not in promoted]
            if not ok:
                continue
            pts = [(error_of(r["val_score"]), math.log10(r["lut_eq"] + 1)) for _, r, _ in ok]
            ranks = pareto_rank(pts)
            order = sorted(range(len(ok)), key=lambda k: (ranks[k], pts[k][0]))
            n_prom = max(1, len(ok) // eta)
            for k in order[:n_prom]:
                if self.budget_used + 1.0 > budget + 1e-9:
                    break
                i, r, p = ok[k]
                promoted.add(i)
                self.evaluate(optuna.trial.FixedTrial(p), fidelity=1.0, parent=r["n"])

    # ---------------------------------------------------------------------------------------------
    def go(self):
        if os.path.exists(self.path):
            with open(self.path) as f:
                lines = [json.loads(l) for l in f if l.strip()]
            if lines and lines[-1].get("done"):
                print(f"{self.run_id}: already done")
                return
            os.remove(self.path)  # restart an interrupted run from scratch
        print(f"{self.run_id}: {self.task.describe()}; families {self.fams}", flush=True)
        m = self.a.method
        if m == "random":
            self.run_random()
        elif m == "nsga2":
            import optuna

            self.run_optuna(
                optuna.samplers.NSGAIISampler(seed=self.a.seed, population_size=max(8, min(30, self.a.trials // 3)))
            )
        elif m == "motpe":
            import optuna

            self.run_optuna(optuna.samplers.TPESampler(seed=self.a.seed, n_startup_trials=10, multivariate=True))
        elif m == "sha":
            self.run_sha()
        else:
            raise SystemExit(f"unknown method {m}")
        with open(self.path, "a") as f:
            f.write(json.dumps({"done": True, "run": self.run_id, "wall": time.time() - self.t0}) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True)
    p.add_argument("--families", default="all")
    p.add_argument("--method", default="nsga2", choices=["random", "nsga2", "motpe", "sha"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trials", type=int, default=60, help="budget in full-fidelity evaluations")
    p.add_argument("--qat-epochs", type=int, default=30)
    p.add_argument("--nn-epochs", type=int, default=20)
    p.add_argument("--out", default="results/pilot")
    p.add_argument("--trial-timeout", type=float, default=0, help="seconds per candidate (0: none); over it = failed")
    p.add_argument("--tree-max-train", type=int, default=0, help="train tree ensembles on at most this many samples")
    p.add_argument("--cost", default="estimate", choices=["estimate", "gatemate"],
                   help="estimate: qlearn's Xilinx LUT+50*DSP estimate; gatemate: Yosys synthesis for GateMate per "
                        "candidate (cells), needs yosys and ghdl (and da4ml for HGQ2)")  # fmt: skip
    p.add_argument("--gatemate-max-estimate", type=float, default=60000,
                   help="with --cost gatemate: candidates on the VHDL route whose Xilinx estimate exceeds this many LUT-eq "
                        "are recorded as failed without synthesis (da4ml designs, which have no multipliers, are "
                        "always synthesized (the largest GateMate, CCGM1A4, has about 80k CPEs)")  # fmt: skip
    p.add_argument("--verbose", type=int, default=1)
    Run(p.parse_args(argv)).go()


if __name__ == "__main__":
    main()

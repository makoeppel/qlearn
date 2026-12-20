"""Hardware-aware model search.

``search`` samples (model family x hyperparameters x bit widths), trains each
candidate, evaluates it *bit-exactly* on validation data, estimates its FPGA cost
and returns the Pareto front of score vs. cost under optional hard budgets.

Families are plain functions ``(trial, ctx) -> model`` registered with
``@family``; models must provide ``fit``, ``score`` and ``cost()``.  Native
families give ``QModel`` objects; ``conifer_*`` use conifer, and ``qkeras_net`` /
``hgq2_net`` build quantized networks (a given Keras model, or MLP / CNN templates)
with qkeras-v3 or HGQ2 when those packages are installed.

Uses optuna's NSGA-II sampler when optuna is installed, random search otherwise.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .api import QModel
from .fixed import FixedType
from .qat import QATConfig
from .quantize import QConfig

# =====================================================================================
# trial shim (random search) with an optuna-compatible subset of the API
# =====================================================================================


class RandomTrial:
    def __init__(self, rng):
        self.rng = rng
        self.params = {}

    def suggest_int(self, name, lo, hi, log=False, step=1):
        if log:
            v = int(round(math.exp(self.rng.uniform(math.log(lo), math.log(hi)))))
        else:
            v = int(self.rng.integers(lo, hi + 1))
            v = lo + ((v - lo) // step) * step
        self.params[name] = v
        return v

    def suggest_float(self, name, lo, hi, log=False):
        v = float(math.exp(self.rng.uniform(math.log(lo), math.log(hi)))) if log else float(self.rng.uniform(lo, hi))
        self.params[name] = v
        return v

    def suggest_categorical(self, name, choices):
        v = choices[int(self.rng.integers(len(choices)))]
        self.params[name] = v
        return v

    def set_user_attr(self, k, v):
        pass


# =====================================================================================
# family registry
# =====================================================================================
FAMILIES: dict[str, dict] = {}


def family(name, task="classify", requires=None, default=True, inputs="tabular"):
    """Register a model family.

    Args:
        name: Family name.
        task: ``"classify"``, ``"regress"`` or ``"any"``.
        requires: Optional package the family needs (``"conifer"``, ``"hgq2"``, ``"qkeras"``).
        default: Searched when the user names no families.
        inputs: ``"tabular"`` (feature vectors only) or ``"any"`` (also inputs with spatial axes).
    """

    def deco(f):
        FAMILIES[name] = dict(fn=f, task=task, requires=requires, default=default, inputs=inputs)
        return f

    return deco


@dataclass
class Ctx:
    input_type: FixedType
    task: str
    n_features: int
    n_classes: int
    seed: int = 0
    qat_epochs: int = 100
    nn_epochs: int = 60
    input_shape: tuple = ()
    base_spec: object = None
    nn_space: object = None


def _qcfg(trial, ctx, lut=False, act=True, wmin=2, wmax=12):
    kw = dict(input_type=ctx.input_type, weight_bits=trial.suggest_int("weight_bits", wmin, wmax))
    if act:
        kw["act_bits"] = trial.suggest_int("act_bits", 6, 18)
    if lut:
        kw["lut_in_bits"] = trial.suggest_int("lut_in_bits", 6, 12)
        kw["lut_out_bits"] = trial.suggest_int("lut_out_bits", 4, 14)
    return QConfig(**kw)


def _qat(trial, ctx):
    return QATConfig(epochs=ctx.qat_epochs, seed=ctx.seed) if trial.suggest_categorical("qat", [True, False]) else None


def _scaled(trial, est, allow_none=False):
    sc = trial.suggest_categorical("scaler", ["standard", "none"]) if allow_none else "standard"
    return make_pipeline(StandardScaler(), est) if sc == "standard" else est


# ---- native classifiers -----------------------------------------------------------------
@family("logreg")
def _f_logreg(trial, ctx):
    from sklearn.linear_model import LogisticRegression

    C = trial.suggest_float("C", 1e-3, 1e2, log=True)
    return QModel(
        _scaled(trial, LogisticRegression(C=C, max_iter=2000)), _qcfg(trial, ctx, act=False), _qat(trial, ctx)
    )


@family("linsvc")
def _f_linsvc(trial, ctx):
    from sklearn.svm import LinearSVC

    C = trial.suggest_float("C", 1e-3, 1e2, log=True)
    return QModel(_scaled(trial, LinearSVC(C=C, max_iter=5000)), _qcfg(trial, ctx, act=False), _qat(trial, ctx))


@family("lda")
def _f_lda(trial, ctx):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    return QModel(LinearDiscriminantAnalysis(), _qcfg(trial, ctx, act=False), _qat(trial, ctx))


@family("gnb")
def _f_gnb(trial, ctx):
    from sklearn.naive_bayes import GaussianNB

    vs = trial.suggest_float("var_smoothing", 1e-10, 1e-2, log=True)
    return QModel(_scaled(trial, GaussianNB(var_smoothing=vs)), _qcfg(trial, ctx), _qat(trial, ctx))


@family("qda")
def _f_qda(trial, ctx):
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    r = trial.suggest_float("reg_param", 1e-4, 0.9, log=True)
    return QModel(_scaled(trial, QuadraticDiscriminantAnalysis(reg_param=r)), _qcfg(trial, ctx), _qat(trial, ctx))


@family("poly2")
def _f_poly2(trial, ctx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import PolynomialFeatures

    C = trial.suggest_float("C", 1e-3, 1e2, log=True)
    est = make_pipeline(
        StandardScaler(), PolynomialFeatures(2, include_bias=False), LogisticRegression(C=C, max_iter=3000)
    )
    return QModel(est, _qcfg(trial, ctx), _qat(trial, ctx))


@family("centroid")
def _f_centroid(trial, ctx):
    from sklearn.neighbors import NearestCentroid

    m = trial.suggest_categorical("metric", ["euclidean", "manhattan"])
    return QModel(_scaled(trial, NearestCentroid(metric=m)), _qcfg(trial, ctx, act=False))


@family("knn", default=False)
def _f_knn(trial, ctx):
    from sklearn.neighbors import KNeighborsClassifier

    k = trial.suggest_int("k", 1, 9, step=2)
    p = trial.suggest_categorical("p", [1, 2])
    return QModel(_scaled(trial, KNeighborsClassifier(k, p=p)), _qcfg(trial, ctx, act=False))


@family("svc_rbf")
def _f_svc(trial, ctx):
    from sklearn.svm import SVC

    C = trial.suggest_float("C", 1e-2, 1e2, log=True)
    g = trial.suggest_float("gamma", 1e-3, 1.0, log=True)
    return QModel(_scaled(trial, SVC(C=C, gamma=g)), _qcfg(trial, ctx, lut=True), _qat(trial, ctx))


@family("rff")
def _f_rff(trial, ctx):
    from sklearn.kernel_approximation import RBFSampler
    from sklearn.linear_model import LogisticRegression

    D = trial.suggest_int("n_components", 4, 64, log=True)
    g = trial.suggest_float("gamma", 1e-2, 2.0, log=True)
    C = trial.suggest_float("C", 1e-2, 1e2, log=True)
    est = make_pipeline(
        StandardScaler(),
        RBFSampler(gamma=g, n_components=D, random_state=ctx.seed),
        LogisticRegression(C=C, max_iter=3000),
    )
    return QModel(est, _qcfg(trial, ctx, lut=True), _qat(trial, ctx))


# ---- native regressors -----------------------------------------------------------------
@family("ridge", task="regress")
def _f_ridge(trial, ctx):
    from sklearn.linear_model import Ridge

    a = trial.suggest_float("alpha", 1e-4, 1e2, log=True)
    return QModel(_scaled(trial, Ridge(alpha=a)), _qcfg(trial, ctx, act=False), _qat(trial, ctx))


@family("poly2_ridge", task="regress")
def _f_poly2r(trial, ctx):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures

    a = trial.suggest_float("alpha", 1e-4, 1e2, log=True)
    est = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=a))
    return QModel(est, _qcfg(trial, ctx), _qat(trial, ctx))


@family("svr_rbf", task="regress")
def _f_svr(trial, ctx):
    from sklearn.svm import SVR

    C = trial.suggest_float("C", 1e-1, 1e3, log=True)
    g = trial.suggest_float("gamma", 1e-3, 1.0, log=True)
    return QModel(_scaled(trial, SVR(C=C, gamma=g)), _qcfg(trial, ctx, lut=True))


@family("rff_ridge", task="regress")
def _f_rffr(trial, ctx):
    from sklearn.kernel_approximation import RBFSampler
    from sklearn.linear_model import Ridge

    D = trial.suggest_int("n_components", 4, 64, log=True)
    g = trial.suggest_float("gamma", 1e-2, 2.0, log=True)
    a = trial.suggest_float("alpha", 1e-4, 1e1, log=True)
    est = make_pipeline(StandardScaler(), RBFSampler(gamma=g, n_components=D, random_state=ctx.seed), Ridge(alpha=a))
    return QModel(est, _qcfg(trial, ctx, lut=True), _qat(trial, ctx))


# ---- external -------------------------------------------------------------------------------
def _score_type(trial, prefix="score"):
    w = trial.suggest_int(f"{prefix}_bits", 8, 20)
    return f"ap_fixed<{w},{min(w - 2, 8)}>"


@family("conifer_gbdt", requires="conifer")
def _f_gbdt(trial, ctx):
    from sklearn.ensemble import GradientBoostingClassifier

    from .ext.conifer import ConiferModel

    est = GradientBoostingClassifier(
        n_estimators=trial.suggest_int("n_estimators", 5, 100, log=True),
        max_depth=trial.suggest_int("max_depth", 1, 5),
        learning_rate=trial.suggest_float("learning_rate", 0.03, 0.5, log=True),
        random_state=ctx.seed,
    )
    return ConiferModel(est, str(ctx.input_type), _score_type(trial))


@family("conifer_gbdt_reg", task="regress", requires="conifer")
def _f_gbdtr(trial, ctx):
    from sklearn.ensemble import GradientBoostingRegressor

    from .ext.conifer import ConiferModel

    est = GradientBoostingRegressor(
        n_estimators=trial.suggest_int("n_estimators", 5, 100, log=True),
        max_depth=trial.suggest_int("max_depth", 1, 5),
        learning_rate=trial.suggest_float("learning_rate", 0.03, 0.5, log=True),
        random_state=ctx.seed,
    )
    return ConiferModel(est, str(ctx.input_type), _score_type(trial))


@family("conifer_rf", requires="conifer", default=False)
def _f_rf(trial, ctx):
    from sklearn.ensemble import RandomForestClassifier

    from .ext.conifer import ConiferModel

    est = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 5, 60, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 6),
        random_state=ctx.seed,
    )
    return ConiferModel(est, str(ctx.input_type), _score_type(trial))


@family("hgq2_mlp", requires="hgq2", default=False)
def _f_hgq(trial, ctx):
    from .ext.hgq2 import HGQ2Classifier

    h = trial.suggest_int("hidden", 4, 64, log=True)
    depth = trial.suggest_int("depth", 1, 2)
    return HGQ2Classifier(
        hidden=(h,) * depth,
        input_type=str(ctx.input_type),
        beta0=trial.suggest_float("beta0", 1e-7, 1e-4, log=True),
        epochs=ctx.nn_epochs,
        random_state=ctx.seed,
    )


@family("hgq2_mlp_reg", task="regress", requires="hgq2", default=False)
def _f_hgqr(trial, ctx):
    from .ext.hgq2 import HGQ2Regressor

    h = trial.suggest_int("hidden", 4, 64, log=True)
    return HGQ2Regressor(
        hidden=(h,),
        input_type=str(ctx.input_type),
        beta0=trial.suggest_float("beta0", 1e-7, 1e-4, log=True),
        epochs=ctx.nn_epochs,
        random_state=ctx.seed,
    )


@family("qkeras_mlp", requires="qkeras", default=False)
def _f_qk(trial, ctx):
    from .ext.qkeras_v3 import QKerasClassifier

    return QKerasClassifier(
        hidden=(trial.suggest_int("hidden", 4, 64, log=True),),
        input_type=str(ctx.input_type),
        weight_bits=trial.suggest_int("weight_bits", 2, 8),
        act_bits=trial.suggest_int("act_bits", 3, 10),
        epochs=ctx.nn_epochs,
        random_state=ctx.seed,
    )


def _net(trial, ctx, flavor):
    from .nn import QNetClassifier, QNetRegressor
    from .nn.space import NetSpace, sample_hgq2, sample_qkeras_quant, sample_spec

    space = ctx.nn_space or NetSpace()
    spec, width = sample_spec(trial, ctx.base_spec, ctx.input_shape, space)
    kw = dict(
        flavor=flavor,
        spec=spec,
        width=width,
        input_type=str(ctx.input_type),
        epochs=ctx.nn_epochs,
        random_state=ctx.seed,
    )
    if flavor == "qkeras":
        kw["quant"] = sample_qkeras_quant(trial, len(spec.weighted), space)
    else:
        kw.update(sample_hgq2(trial, space))
    return (QNetClassifier if ctx.task == "classify" else QNetRegressor)(**kw)


@family("qkeras_net", task="any", requires="qkeras", inputs="any")
def _f_qknet(trial, ctx):
    """qkeras-v3 network: per-layer weight / activation bit widths and layer widths."""
    return _net(trial, ctx, "qkeras")


@family("hgq2_net", task="any", requires="hgq2", inputs="any")
def _f_hgqnet(trial, ctx):
    """HGQ2 network: learned bit widths; regularization strength, starting bit widths and layer widths."""
    return _net(trial, ctx, "hgq2")


def _requirement_ok(req):
    if req is None:
        return True
    from .ext import available

    a = available()
    if req == "qkeras":
        return a["qkeras"] == "qkeras-v3"
    if req == "hgq2":
        return a["hgq2"] and a["hls4ml"]
    return bool(a.get(req))


def list_families(task=None, available_only=True, inputs=None):
    """Names of the registered families.

    Args:
        task: Only families for ``"classify"`` or ``"regress"`` (families for any task included).
        available_only: Only families whose required package is installed.
        inputs: ``"any"``: only families that accept inputs with spatial axes (images, sequences).
    """
    return [
        n
        for n, f in FAMILIES.items()
        if (task is None or f["task"] in (task, "any"))
        and (inputs is None or f["inputs"] == inputs)
        and (not available_only or _requirement_ok(f["requires"]))
    ]


# =====================================================================================
# search
# =====================================================================================
COST_METRICS = {
    "luts": lambda c: c["luts"],
    "brams": lambda c: c.get("brams", 0),
    "lut_eq": lambda c: c["luts"] + 50 * c["dsps"],  # DSP ~ 50 LUTs
    "dsps": lambda c: c["dsps"],
    "latency": lambda c: c["latency_cycles"],
    "ffs": lambda c: c["ffs"],
}


@dataclass
class Candidate:
    number: int
    family: str
    params: dict
    score: float
    cost: dict
    model: object = None
    feasible: bool = True
    fit_seconds: float = 0.0
    error: str | None = None

    def row(self, metric):
        return dict(
            n=self.number,
            family=self.family,
            score=round(self.score, 4),
            **self.cost,
            feasible=self.feasible,
            params=self.params,
        )


@dataclass
class SearchResult:
    candidates: list
    cost_metric: str
    task: str

    @property
    def ok(self):
        return [c for c in self.candidates if c.error is None]

    @property
    def pareto(self):
        f = COST_METRICS[self.cost_metric]
        pts = [c for c in self.ok if c.feasible]
        front = []
        for c in pts:
            dominated = any(
                (o.score >= c.score and f(o.cost) <= f(c.cost)) and (o.score > c.score or f(o.cost) < f(c.cost))
                for o in pts
            )
            if not dominated:
                front.append(c)
        return sorted(front, key=lambda c: f(c.cost))

    def best(self, **budget):
        """Highest-scoring feasible candidate, optionally under extra budget e.g. best(luts=2000)."""
        pts = [c for c in self.ok if c.feasible and _within(c.cost, budget)]
        return max(pts, key=lambda c: c.score) if pts else None

    def table(self, which="pareto") -> str:
        rows = self.pareto if which == "pareto" else sorted(self.ok, key=lambda c: -c.score)
        hdr = f"{'#':>4} {'family':14s} {'score':>7} {'LUT':>8} {'FF':>8} {'DSP':>5} {'BRAM':>5} {'lat':>4}  params"
        lines = [hdr, "-" * len(hdr)]
        for c in rows:
            p = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in c.params.items())
            lines.append(
                f"{c.number:>4} {c.family:14s} {c.score:7.4f} {c.cost['luts']:>8} {c.cost['ffs']:>8} "
                f"{c.cost['dsps']:>5} {c.cost.get('brams', 0):>5} {c.cost['latency_cycles']:>4}  {p}"
            )
        return "\n".join(lines)

    def to_dataframe(self):
        import pandas as pd

        return pd.DataFrame([c.row(self.cost_metric) for c in self.ok])


def _within(cost, budget):
    for k, v in (budget or {}).items():
        key = {"latency": "latency_cycles"}.get(k, k)
        if cost.get(key, 0) > v:
            return False
    return True


def _cost_dict(model, cost_params):
    try:
        c = model.cost(cost_params) if isinstance(model, QModel) else model.cost()
    except TypeError:
        c = model.cost()
    return c.as_dict()


def search(
    X,
    y,
    X_val=None,
    y_val=None,
    *,
    input_type="ap_fixed<16,6>",
    families=None,
    n_trials: int = 50,
    budget: dict | None = None,
    cost_metric: str = "lut_eq",
    timeout: float | None = None,
    seed: int = 0,
    qat_epochs: int = 100,
    nn_epochs: int = 60,
    cost_params=None,
    model=None,
    nn_space=None,
    keep_models: bool = True,
    use_optuna: bool | None = None,
    verbose: bool = True,
) -> SearchResult:
    """Find the best quantized model for a task: search model families, hyperparameters and bit widths for the
    score-vs-cost Pareto front.

    Every candidate is trained, scored on validation data with its firmware arithmetic and costed with its
    ``cost()``. Families range from quantized sklearn models through conifer trees to qkeras-v3 and HGQ2
    networks; see :func:`list_families`.

    Args:
        X: Training inputs (float): feature vectors ``(n, features)``, or ``(n, length, channels)`` /
            ``(n, height, width, channels)`` for the network families.
        y: Training targets; the task (classification or regression) is inferred from them.
        X_val: Validation inputs (default: a 25 % split of ``X``).
        y_val: Validation targets.
        input_type: Firmware input type shared by every candidate.
        families: Family names to search (default: every default family available for the task;
            see :func:`~qlearn.list_families`).
        n_trials: Number of candidates.
        budget: Hard limits, e.g. ``{"luts": 5000, "dsps": 0, "latency": 10}``; candidates over budget are
            kept but marked infeasible.
        cost_metric: ``"lut_eq"`` (LUT + 50 x DSP), ``"luts"``, ``"dsps"``, ``"brams"``, ``"latency"`` or
            ``"ffs"``.
        timeout: Stop after this many seconds.
        seed: Random seed.
        qat_epochs: QAT epochs for native families.
        nn_epochs: Training epochs for the neural-network families.
        cost_params: :class:`~qlearn.CostParams` for the native cost model.
        model: A Keras model (float, qkeras-v3 or HGQ2) or :class:`~qlearn.nn.NetSpec` whose architecture the
            network families (``qkeras_net``, ``hgq2_net``) re-quantize and re-size, as AutoQKeras did; without
            it they search MLP / CNN templates.
        nn_space: :class:`~qlearn.nn.NetSpace` with the network families' ranges (bit widths, width factors,
            per-layer or per-model granularity, HGQ2 regularization, template sizes).
        keep_models: Keep the fitted models in the result.
        use_optuna: Use optuna's NSGA-II sampler (default: if optuna is installed); random search otherwise.
        verbose: Print one line per trial.

    Returns:
        A ``SearchResult`` with ``pareto``, ``best(**budget)``, ``table()`` and ``to_dataframe()``.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim < 2:
        raise ValueError("X must have a sample axis and at least one feature axis")
    task = "classify" if (y.dtype.kind in "OUSb" or (y.dtype.kind in "iu" and len(np.unique(y)) <= 50)) else "regress"
    if X_val is None:
        strat = y if task == "classify" else None
        X, X_val, y, y_val = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=strat)
    t_in = FixedType.parse(input_type) if isinstance(input_type, str) else input_type
    base_spec = None
    if model is not None:
        from .nn import NetSpec, from_keras

        base_spec = model if isinstance(model, NetSpec) else from_keras(model)
        if base_spec.input_shape is not None and tuple(base_spec.input_shape) != tuple(X.shape[1:]):
            raise ValueError(f"model expects inputs of shape {base_spec.input_shape}, X has {tuple(X.shape[1:])}")
    ctx = Ctx(
        t_in,
        task,
        int(np.prod(X.shape[1:])),
        len(np.unique(y)) if task == "classify" else 0,
        seed,
        qat_epochs,
        nn_epochs,
        tuple(X.shape[1:]),
        base_spec,
        nn_space,
    )
    spatial = X.ndim > 2
    if families:
        fams = list(families)
    else:
        fams = [n for n in list_families(task, inputs="any" if spatial else None) if FAMILIES[n]["default"]]
        if not fams:
            raise ValueError(
                "no model family is available for this data; inputs with spatial axes need qkeras-v3 or HGQ2 "
                "(pip install 'qlearn[qkeras]' or 'qlearn[hgq2]')"
            )
    for f in fams:
        if f not in FAMILIES:
            raise ValueError(f"unknown family {f}; known: {sorted(FAMILIES)}")
        if FAMILIES[f]["task"] not in (task, "any"):
            raise ValueError(f"family {f} is for task {FAMILIES[f]['task']}, data is {task}")
        if spatial and FAMILIES[f]["inputs"] != "any":
            raise ValueError(f"family {f} needs feature vectors; X has shape {X.shape}")
        if not _requirement_ok(FAMILIES[f]["requires"]):
            raise ValueError(f"family {f} needs {FAMILIES[f]['requires']} which is not available")
    metric = COST_METRICS[cost_metric]
    cands: list[Candidate] = []
    t0 = time.time()

    def evaluate(trial, number):
        fam = trial.suggest_categorical("family", fams)
        start = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = FAMILIES[fam]["fn"](trial, ctx)
                model.fit(X, y)
                sc = float(model.score(X_val, y_val))
                cost = _cost_dict(model, cost_params)
            params = {k: v for k, v in trial.params.items() if k != "family"}
            c = Candidate(
                number,
                fam,
                params,
                sc,
                cost,
                model if keep_models else None,
                _within(cost, budget),
                time.time() - start,
            )
        except Exception as e:  # keep searching
            params = {k: v for k, v in trial.params.items() if k != "family"}
            c = Candidate(
                number,
                fam,
                params,
                -np.inf,
                {"luts": 0, "ffs": 0, "dsps": 0, "brams": 0, "latency_cycles": 0},
                None,
                False,
                time.time() - start,
                f"{type(e).__name__}: {e}",
            )
            if verbose:
                print(f"[{number:3d}] {fam:14s} failed: {c.error[:120]}")
        cands.append(c)
        if verbose and c.error is None:
            print(
                f"[{number:3d}] {fam:14s} score {c.score:.4f}  {metric(c.cost):>9.0f} {cost_metric}"
                f"{'' if c.feasible else '  (over budget)'}  ({c.fit_seconds:.1f}s)"
            )
        return c

    opt = use_optuna
    if opt is None:
        try:
            import optuna  # noqa: F401

            opt = True
        except ImportError:
            opt = False
    if opt:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def constraints(ft):
            return ft.user_attrs.get("constraint", (0.0,))

        sampler = optuna.samplers.NSGAIISampler(
            seed=seed, constraints_func=constraints if budget else None, population_size=max(8, min(30, n_trials // 3))
        )
        study = optuna.create_study(directions=["maximize", "minimize"], sampler=sampler)

        def objective(trial):
            c = evaluate(trial, trial.number)
            if c.error is not None:
                raise optuna.TrialPruned()
            if budget:
                viol = max(
                    [
                        (c.cost.get({"latency": "latency_cycles"}.get(k, k), 0) - v) / max(v, 1)
                        for k, v in budget.items()
                    ]
                    + [-1.0]
                )
                trial.set_user_attr("constraint", (viol,))
            return c.score, float(metric(c.cost))

        study.optimize(objective, n_trials=n_trials, timeout=timeout, catch=())
    else:
        rng = np.random.default_rng(seed)
        for i in range(n_trials):
            if timeout and time.time() - t0 > timeout:
                break
            evaluate(RandomTrial(rng), i)
    return SearchResult(cands, cost_metric, task)

"""Lower fitted sklearn estimators / pipelines to a chain of float ops.

``lower(est)`` returns a ``FloatModel`` whose ``predict`` reproduces
``est.predict`` (up to float round-off), followed by ``fold`` which merges
consecutive affine ops (scalers, PCA, linear models collapse to one matrix).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .ir import (
    FAffine,
    FArgMax,
    FArgMin,
    FBinarize,
    FDistance,
    FLut,
    FOutput,
    FOvoVote,
    FPoly2,
    FThreshold,
    FTopKMean,
    FTopKVote,
    run_float,
)


class NotSupported(TypeError):
    pass


@dataclass
class FloatModel:
    ops: list
    task: str  # 'classify' | 'regress'
    labels: np.ndarray | None = None
    n_in: int = 0
    meta: dict = field(default_factory=dict)

    def predict(self, X):
        out = run_float(self.ops, X)
        if self.task == "classify":
            return self.labels[out]
        return out[:, 0] if out.ndim == 2 and out.shape[1] == 1 and self.meta.get("y_1d", True) else out

    def summary(self):
        return " -> ".join(repr(o) for o in self.ops)


# =====================================================================================
# registry
# =====================================================================================
_LOWER = {}
_TRANSFORM = {}


def register(*names):
    def deco(f):
        for n in names:
            _LOWER[n] = f
        return f

    return deco


def register_transform(*names):
    def deco(f):
        for n in names:
            _TRANSFORM[n] = f
        return f

    return deco


def supported_estimators():
    return sorted(_LOWER), sorted(_TRANSFORM)


def _name(est):
    return type(est).__name__


# =====================================================================================
# transformers -> list of float ops
# =====================================================================================


@register_transform("StandardScaler")
def _std(est, n):
    mean = est.mean_ if est.with_mean and est.mean_ is not None else np.zeros(n)
    scale = est.scale_ if est.with_std and est.scale_ is not None else np.ones(n)
    return [FAffine(np.diag(1.0 / scale), -mean / scale)]


@register_transform("MinMaxScaler")
def _minmax(est, n):
    if getattr(est, "clip", False):
        raise NotSupported("MinMaxScaler(clip=True) is not supported")
    return [FAffine(np.diag(est.scale_), est.min_.astype(float))]


@register_transform("MaxAbsScaler")
def _maxabs(est, n):
    return [FAffine(np.diag(1.0 / est.scale_), np.zeros(n))]


@register_transform("RobustScaler")
def _robust(est, n):
    c = est.center_ if est.with_centering else np.zeros(n)
    s = est.scale_ if est.with_scaling else np.ones(n)
    return [FAffine(np.diag(1.0 / s), -c / s)]


@register_transform("PCA", "IncrementalPCA")
def _pca(est, n):
    W = est.components_.copy()
    if est.whiten:
        W = W / np.sqrt(est.explained_variance_)[:, None]
    return [FAffine(W, -W @ est.mean_)]


@register_transform("TruncatedSVD")
def _tsvd(est, n):
    return [FAffine(est.components_.copy(), np.zeros(est.components_.shape[0]))]


@register_transform("Binarizer")
def _binarizer(est, n):
    return [FBinarize(np.full(n, float(est.threshold)))]


@register_transform("PolynomialFeatures")
def _polyf(est, n):
    if est.degree != 2 or est.interaction_only:
        raise NotSupported("PolynomialFeatures: only degree=2, interaction_only=False")
    # sklearn order: [1], x_0..x_n-1, x0^2, x0x1, ..., which equals FPoly2('full') order
    ops = [FPoly2("full")]
    if est.include_bias:
        m = n + n * (n + 1) // 2
        W = np.vstack([np.zeros((1, m)), np.eye(m)])
        b = np.zeros(m + 1)
        b[0] = 1.0
        ops.append(FAffine(W, b))
    return ops


@register_transform("RBFSampler")
def _rbfs(est, n):
    # sqrt(2/D) * cos(x W + offset)
    W = est.random_weights_.T.copy()
    D = W.shape[0]
    return [FAffine(W, est.random_offset_.copy()), FLut("cos", {}), FAffine(np.eye(D) * np.sqrt(2.0 / D), np.zeros(D))]


# =====================================================================================
# final estimators
# =====================================================================================


def _linear_head(coef, intercept, classes):
    coef = np.atleast_2d(coef)
    intercept = np.atleast_1d(intercept).astype(float)
    if coef.shape[0] == 1:
        return [FAffine(coef, intercept), FThreshold()], "classify", np.asarray(classes)
    return [FAffine(coef, intercept), FArgMax()], "classify", np.asarray(classes)


@register(
    "LogisticRegression",
    "LogisticRegressionCV",
    "LinearSVC",
    "RidgeClassifier",
    "RidgeClassifierCV",
    "SGDClassifier",
    "Perceptron",
    "PassiveAggressiveClassifier",
    "LinearDiscriminantAnalysis",
)
def _lin_clf(est, n):
    return _linear_head(est.coef_, est.intercept_, est.classes_)


@register(
    "LinearRegression",
    "Ridge",
    "RidgeCV",
    "Lasso",
    "LassoCV",
    "ElasticNet",
    "ElasticNetCV",
    "SGDRegressor",
    "BayesianRidge",
    "ARDRegression",
    "HuberRegressor",
    "LinearSVR",
    "Lars",
    "LassoLars",
    "TheilSenRegressor",
    "OrthogonalMatchingPursuit",
    "QuantileRegressor",
    "PassiveAggressiveRegressor",
    "TweedieRegressor",
)
def _lin_reg(est, n):
    if _name(est) == "TweedieRegressor" and est.power != 0:
        raise NotSupported("TweedieRegressor: only power=0 (identity link)")
    coef = np.atleast_2d(est.coef_)
    b = np.atleast_1d(est.intercept_).astype(float) * np.ones(coef.shape[0])
    return [FAffine(coef, b), FOutput()], "regress", None, {"y_1d": np.ndim(est.coef_) == 1}


@register("GaussianNB")
def _gnb(est, n):
    # jll_c = log p_c - 0.5 sum log(2 pi var) - 0.5 sum (x - mu)^2 / var
    theta, var = est.theta_, est.var_
    A = -0.5 / var  # coefficient of x^2
    B = theta / var  # coefficient of x
    c = np.log(est.class_prior_) - 0.5 * np.log(2 * np.pi * var).sum(1) - 0.5 * (theta**2 / var).sum(1)
    W = np.hstack([B, A])  # matches FPoly2('diag') layout [x, x^2]
    return [FPoly2("diag"), FAffine(W, c), FArgMax()], "classify", est.classes_


@register("QuadraticDiscriminantAnalysis")
def _qda(est, n):
    K = len(est.classes_)
    pairs = FPoly2("full").pairs(n)
    W = np.zeros((K, n + len(pairs)))
    c = np.zeros(K)
    for k in range(K):
        R, S, mu = est.rotations_[k], est.scalings_[k], est.means_[k]
        M = (R / S) @ R.T  # inverse covariance (rank-aware)
        # -0.5 (x-mu)^T M (x-mu) = -0.5 x^T M x + mu^T M x - 0.5 mu^T M mu
        W[k, :n] = M @ mu
        for p, (i, j) in enumerate(pairs):
            W[k, n + p] = -0.5 * M[i, i] if i == j else -M[i, j]
        c[k] = -0.5 * mu @ M @ mu - 0.5 * np.log(S).sum() + np.log(est.priors_[k])
    return [FPoly2("full"), FAffine(W, c), FArgMax()], "classify", est.classes_


@register("MultinomialNB", "ComplementNB")
def _mnb(est, n):
    flp = est.feature_log_prob_
    prior = est.class_log_prior_
    if _name(est) == "ComplementNB" and len(est.classes_) > 1:
        prior = np.zeros_like(prior)
    return [FAffine(flp, prior.astype(float)), FArgMax()], "classify", est.classes_


@register("BernoulliNB")
def _bnb(est, n):
    flp = est.feature_log_prob_
    neg = np.log(1 - np.exp(flp))
    ops = []
    if est.binarize is not None:
        ops.append(FBinarize(np.full(n, float(est.binarize))))
    ops += [FAffine(flp - neg, est.class_log_prior_ + neg.sum(1)), FArgMax()]
    return ops, "classify", est.classes_


def _centroid_ops(C, metric):
    if metric in ("euclidean", "l2", "sqeuclidean"):
        # argmin ||x-c||^2 == argmax (2 c.x - ||c||^2)  -> one affine layer
        return [FAffine(2 * C, -(C**2).sum(1)), FArgMax()]
    if metric in ("manhattan", "l1", "cityblock"):
        return [FDistance(C, "l1"), FArgMin()]
    raise NotSupported(f"metric {metric!r} not supported")


@register("NearestCentroid")
def _nc(est, n):
    if getattr(est, "shrink_threshold", None):
        pass  # centroids_ already shrunk
    return _centroid_ops(est.centroids_, est.metric) + [], "classify", est.classes_


@register("KMeans", "MiniBatchKMeans", "BisectingKMeans")
def _km(est, n):
    C = est.cluster_centers_
    return _centroid_ops(C, "euclidean"), "classify", np.arange(C.shape[0])


def _knn_metric(est):
    m = est.effective_metric_
    p = est.effective_metric_params_.get("p", getattr(est, "p", 2))
    if m == "euclidean" or (m == "minkowski" and p == 2):
        return "l2sq"
    if m in ("manhattan", "cityblock", "l1") or (m == "minkowski" and p == 1):
        return "l1"
    raise NotSupported(f"kNN metric {m!r} (p={p}) not supported; use euclidean or manhattan")


@register("KNeighborsClassifier")
def _knn(est, n):
    if est.weights != "uniform":
        raise NotSupported("KNeighborsClassifier: only weights='uniform'")
    if est.outputs_2d_:
        raise NotSupported("multi-output kNN not supported")
    X = est._fit_X
    y = est._y
    metric = _knn_metric(est)
    if est.n_neighbors == 1:
        return [FDistance(X, metric), FArgMin(y.astype(np.int64))], "classify", est.classes_
    return (
        [FDistance(X, metric), FTopKVote(est.n_neighbors, y.astype(np.int64), len(est.classes_))],
        "classify",
        est.classes_,
    )


@register("KNeighborsRegressor")
def _knnr(est, n):
    if est.weights != "uniform":
        raise NotSupported("KNeighborsRegressor: only weights='uniform'")
    y = est._y
    y2 = y.reshape(len(y), -1).astype(float)
    return (
        [FDistance(est._fit_X, _knn_metric(est)), FTopKMean(est.n_neighbors, y2)],
        "regress",
        None,
        {"y_1d": y.ndim == 1},
    )


@register("SVC", "NuSVC")
def _svc(est, n):
    kernel = est.kernel
    K = len(est.classes_)
    sv = est.support_vectors_
    if kernel == "linear":
        kops = []
    elif kernel == "rbf":
        kops = [FDistance(sv, "l2sq"), FLut("exp_neg", {"gamma": est._gamma})]
    elif kernel == "poly":
        kops = [
            FAffine(sv, np.zeros(len(sv))),
            FLut("poly", {"gamma": est._gamma, "coef0": est.coef0, "degree": est.degree}),
        ]
    elif kernel == "sigmoid":
        kops = [FAffine(sv * est._gamma, np.full(len(sv), est.coef0)), FLut("tanh", {})]
    else:
        raise NotSupported(f"SVC kernel {kernel!r}")
    # dual coefficients -> one row per ovo pair (sklearn order: (0,1),(0,2),...,(1,2),...)
    nsv = est.n_support_
    start = np.concatenate([[0], np.cumsum(nsv)])
    dual = est._dual_coef_  # libsvm sign convention
    pairs = list(itertools.combinations(range(K), 2))
    W = np.zeros((len(pairs), len(sv)))
    for p, (i, j) in enumerate(pairs):
        si = slice(start[i], start[i + 1])
        sj = slice(start[j], start[j + 1])
        W[p, si] = dual[j - 1, si]
        W[p, sj] = dual[i, sj]
    b = est._intercept_.copy()
    if kernel == "linear":
        W = W @ sv  # collapse to one affine on x
    if K == 2:
        # sklearn's decision_function = -(libsvm decision); predict: classes_[dec > 0]
        return kops + [FAffine(-W, -b), FThreshold()], "classify", est.classes_
    return kops + [FAffine(W, b), FOvoVote(K)], "classify", est.classes_


@register("SVR", "NuSVR")
def _svr(est, n):
    if est.kernel == "linear":
        return [FAffine(est.coef_, est.intercept_), FOutput()], "regress", None
    if est.kernel != "rbf":
        raise NotSupported("SVR: kernel linear or rbf")
    return (
        [
            FDistance(est.support_vectors_, "l2sq"),
            FLut("exp_neg", {"gamma": est._gamma}),
            FAffine(est.dual_coef_, est.intercept_.astype(float)),
            FOutput(),
        ],
        "regress",
        None,
    )


# =====================================================================================
# entry points
# =====================================================================================


def lower(est, n_features: int | None = None) -> FloatModel:
    """Lower a fitted estimator or ``Pipeline`` to a chain of float ops.

    Args:
        est: Fitted sklearn estimator or ``Pipeline`` (see :func:`~qlearn.supported_estimators`).
        n_features: Number of input features, if the first step does not record ``n_features_in_``.

    Returns:
        A ``FloatModel`` whose ``predict`` reproduces ``est.predict``.

    Raises:
        NotSupported: For an estimator or transformer without a lowering rule.
    """
    from sklearn.pipeline import Pipeline

    steps = est.steps if isinstance(est, Pipeline) else [("est", est)]
    n = n_features if n_features is not None else getattr(steps[0][1], "n_features_in_", None)
    if n is None:
        raise ValueError("cannot infer number of input features; pass n_features")
    ops, nin = [], n
    cur = n
    for _, step in steps[:-1]:
        if step is None or step == "passthrough":
            continue
        tn = _name(step)
        if tn not in _TRANSFORM:
            raise NotSupported(f"transformer {tn} is not supported. Supported: {sorted(_TRANSFORM)}")
        new = _TRANSFORM[tn](step, cur)
        ops += new
        cur = int(np.asarray(run_float(new, np.zeros((1, cur)))).shape[1])
    final = steps[-1][1]
    fn = _name(final)
    if fn not in _LOWER:
        raise NotSupported(
            f"estimator {fn} is not supported natively. Supported: {sorted(_LOWER)}. "
            "Trees: use qlearn.ext.conifer; NNs: qlearn.ext.hgq2 / qlearn.ext.qkeras_v3."
        )
    res = _LOWER[fn](final, cur)
    fops, task, labels = res[:3]
    meta = res[3] if len(res) > 3 else {}
    meta["estimator"] = fn
    return FloatModel(ops + fops, task, None if labels is None else np.asarray(labels), nin, meta)


def _absorb_affine_into_quadratic(A, b, mode, W, c):
    """FAffine(A,b) -> FPoly2(mode) -> FAffine(W,c)  ==>  FPoly2(mode') -> FAffine(W',c') on x."""
    m, n = A.shape
    pairs = FPoly2(mode).pairs(m)
    Wl, Wq = W[:, :m], W[:, m:]
    K = W.shape[0]
    Q = np.zeros((K, n, n))
    L = Wl @ A
    c2 = c + Wl @ b
    for p, (i, j) in enumerate(pairs):
        w = Wq[:, p][:, None, None]
        Q += w * np.outer(A[i], A[j])[None]
        L += Wq[:, p][:, None] * (b[i] * A[j] + b[j] * A[i])[None]
        c2 = c2 + Wq[:, p] * b[i] * b[j]
    Qs = Q + np.transpose(Q, (0, 2, 1))  # pair weight for i<j is Q_ij + Q_ji
    off = np.abs(Qs - np.diag(np.ones(n)) * Qs).max() if n > 1 else 0.0
    diag_ok = off <= 1e-12 * max(1.0, np.abs(Qs).max())
    new_mode = "diag" if diag_ok else "full"
    npairs = FPoly2(new_mode).pairs(n)
    Wq2 = np.stack([Q[:, i, i] if i == j else Qs[:, i, j] for i, j in npairs], axis=1)
    return new_mode, np.hstack([L, Wq2]), c2


def fold(fm: FloatModel) -> FloatModel:
    """Simplify a float op chain without changing its result (in real arithmetic).

    Consecutive affine ops are merged, and an affine op in front of a quadratic block (``FPoly2`` followed by
    ``FAffine``) is absorbed into it when that does not enlarge the hardware.

    Args:
        fm: Float op chain from :func:`~qlearn.lower`.

    Returns:
        The folded ``FloatModel``.
    """
    out = []
    for op in fm.ops:
        if isinstance(op, FAffine) and out and isinstance(out[-1], FAffine):
            prev = out.pop()
            op = FAffine(op.W @ prev.W, op.W @ prev.b + op.b)
        elif isinstance(op, FAffine) and len(out) >= 2 and isinstance(out[-1], FPoly2) and isinstance(out[-2], FAffine):
            A, b = out[-2].W, out[-2].b
            mode, W2, c2 = _absorb_affine_into_quadratic(A, b, out[-1].mode, op.W, op.b)
            n_old = len(FPoly2(out[-1].mode).pairs(A.shape[0])) + A.shape[0] + A.size
            n_new = len(FPoly2(mode).pairs(A.shape[1]))
            if n_new <= n_old:
                out = out[:-2]
                out.append(FPoly2(mode))
                op = FAffine(W2, c2)
                # the new FPoly2 may now follow another affine: handled on the next fold() call
        out.append(op)
    res = FloatModel(out, fm.task, fm.labels, fm.n_in, dict(fm.meta))
    return fold(res) if len(out) < len(fm.ops) else res

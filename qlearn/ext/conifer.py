"""Boosted decision trees via conifer (https://github.com/thesps/conifer).

QAT for trees: the training inputs are quantized to the firmware input type before
fitting, so every learned threshold sits between two representable input values and
the branch decisions in firmware are exactly those of the trained model.  Only the
leaf scores are rounded (score_type); conifer's C++ backend emulates that bit-exactly.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
from sklearn.base import BaseEstimator, clone

from ..fixed import FixedType


def _tree_dict(tree, n_features, values):
    return {
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "value": list(map(float, values)),
        "children_left": tree.children_left.tolist(),
        "children_right": tree.children_right.tolist(),
        "weight": [[1 if f == i else 0 for i in range(n_features)] for f in tree.feature.tolist()],
    }


def ensemble_dict(est) -> dict:
    """conifer ensemble description for sklearn GradientBoosting* / RandomForest* / ExtraTrees*.

    Decision function convention (same as sklearn's decision_function where it exists):
    binary classifiers -> one score, class 1 iff score > 0; multiclass -> argmax;
    regressors -> the prediction.  Forests vote with class fractions; for binary
    forests the score is P(class 1) - 0.5."""
    name = type(est).__name__
    nf = est.n_features_in_
    d = {
        "max_depth": int(
            est.max_depth if est.max_depth is not None else max(e.tree_.max_depth for e in np.ravel(est.estimators_))
        ),
        "n_features": nf,
        "norm": 1,
        "library": "sklearn",
        "splitting_convention": "<=",
    }
    if name.startswith("GradientBoosting"):
        lr = est.learning_rate
        trees = [[_tree_dict(t.tree_, nf, t.tree_.value[:, 0, 0] * lr) for t in row] for row in est.estimators_]
        init = est._raw_predict_init(np.zeros((1, nf)))[0].tolist()
        k = len(est.estimators_[0])
        d.update(n_trees=len(trees), trees=trees, init_predict=init, n_classes=2 if k == 1 else k)
        return d
    if name.startswith(("RandomForest", "ExtraTrees")):
        n = len(est.estimators_)
        if hasattr(est, "classes_"):
            K = len(est.classes_)
            trees = []
            for e in est.estimators_:
                v = e.tree_.value[:, 0, :]
                v = v / v.sum(1, keepdims=True) / n
                if K == 2:
                    trees.append([_tree_dict(e.tree_, nf, v[:, 1])])
                else:
                    trees.append([_tree_dict(e.tree_, nf, v[:, c]) for c in range(K)])
            init = [-0.5] if K == 2 else [0.0] * K
            d.update(n_trees=n, trees=trees, init_predict=init, n_classes=2 if K == 2 else K)
            return d
        if est.n_outputs_ != 1:
            raise NotImplementedError("multi-output forests")
        trees = [[_tree_dict(e.tree_, nf, e.tree_.value[:, 0, 0] / n)] for e in est.estimators_]
        d.update(n_trees=n, trees=trees, init_predict=[0.0], n_classes=2)
        return d
    raise NotImplementedError(
        f"{name}: supported are GradientBoosting*, RandomForest*, ExtraTrees* (and xgboost models via conifer)"
    )


def env_check() -> dict:
    """Check that conifer can compile its bit-accurate C++ emulation."""
    import conifer

    base = os.path.dirname(conifer.__file__)
    ap = os.path.join(base, "external", "ap_types", "include", "ap_fixed.h")
    js = os.path.join(base, "external", "json", "include", "nlohmann", "json.hpp")
    res = {"ap_types": os.path.exists(ap) or bool(os.environ.get("XILINX_AP_INCLUDE")), "json": os.path.exists(js)}
    try:
        import pybind11  # noqa: F401

        res["pybind11"] = True
    except ImportError:
        res["pybind11"] = False
    res["ok"] = all(res.values())
    if not res["ok"]:
        res["hint"] = (
            "conifer's pip wheel lacks its git-submodule headers. Provide them, e.g.:\n"
            f"  mkdir -p {base}/external/json {base}/external/ap_types\n"
            f"  ln -s <dir containing nlohmann/json.hpp> {base}/external/json/include\n"
            f"  ln -s <Xilinx ap_types include dir, e.g. hls4ml/templates/vivado/ap_types> "
            f"{base}/external/ap_types/include\n  pip install pybind11"
        )
    return res


class ConiferModel(BaseEstimator):
    """sklearn tree ensemble with conifer firmware and fixed-point inputs, thresholds and scores.

    Args:
        estimator: Unfitted (or, with ``prefit=True``, fitted) ``GradientBoosting*``, ``RandomForest*``,
            ``ExtraTrees*`` or xgboost model.
        input_type: Firmware input type; thresholds use the same type.
        score_type: Leaf-score and accumulation type.
        quantize_training_inputs: Train on inputs quantized to ``input_type`` so that every threshold is exact
            in firmware (recommended).
        prefit: The estimator is already fitted.
        workdir: Folder for conifer's C++ emulation (default: a temporary folder).
    """

    def __init__(
        self,
        estimator=None,
        input_type="ap_fixed<16,6>",
        score_type="ap_fixed<18,8>",
        quantize_training_inputs: bool = True,
        prefit: bool = False,
        workdir: str | None = None,
    ):
        self.estimator = estimator
        self.input_type = input_type
        self.score_type = score_type
        self.quantize_training_inputs = quantize_training_inputs
        self.prefit = prefit
        self.workdir = workdir

    def _t(self):
        return FixedType.parse(self.input_type) if isinstance(self.input_type, str) else self.input_type

    def _qx(self, X):
        t = self._t()
        return t.to_float(t.quantize(np.asarray(X, dtype=np.float64), "RND", "SAT"))

    def precision(self) -> str:
        a, b = self._t(), FixedType.parse(self.score_type)
        i, f = max(a.integer, b.integer), max(a.frac, b.frac)
        return f"ap_fixed<{i + f},{i}>"

    def _converter(self, model):
        import conifer

        name = type(model).__name__
        if "XGB" in name or "Booster" in name:
            return conifer.converters.convert_from_xgboost
        return lambda m, cfg: conifer.converters.make_model(ensemble_dict(m), cfg)

    def _cfg(self, backend, out_dir):
        import conifer

        cfg = conifer.backends.get_backend(backend).auto_config()
        # one precision for inputs, thresholds and scores (union of input and score types), identical for
        # every backend so the C++ emulation is bit-exact with the VHDL / HLS firmware
        cfg["Precision"] = self.precision()
        cfg["OutputDir"] = out_dir
        cfg["ProjectName"] = "qlearn_bdt"
        return cfg

    def fit(self, X, y):
        if self.estimator is None:
            from sklearn.ensemble import GradientBoostingClassifier

            est = GradientBoostingClassifier()
        else:
            est = self.estimator
        Xq = self._qx(X) if self.quantize_training_inputs else np.asarray(X, dtype=np.float64)
        self.estimator_ = est if self.prefit else clone(est).fit(Xq, y)
        self.classes_ = getattr(self.estimator_, "classes_", None)
        self.emulator_ = None
        chk = env_check()
        if chk["ok"]:
            d = self.workdir or tempfile.mkdtemp(prefix="qlearn_conifer_")
            m = self._converter(self.estimator_)(self.estimator_, self._cfg("cpp", os.path.join(d, "cpp")))
            m.compile()
            self.emulator_ = m
        else:
            import warnings

            warnings.warn(
                "conifer C++ emulation unavailable; predict() uses the float model on quantized inputs "
                "(thresholds exact, leaf scores not rounded). " + chk.get("hint", ""),
                stacklevel=2,
            )
        return self

    def decision_function(self, X):
        Xq = self._qx(X)
        if self.emulator_ is not None:
            d = np.asarray(self.emulator_.decision_function(Xq))
        else:
            f = getattr(self.estimator_, "decision_function", None) or self.estimator_.predict
            d = np.asarray(f(Xq))
        return d

    def predict(self, X):
        d = np.asarray(self.decision_function(X))
        if self.classes_ is None:
            return d.reshape(len(d), -1)[:, 0] if d.ndim > 1 and d.shape[1] == 1 else d
        if d.ndim == 1 or d.shape[1] == 1:
            return self.classes_[(d.reshape(-1) > 0).astype(int)]
        return self.classes_[np.argmax(d, axis=1)]

    def score(self, X, y):
        p = self.predict(X)
        if self.classes_ is not None:
            return float(np.mean(p == y))
        from sklearn.metrics import r2_score

        return float(r2_score(y, p))

    def export(self, backend: str, out_dir: str, build: bool = False) -> dict:
        """backend: 'vhdl' | 'hls' (Xilinx HLS) | 'cpp' | 'fpu' — writes a conifer project."""
        be = {"hls": "xilinxhls"}.get(backend, backend)
        m = self._converter(self.estimator_)(self.estimator_, self._cfg(be, out_dir))
        m.write()
        if build:
            m.build()
        return {"project": out_dir}

    def cost(self):
        """Rough resource estimate: one comparator per internal node, adder tree per class."""
        from ..cost import Cost

        est = self.estimator_
        trees = []
        if hasattr(est, "estimators_"):
            for e in np.ravel(est.estimators_):
                trees.append(e.tree_ if hasattr(e, "tree_") else None)
        nodes = sum(int((t.children_left != -1).sum()) for t in trees if t is not None)
        tw = self._t().width
        sw = FixedType.parse(self.score_type).width
        n_trees = max(len(trees), 1)
        c = Cost()
        c.add("comparators", nodes * tw / 2, nodes, 0, 1)
        c.add(
            "leaf mux",
            sum(int((t.children_left == -1).sum()) for t in trees if t is not None) * sw / 4,
            n_trees * sw,
            0,
            1,
        )
        c.add("score adder tree", (n_trees - 1) * sw, n_trees * sw, 0, int(np.ceil(np.log2(n_trees))) + 1)
        return c

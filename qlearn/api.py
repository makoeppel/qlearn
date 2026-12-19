"""User-facing estimator: QModel wraps an sklearn estimator / pipeline."""

from __future__ import annotations

import json

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import train_test_split

from .cost import CostParams, estimate
from .ir import QGraph
from .lower import fold, lower
from .qat import QATConfig, qat_finetune
from .quantize import QConfig, quantize


class QModel(BaseEstimator):
    """Quantized, hardware-exportable version of an sklearn model.

    ``fit`` trains the float estimator (unless ``prefit``), lowers it to qlearn's IR, quantizes it on the
    training data and optionally fine-tunes it with QAT. After ``fit``, ``predict`` is bit-exact with the
    C, HLS and VHDL that ``export`` writes.

    Args:
        estimator: sklearn estimator or ``Pipeline``; already fitted if ``prefit=True``.
        config: Quantization settings (:class:`~qlearn.QConfig`). Defaults to ``QConfig()``.
        qat: ``None`` for post-training quantization only, ``True`` for QAT with default settings, or a
            :class:`~qlearn.QATConfig`.
        prefit: The estimator is already fitted; ``fit`` only quantizes (and fine-tunes).
        qat_val_fraction: Fraction of the training data held out to select the best QAT epoch.
        random_state: Seed for the QAT split and fine-tuning.

    Attributes:
        estimator_: The fitted float estimator.
        float_model_: The lowered and folded float op chain.
        graph_: The quantized :class:`~qlearn.QGraph` (bit-exact reference of the firmware).
        qat_report_: Scores before and after QAT, or ``None``.
        classes_: Class labels (classifiers only).

    Example:
        >>> qm = QModel(make_pipeline(StandardScaler(), GaussianNB()),
        ...             QConfig(input_type="ap_fixed<12,4>", weight_bits=4), qat=True).fit(X, y)
        >>> qm.export("vhdl", "fw/")
    """

    def __init__(
        self,
        estimator,
        config: QConfig | None = None,
        qat=None,
        prefit: bool = False,
        qat_val_fraction: float = 0.2,
        random_state: int = 0,
    ):
        self.estimator = estimator
        self.config = config
        self.qat = qat
        self.prefit = prefit
        self.qat_val_fraction = qat_val_fraction
        self.random_state = random_state

    # ------------------------------------------------------------------------------
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        cfg = self.config or QConfig()
        if self.prefit:
            self.estimator_ = self.estimator
        else:
            self.estimator_ = clone(self.estimator)
            self.estimator_.fit(X, y) if y is not None else self.estimator_.fit(X)
        self.float_model_ = fold(lower(self.estimator_, X.shape[1]))
        self.graph_ = quantize(self.float_model_, X, cfg)
        self.qat_report_ = None
        if self.qat:
            qcfg = self.qat if isinstance(self.qat, QATConfig) else QATConfig(seed=self.random_state)
            if y is None:
                raise ValueError("QAT needs targets y")
            if self.qat_val_fraction and len(X) >= 50:
                strat = y if self.graph_.task == "classify" else None
                try:
                    Xt, Xv, yt, yv = train_test_split(
                        X, y, test_size=self.qat_val_fraction, random_state=self.random_state, stratify=strat
                    )
                except ValueError:
                    Xt, Xv, yt, yv = train_test_split(
                        X, y, test_size=self.qat_val_fraction, random_state=self.random_state
                    )
            else:
                Xt, yt, Xv, yv = X, y, None, None
            self.qat_report_ = qat_finetune(self.graph_, Xt, yt, qcfg, Xv, yv)
        self.n_features_in_ = X.shape[1]
        if self.graph_.task == "classify":
            self.classes_ = self.graph_.labels
        return self

    @classmethod
    def from_fitted(cls, estimator, X_calib, y=None, config=None, qat=None, **kw):
        return cls(estimator, config, qat, prefit=True, **kw).fit(X_calib, y)

    # ------------------------------------------------------------------------------
    def predict(self, X):
        """Bit-exact prediction (identical to the generated firmware)."""
        return self.graph_.predict(np.asarray(X, dtype=np.float64))

    def predict_float(self, X):
        """Prediction of the underlying float sklearn model."""
        return self.estimator_.predict(X)

    def decision_codes(self, X):
        """Integer tensor entering the head (e.g. class scores / accumulator codes)."""
        return self.graph_.decision_codes(X)

    def score(self, X, y):
        p = self.predict(X)
        if self.graph_.task == "classify":
            return float(np.mean(p == np.asarray(y)))
        from sklearn.metrics import r2_score

        return float(r2_score(y, p))

    def quantize_input(self, X):
        return self.graph_.quantize_input(X)

    # ------------------------------------------------------------------------------
    def cost(self, params: CostParams | None = None):
        return estimate(self.graph_, params)

    def summary(self) -> str:
        s = [
            f"QModel[{self.float_model_.meta.get('estimator')}]  float ops: {self.float_model_.summary()}",
            self.graph_.summary(),
            f"estimated: {self.cost()}",
        ]
        if self.qat_report_:
            s.append(f"QAT: {self.qat_report_}")
        return "\n".join(s)

    def export(self, backend: str, out_dir: str, name: str = "qmodel", **kw) -> dict:
        """backend: 'c' (C99), 'hls' (Vitis/Vivado HLS C++), 'vhdl', or 'json' (the QGraph)."""
        if backend == "c":
            from .backends.cgen import write_c

            return write_c(self.graph_, out_dir, name)
        if backend == "hls":
            from .backends.cgen import write_hls

            return write_hls(self.graph_, out_dir, name, **kw)
        if backend == "vhdl":
            from .backends.vhdl import write_vhdl

            return write_vhdl(self.graph_, out_dir, name, **kw)
        if backend == "json":
            import os

            os.makedirs(out_dir, exist_ok=True)
            p = os.path.join(out_dir, f"{name}.qgraph.json")
            self.save(p)
            return {"graph": p}
        raise ValueError(f"unknown backend {backend!r}")

    def verify(self, X, backends=("c",), n: int = 200) -> dict:
        """Compile/simulate the generated code and compare with the emulator on X[:n]."""
        codes = self.graph_.quantize_input(np.asarray(X)[:n])
        ref = self.graph_.forward_codes(codes)
        res = {}
        for b in backends:
            if b in ("c", "hls"):
                from .backends.harness import run_generated

                out = run_generated(self.graph_, codes, b)
            elif b == "vhdl":
                from .backends.vhdl import run_ghdl

                out = run_ghdl(self.graph_, codes)
            else:
                raise ValueError(b)
            res[b] = bool(np.array_equal(out.reshape(ref.shape), ref))
        return res

    # ------------------------------------------------------------------------------
    def save(self, path):
        json.dump(self.graph_.to_dict(), open(path, "w"))

    @staticmethod
    def load_graph(path) -> QGraph:
        return QGraph.from_dict(json.load(open(path)))

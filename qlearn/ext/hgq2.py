"""HGQ2 (High Granularity Quantization, Keras 3) MLPs with hls4ml firmware.

HGQ2 trains per-weight / per-activation bit widths (EBOPs-regularized QAT) and its
Keras model is bit-exact with the hls4ml firmware, which ``verify`` checks.
The input is quantized to ``input_type`` before it enters the network, exactly
like qlearn's own models, so all qlearn candidates see the same firmware input.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
from sklearn.base import BaseEstimator

from ..fixed import FixedType

os.environ.setdefault("KERAS_BACKEND", "jax")


class _HGQ2Base(BaseEstimator):
    _task = None

    def __init__(
        self,
        hidden=(32, 16),
        input_type="ap_fixed<16,6>",
        beta0=1e-5,
        beta_final=None,
        epochs=100,
        batch_size=256,
        lr=3e-3,
        activation="relu",
        random_state=0,
        verbose=0,
        validation_split=0.1,
    ):
        self.hidden = hidden
        self.input_type = input_type
        self.beta0 = beta0
        self.beta_final = beta_final
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.activation = activation
        self.random_state = random_state
        self.verbose = verbose
        self.validation_split = validation_split

    def _t(self):
        return FixedType.parse(self.input_type) if isinstance(self.input_type, str) else self.input_type

    def _qx(self, X):
        t = self._t()
        return t.to_float(t.quantize(np.asarray(X, dtype=np.float64), "RND", "SAT")).astype("float32")

    def _build(self, n_in, n_out):
        import keras
        from hgq.config import LayerConfigScope, QuantizerConfigScope
        from hgq.layers import QDense

        keras.utils.set_random_seed(self.random_state)
        with (
            QuantizerConfigScope(place="all", default_q_type="kbi", overflow_mode="SAT_SYM"),
            QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP"),
            LayerConfigScope(enable_ebops=True, beta0=self.beta0),
        ):
            layers = [keras.Input((n_in,))]
            for h in self.hidden:
                layers.append(QDense(h, activation=self.activation))
            layers.append(QDense(n_out))
            return keras.Sequential(layers)

    def _fit_keras(self, Xq, Y, loss, metrics):
        import keras
        from hgq.utils import trace_minmax

        self.model_ = self._build(Xq.shape[1], Y.shape[1] if Y.ndim > 1 else self._n_out)
        self.model_.compile(keras.optimizers.Adam(self.lr), loss=loss, metrics=metrics)
        cbs = []
        if self.beta_final is not None:
            from hgq.utils.sugar import BetaScheduler, PieceWiseSchedule

            cbs.append(
                BetaScheduler(PieceWiseSchedule([(0, self.beta0, "log"), (self.epochs, self.beta_final, "constant")]))
            )
        self.model_.fit(
            Xq,
            Y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=self.verbose,
            validation_split=self.validation_split,
            callbacks=cbs,
        )
        self.ebops_ = int(trace_minmax(self.model_, Xq, batch_size=self.batch_size))
        return self

    def _raw(self, X):
        return np.asarray(self.model_.predict(self._qx(X), verbose=0, batch_size=4096))

    # ---- firmware ----------------------------------------------------------------
    def to_hls4ml(
        self,
        out_dir: str | None = None,
        backend: str = "Vitis",
        part: str = "xcvu9p-flgb2104-2L-e",
        clock_period: float = 5.0,
        io_type: str = "io_parallel",
        **kw,
    ):
        import hls4ml

        out_dir = out_dir or tempfile.mkdtemp(prefix="qlearn_hgq2_")
        return hls4ml.converters.convert_from_keras_model(
            self.model_,
            output_dir=out_dir,
            backend=backend,
            part=part,
            clock_period=clock_period,
            io_type=io_type,
            **kw,
        )

    def export(self, backend: str, out_dir: str, **kw) -> dict:
        """backend: 'hls' (hls4ml Vitis project; also 'Vivado', 'Vitis', 'oneAPI' ...)."""
        be = "Vitis" if backend in ("hls", "vitis") else backend
        hm = self.to_hls4ml(out_dir, backend=be, **kw)
        hm.write()
        return {"project": out_dir}

    def verify(self, X, n: int = 500) -> bool:
        """Compile the hls4ml C++ model and compare with the Keras model (bit-exact for HGQ2)."""
        hm = self.to_hls4ml()
        hm.compile()
        Xq = np.ascontiguousarray(self._qx(np.asarray(X)[:n]))
        a = np.asarray(hm.predict(Xq)).reshape(len(Xq), -1)
        b = self._raw(np.asarray(X)[:n]).reshape(len(Xq), -1)
        return bool(np.array_equal(a, b))

    def cost(self):
        """EBOPs from HGQ2 (≈ LUT-equivalent bit operations, the HGQ paper's resource proxy)."""
        from ..cost import Cost

        c = Cost()
        c.add("hgq2 (EBOPs as LUT proxy)", float(self.ebops_), 0, 0, len(self.hidden) + 2)
        return c


class HGQ2Classifier(_HGQ2Base):
    """HGQ2 multilayer-perceptron classifier with per-weight learned bit widths, exported through hls4ml.

    Args:
        hidden: Widths of the hidden layers.
        input_type: Firmware input type; inputs are quantized to it before entering the network.
        beta0: Initial EBOPs regularization strength.
        beta_final: If set, the strength is ramped log-linearly from ``beta0`` to this value over training.
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        activation: Hidden-layer activation.
        random_state: Random seed.
        verbose: Keras verbosity.
        validation_split: Fraction of the training data used for Keras validation.

    Attributes:
        model_: The trained HGQ2 Keras model.
        ebops_: EBOPs after ``trace_minmax`` (HGQ2's resource proxy).
    """

    _task = "classify"

    def fit(self, X, y):
        import keras

        self.classes_, yi = np.unique(y, return_inverse=True)
        self._n_out = 1 if len(self.classes_) == 2 else len(self.classes_)
        Xq = self._qx(X)
        if self._n_out == 1:
            loss = keras.losses.BinaryCrossentropy(from_logits=True)
            Y = yi.astype("float32")[:, None]
        else:
            loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            Y = yi
        self._fit_keras(Xq, Y, loss, ["accuracy"] if self._n_out > 1 else None)
        return self

    def predict(self, X):
        z = self._raw(X)
        if self._n_out == 1:
            return self.classes_[(z[:, 0] > 0).astype(int)]
        return self.classes_[np.argmax(z, axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


class HGQ2Regressor(_HGQ2Base):
    """HGQ2 multilayer-perceptron regressor with per-weight learned bit widths, exported through hls4ml.

    Args:
        hidden: Widths of the hidden layers.
        input_type: Firmware input type; inputs are quantized to it before entering the network.
        beta0: Initial EBOPs regularization strength.
        beta_final: If set, the strength is ramped log-linearly from ``beta0`` to this value over training.
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        activation: Hidden-layer activation.
        random_state: Random seed.
        verbose: Keras verbosity.
        validation_split: Fraction of the training data used for Keras validation.

    Attributes:
        model_: The trained HGQ2 Keras model.
        ebops_: EBOPs after ``trace_minmax`` (HGQ2's resource proxy).
    """

    _task = "regress"

    def fit(self, X, y):
        import keras

        y = np.asarray(y, dtype="float32")
        self._y1d = y.ndim == 1
        Y = y.reshape(len(y), -1)
        self._n_out = Y.shape[1]
        self._fit_keras(self._qx(X), Y, keras.losses.MeanSquaredError(), None)
        return self

    def predict(self, X):
        z = self._raw(X)
        return z[:, 0] if self._y1d else z

    def score(self, X, y):
        from sklearn.metrics import r2_score

        return float(r2_score(y, self.predict(X)))

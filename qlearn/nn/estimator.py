"""scikit-learn estimators for quantized networks built with qkeras-v3 or HGQ2.

Both flavors take the same architecture (:class:`~qlearn.nn.NetSpec`, a Keras model or a
template), quantize the input to the firmware ``input_type``, train with
quantization-aware training and export through hls4ml; both report the same EBOPs-based
cost (:mod:`qlearn.nn.cost`), so the search can rank them against each other and against
qlearn's native models.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
from sklearn.base import BaseEstimator

from ..fixed import FixedType
from .spec import NetSpec, cnn, from_keras, mlp

os.environ.setdefault("KERAS_BACKEND", "jax")

FLAVORS = ("qkeras", "hgq2")
DEFAULT_QUANT = dict(weight_bits=6, weight_integer=0, act_bits=8, act_integer=3)


def resolve_spec(spec, input_shape, n_out: int) -> NetSpec:
    """The architecture to build: a NetSpec, a Keras model (read with ``from_keras``) or ``None`` (a template:
    an MLP for feature vectors, a small CNN for 1D / 2D inputs with channels)."""
    if spec is None:
        s = mlp((32,), n_out, tuple(input_shape)) if len(input_shape) == 1 else cnn(tuple(input_shape), n_out=n_out)
    elif isinstance(spec, NetSpec):
        s = spec
    elif hasattr(spec, "layers") and hasattr(spec, "input_shape"):
        s = from_keras(spec)
    else:
        raise TypeError(f"spec must be a NetSpec, a Keras model or None, not {type(spec).__name__}")
    if s.input_shape is not None and tuple(s.input_shape) != tuple(input_shape):
        raise ValueError(f"the network expects inputs of shape {s.input_shape}, the data has {tuple(input_shape)}")
    s = s.with_output(n_out)
    s.input_shape = tuple(input_shape)
    return s


class _QNetBase(BaseEstimator):
    _task: str = ""

    def __init__(
        self,
        flavor: str = "qkeras",
        spec=None,
        input_type="ap_fixed<16,6>",
        width=1.0,
        quant=None,
        bias_bits: int = 12,
        beta0: float = 1e-5,
        beta_final: float | None = None,
        weight_bits0: int = 6,
        act_frac0: int = 4,
        epochs: int = 60,
        batch_size: int = 256,
        lr: float = 3e-3,
        patience: int | None = None,
        validation_split: float = 0.0,
        random_state: int = 0,
        verbose: int = 0,
    ):
        self.flavor = flavor
        self.spec = spec
        self.input_type = input_type
        self.width = width
        self.quant = quant
        self.bias_bits = bias_bits
        self.beta0 = beta0
        self.beta_final = beta_final
        self.weight_bits0 = weight_bits0
        self.act_frac0 = act_frac0
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.validation_split = validation_split
        self.random_state = random_state
        self.verbose = verbose

    # ---- helpers ---------------------------------------------------------------------
    def _t(self) -> FixedType:
        return FixedType.parse(self.input_type) if isinstance(self.input_type, str) else self.input_type

    def _qx(self, X):
        t = self._t()
        return t.to_float(t.quantize(np.asarray(X, dtype=np.float64), "RND", "SAT")).astype("float32")

    def _quant_list(self, n_weighted):
        q = self.quant if self.quant is not None else DEFAULT_QUANT
        if isinstance(q, dict):
            return [{**DEFAULT_QUANT, **q} for _ in range(n_weighted)]
        q = list(q)
        if len(q) != n_weighted:
            raise ValueError(f"quant has {len(q)} entries for {n_weighted} weighted layers")
        return [{**DEFAULT_QUANT, **d} for d in q]

    def _build(self, input_shape, n_out):
        from .build import build_hgq2, build_qkeras

        if self.flavor not in FLAVORS:
            raise ValueError(f"flavor must be one of {FLAVORS}, not {self.flavor!r}")
        spec = resolve_spec(self.spec, input_shape, n_out)
        if self.width is not None and spec.hidden:
            spec = spec.scaled(self.width)
        self.spec_ = spec
        if self.flavor == "qkeras":
            from ..ext.qkeras_v3 import _check

            _check()
            self.quant_ = self._quant_list(len(spec.weighted))
            return build_qkeras(spec, input_shape, self.quant_, bias_bits=self.bias_bits, seed=self.random_state)
        return build_hgq2(
            spec,
            input_shape,
            beta0=self.beta0,
            weight_bits0=self.weight_bits0,
            act_frac0=self.act_frac0,
            seed=self.random_state,
        )

    def _fit_keras(self, Xq, Y, n_out, loss):
        import keras

        self.model_ = self._build(Xq.shape[1:], n_out)
        self.model_.compile(keras.optimizers.Adam(self.lr), loss=loss)
        cbs = []
        if self.flavor == "hgq2" and self.beta_final is not None:
            from hgq.utils.sugar import BetaScheduler, PieceWiseSchedule

            cbs.append(
                BetaScheduler(PieceWiseSchedule([(0, self.beta0, "log"), (self.epochs, self.beta_final, "constant")]))
            )
        if self.patience:
            mon = "val_loss" if self.validation_split else "loss"
            cbs.append(keras.callbacks.EarlyStopping(mon, patience=self.patience, restore_best_weights=True))
        self.model_.fit(
            Xq,
            Y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=self.verbose,
            validation_split=self.validation_split,
            callbacks=cbs,
        )
        self.graph_ = None
        if self.flavor == "hgq2":
            from hgq.utils import trace_minmax

            self.ebops_ = int(trace_minmax(self.model_, Xq, batch_size=self.batch_size, verbose=0))
        elif Xq.ndim == 2:
            # dense-only qkeras networks also lower to qlearn's integer graph: bit-exact predictions here
            # and qlearn's own C / HLS / VHDL generators
            from ..ext.qkeras_v3 import qgraph_from_qkeras

            try:
                labels = getattr(self, "classes_", None)
                self.graph_ = qgraph_from_qkeras(self.model_, self._t(), self._task, labels)
            except (NotImplementedError, ValueError, KeyError, AttributeError, TypeError):
                self.graph_ = None
        return self

    def _raw(self, X):
        return np.asarray(self.model_.predict(self._qx(X), verbose=0, batch_size=4096), dtype=np.float64)

    # ---- resources ---------------------------------------------------------------------
    def cost(self, params=None):
        """EBOPs-based resource estimate (:mod:`qlearn.nn.cost`), the same model for both flavors."""
        from .cost import hgq2_layer_bits, net_cost, qkeras_layer_bits

        rows = hgq2_layer_bits(self.model_) if self.flavor == "hgq2" else qkeras_layer_bits(self.model_, self._t())
        return net_cost(rows)

    def summary(self) -> str:
        return f"{self.flavor} {self.spec_.describe()}"

    # ---- firmware ----------------------------------------------------------------------
    def to_hls4ml(self, output_dir=None, backend="Vitis", io_type="io_parallel", **kw):
        """hls4ml model of the trained network (kw: part, clock_period, reuse_factor, strategy, ...).

        ``io_parallel`` is what the cost model assumes, and the only I/O type for HGQ2 networks."""
        if self.flavor == "qkeras":
            from ..ext.qkeras_v3 import qkeras_to_hls4ml

            return qkeras_to_hls4ml(self.model_, self._t(), output_dir, backend=backend, io_type=io_type, **kw)
        import hls4ml

        out = output_dir or tempfile.mkdtemp(prefix="qlearn_hgq2_")
        return hls4ml.converters.convert_from_keras_model(
            self.model_, output_dir=out, backend=backend, io_type=io_type, **kw
        )

    def verify(self, X, n: int = 200, **kw) -> bool:
        """Compile the hls4ml C++ model and check it is bit-exact with the Keras model on ``n`` samples."""
        hm = self.to_hls4ml(**kw)
        hm.compile()
        Xs = np.asarray(X)[:n]
        Xq = np.ascontiguousarray(self._qx(Xs))
        a = np.asarray(hm.predict(Xq), dtype=np.float64).reshape(len(Xq), -1)
        b = self._raw(Xs).reshape(len(Xq), -1)
        return bool(np.array_equal(a, b))

    def export(self, backend: str, out_dir: str, name: str = "qmodel", **kw) -> dict:
        """Write firmware.

        Args:
            backend: ``"hls4ml"`` (an hls4ml project; kw go to :meth:`to_hls4ml`), or ``"c"``, ``"hls"``, ``"vhdl"``
                (qlearn's generators; only for dense qkeras-v3 networks, which lower to qlearn's graph).
            out_dir: Output directory.
            name: Top-level name for qlearn's generators.
        """
        if backend == "hls4ml":
            hm = self.to_hls4ml(out_dir, **kw)
            hm.write()
            return {"project": out_dir}
        if self.graph_ is None:
            raise ValueError(
                f"backend {backend!r} needs a dense qkeras-v3 network; use export('hls4ml', ...) for this one"
            )
        from ..backends.cgen import write_c, write_hls
        from ..backends.vhdl import write_vhdl

        return {"c": write_c, "hls": write_hls, "vhdl": write_vhdl}[backend](self.graph_, out_dir, name, **kw)


class QNetClassifier(_QNetBase):
    """Quantized neural-network classifier built with qkeras-v3 or HGQ2.

    Args:
        flavor: ``"qkeras"`` (per-layer bit widths set by ``quant``) or ``"hgq2"`` (bit widths learned per
            weight; ``beta0`` sets the resource pressure).
        spec: The architecture: a :class:`~qlearn.nn.NetSpec`, a Keras model (float, qkeras-v3 or HGQ2; only
            its layers are used) or ``None`` for a template (MLP for feature vectors, small CNN for 1D / 2D
            inputs). The output layer's width is set from the data.
        input_type: Firmware input type; inputs are quantized to it before entering the network.
        width: Multiplier for the widths (units / filters) of the hidden weighted layers; a scalar or one per
            hidden layer.
        quant: qkeras-v3 quantization: a dict (all layers) or one dict per weighted layer with
            ``weight_bits``, ``weight_integer``, ``act_bits``, ``act_integer``.
        bias_bits: qkeras-v3 bias width.
        beta0: HGQ2 EBOPs regularization strength.
        beta_final: If set, HGQ2's strength is ramped log-linearly from ``beta0`` to this value.
        weight_bits0: HGQ2 starting weight bit width.
        act_frac0: HGQ2 starting fractional bits of the activations.
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        patience: Early-stopping patience in epochs (``None``: train all epochs).
        validation_split: Fraction of the training data Keras holds out (monitored by early stopping).
        random_state: Random seed.
        verbose: Keras verbosity.

    Attributes:
        model_: The trained Keras model.
        spec_: The architecture as built (output width and width scaling applied).
        graph_: qlearn's integer graph for dense qkeras-v3 networks (bit-exact predictions, C / HLS / VHDL
            export), else ``None``.
        ebops_: HGQ2's own EBOPs count (``hgq2`` only).

    Example:
        >>> net = QNetClassifier("hgq2", spec=my_keras_model, beta0=1e-6).fit(X, y)  # doctest: +SKIP
        >>> net.cost(), net.export("hls4ml", "prj/")  # doctest: +SKIP
    """

    _task = "classify"

    def fit(self, X, y):
        import keras

        self.classes_, yi = np.unique(y, return_inverse=True)
        n_out = 1 if len(self.classes_) == 2 else len(self.classes_)
        if n_out == 1:
            loss, Y = keras.losses.BinaryCrossentropy(from_logits=True), yi.astype("float32")[:, None]
        else:
            loss, Y = keras.losses.SparseCategoricalCrossentropy(from_logits=True), yi
        return self._fit_keras(self._qx(X), Y, n_out, loss)

    def decision_function(self, X):
        z = self._raw(X)
        return z[:, 0] if z.shape[1] == 1 else z

    def predict(self, X):
        """Predicted labels; bit-exact with the firmware (qlearn's graph for dense qkeras-v3 networks, the Keras
        model otherwise, which hls4ml reproduces exactly, see :meth:`verify`)."""
        if self.graph_ is not None:
            return self.graph_.predict(X)
        z = self._raw(X)
        return self.classes_[(z[:, 0] > 0).astype(int)] if z.shape[1] == 1 else self.classes_[np.argmax(z, 1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


class QNetRegressor(_QNetBase):
    """Quantized neural-network regressor built with qkeras-v3 or HGQ2; see :class:`QNetClassifier` for the
    arguments. ``score`` is R²."""

    _task = "regress"

    def fit(self, X, y):
        import keras

        y = np.asarray(y, dtype="float32")
        self._y1d = y.ndim == 1
        Y = y.reshape(len(y), -1)
        return self._fit_keras(self._qx(X), Y, Y.shape[1], keras.losses.MeanSquaredError())

    def predict(self, X):
        if self.graph_ is not None:
            z = np.asarray(self.graph_.predict(X), dtype=np.float64)
            return z.reshape(len(z), -1)[:, 0] if self._y1d else z
        z = self._raw(X)
        return z[:, 0] if self._y1d else z

    def score(self, X, y):
        from sklearn.metrics import r2_score

        return float(r2_score(y, self.predict(X)))

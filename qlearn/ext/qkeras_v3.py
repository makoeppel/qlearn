"""QKeras for Keras 3 (pip install qkeras-v3) -> qlearn IR.

hls4ml (<= 1.3) has no converter for qkeras-v3 layers, so this adapter lowers a
trained qkeras-v3 MLP (QDense / QActivation / Dense-free) into a qlearn QGraph:
the quantized weights become a QAffine, each activation quantizer a requantization
whose rounding / overflow mode is detected by probing the quantizer itself.  The
result uses qlearn's C / HLS / VHDL backends and is checked against
``model.predict`` on the quantized inputs.

Supported layers: InputLayer, QDense (kernel/bias quantizers quantized_bits with a
power-of-two grid, i.e. alpha=1 or None; activation = linear or a quantizer),
QActivation(quantized_relu | quantized_bits), keras Activation('relu'|'linear').
"""
from __future__ import annotations

import os
import numpy as np
from sklearn.base import BaseEstimator

from ..fixed import FixedType, requant, type_for_value_range
from ..ir import QAffine, QRequant, QReLU, QArgMax, QThreshold, QOutput, QGraph

os.environ.setdefault("KERAS_BACKEND", "jax")


def _check():
    from . import qkeras_flavor
    fl = qkeras_flavor()
    if fl != "qkeras-v3":
        raise ImportError(f"qkeras-v3 not usable (found: {fl}). hgq2 installs its own 'qkeras' shim that replaces "
                          "qkeras-v3; use a separate environment with `pip install qkeras-v3` and without hgq2.")


def _np(t):
    import keras
    return np.asarray(keras.ops.convert_to_numpy(t), dtype=np.float64)


def _grid_type(vals, max_frac=40):
    """Smallest-frac signed FixedType on whose grid all values lie exactly."""
    v = np.asarray(vals, dtype=np.float64).ravel()
    for f in range(-8, max_frac):
        c = v * 2.0 ** f
        if np.all(c == np.round(c)):
            c = c.astype(np.int64)
            from ..fixed import type_for_code_range
            t = type_for_code_range(int(min(c.min(), 0)), int(max(c.max(), 0)), f)
            return FixedType(t.width + (0 if t.signed else 1), f, True)
    raise ValueError("weights are not on a power-of-two grid (use alpha=1 or alpha=None quantizers)")


def _quantizer_type(q):
    name = type(q).__name__
    if name == "quantized_relu":
        if getattr(q, "use_sigmoid", 0) or getattr(q, "negative_slope", 0):
            raise NotImplementedError("quantized_relu with use_sigmoid / negative_slope")
        return FixedType(int(q.bits), int(q.bits) - int(q.integer), False), True
    if name == "quantized_bits":
        if q.alpha not in (None, 1, 1.0):
            raise NotImplementedError("activation quantized_bits needs alpha=1 or None")
        if q.keep_negative:
            return FixedType(int(q.bits), int(q.bits) - 1 - int(q.integer), True), False
        return FixedType(int(q.bits), int(q.bits) - int(q.integer), False), False
    raise NotImplementedError(f"activation quantizer {name}")


def _probe(q, t: FixedType, relu: bool):
    """Find (rounding, overflow) such that our requant equals the qkeras quantizer."""
    f_in = t.frac + 3                        # probe on a grid 8x finer than the output LSB
    span = max(abs(t.min_value), abs(t.max_value)) * 1.5 + t.lsb * 4
    n = int(min(2 * span * 2 ** f_in, 200000))
    codes = np.unique(np.round(np.linspace(-span, span, n) * 2 ** f_in)).astype(np.int64)
    x = codes * 2.0 ** -f_in
    ref = _np(q(np.asarray(x, dtype="float32")))
    for rnd in ("RND_CONV", "RND", "TRN"):
        for ovf in ("SAT", "WRAP"):
            c = np.maximum(codes, 0) if relu else codes
            got = t.to_float(requant(c, f_in, t, rnd, ovf))
            if np.allclose(got, ref, atol=0, rtol=0):
                return rnd, ovf
    raise NotImplementedError(f"could not match quantizer {q} with any rounding/overflow mode")


def qgraph_from_qkeras(model, input_type, task="classify", labels=None, n_out_binary_threshold=True) -> QGraph:
    """Lower a trained qkeras-v3 Sequential MLP to a QGraph (bit-exact on quantized inputs)."""
    _check()
    import keras
    t_in = FixedType.parse(input_type) if isinstance(input_type, str) else input_type
    ops, t, n = [], t_in, model.input_shape[-1]
    layers = [l for l in model.layers if type(l).__name__ != "InputLayer"]
    for li, L in enumerate(layers):
        name = type(L).__name__
        if name == "QDense":
            kq, bq = L.kernel_quantizer_internal, L.bias_quantizer_internal
            Wf = _np(kq(L.kernel)) if kq is not None else _np(L.kernel)
            bf = (_np(bq(L.bias)) if bq is not None else _np(L.bias)) if L.use_bias else np.zeros(Wf.shape[1])
            wt = _grid_type(Wf)
            bt = _grid_type(bf) if np.any(bf) else FixedType(1, 0, True)
            # make the accumulator fine enough to hold the bias exactly
            extra = max(0, bt.frac - (t.frac + wt.frac))
            wt = FixedType(wt.width + extra, wt.frac + extra, True)
            Wc = wt.quantize(Wf.T, "RND", "SAT")
            acc_frac = t.frac + wt.frac
            bc = np.round(bf * 2.0 ** acc_frac).astype(np.int64)
            aff = QAffine(Wc, wt, bc, t)
            ops.append(aff)
            t, n = aff.out_type, Wc.shape[0]
            act = L.activation
            if not (callable(act) and getattr(act, "__name__", "") == "linear"):
                if getattr(act, "__name__", "") == "relu":
                    ops.append(QReLU(t, n))
                    t = ops[-1].out_type
                else:
                    ot, relu = _quantizer_type(act)
                    rnd, ovf = _probe(act, ot, relu)
                    aff.out_type, aff.rounding, aff.overflow = ot, rnd, ovf
                    if relu and ot.signed is False:
                        pass   # SAT to an unsigned type clips negatives to 0, identical to relu+quantize
                    t = ot
        elif name == "QActivation":
            q = L.activation
            ot, relu = _quantizer_type(q)
            rnd, ovf = _probe(q, ot, relu)
            ops.append(QRequant(t, ot, n, rnd, ovf, relu=relu))
            t = ot
        elif name == "Activation":
            a = getattr(L.activation, "__name__", "")
            if a == "relu":
                ops.append(QReLU(t, n))
                t = ops[-1].out_type
            elif a != "linear":
                raise NotImplementedError(f"Activation {a}")
        elif name in ("Dropout",):
            continue
        else:
            raise NotImplementedError(f"layer {name} not supported")
    if task == "classify":
        head = QThreshold(t) if n == 1 else QArgMax(t, n)
    else:
        head = QOutput(t, n)
    ops.append(head)
    return QGraph(t_in, model.input_shape[-1], ops, task, None if labels is None else np.asarray(labels))


class QKerasClassifier(BaseEstimator):
    """qkeras-v3 MLP trained with QAT, exported through qlearn's own backends."""

    def __init__(self, hidden=(32,), input_type="ap_fixed<16,6>", weight_bits=6, bias_bits=10, act_bits=8,
                 act_integer=3, epochs=100, batch_size=256, lr=3e-3, random_state=0, verbose=0):
        self.hidden = hidden
        self.input_type = input_type
        self.weight_bits = weight_bits
        self.bias_bits = bias_bits
        self.act_bits = act_bits
        self.act_integer = act_integer
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.verbose = verbose

    _task = "classify"

    def _t(self):
        return FixedType.parse(self.input_type) if isinstance(self.input_type, str) else self.input_type

    def _qx(self, X):
        t = self._t()
        return t.to_float(t.quantize(np.asarray(X, dtype=np.float64), "RND", "SAT")).astype("float32")

    def _build(self, n_in, n_out):
        _check()
        import keras
        from qkeras import QDense, QActivation, quantized_bits, quantized_relu
        keras.utils.set_random_seed(self.random_state)
        kq = lambda: quantized_bits(self.weight_bits, 0, alpha=1)
        bq = lambda: quantized_bits(self.bias_bits, 4, alpha=1)
        layers = [keras.Input((n_in,))]
        for h in self.hidden:
            layers += [QDense(h, kernel_quantizer=kq(), bias_quantizer=bq()),
                       QActivation(quantized_relu(self.act_bits, self.act_integer))]
        layers.append(QDense(n_out, kernel_quantizer=kq(), bias_quantizer=bq()))
        return keras.Sequential(layers)

    def fit(self, X, y):
        import keras
        self.classes_, yi = np.unique(y, return_inverse=True)
        n_out = 1 if len(self.classes_) == 2 else len(self.classes_)
        self.model_ = self._build(np.shape(X)[1], n_out)
        if n_out == 1:
            loss, Y = keras.losses.BinaryCrossentropy(from_logits=True), yi.astype("float32")[:, None]
        else:
            loss, Y = keras.losses.SparseCategoricalCrossentropy(from_logits=True), yi
        self.model_.compile(keras.optimizers.Adam(self.lr), loss=loss)
        self.model_.fit(self._qx(X), Y, epochs=self.epochs, batch_size=self.batch_size, verbose=self.verbose)
        self.graph_ = qgraph_from_qkeras(self.model_, self._t(), "classify", self.classes_)
        return self

    def predict(self, X):
        """Bit-exact (qlearn emulator of the exported firmware)."""
        return self.graph_.predict(X)

    def predict_keras(self, X):
        z = np.asarray(self.model_.predict(self._qx(X), verbose=0))
        return self.classes_[(z[:, 0] > 0).astype(int)] if z.shape[1] == 1 else self.classes_[np.argmax(z, 1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def check_against_keras(self, X) -> float:
        """Fraction of samples where qlearn's integer graph and the Keras model agree."""
        return float(np.mean(self.predict(X) == self.predict_keras(X)))

    def cost(self):
        from ..cost import estimate
        return estimate(self.graph_)

    def export(self, backend, out_dir, name="qmodel", **kw):
        from ..backends.cgen import write_c, write_hls
        from ..backends.vhdl import write_vhdl
        return {"c": write_c, "hls": write_hls, "vhdl": write_vhdl}[backend](self.graph_, out_dir, name, **kw)

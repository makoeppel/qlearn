"""QKeras for Keras 3 (pip install qkeras-v3) -> qlearn IR.

Two firmware paths:

* **qlearn IR** (always available): the trained qkeras-v3 MLP is lowered into a qlearn QGraph:
  the quantized weights become a QAffine, each activation quantizer a requantization
  whose rounding / overflow mode is detected by probing the quantizer itself.  The
  result uses qlearn's C / HLS / VHDL backends and is checked against
  ``model.predict`` on the quantized inputs.
* **hls4ml** (hls4ml >= 1.4 / main, which has a qkeras-v3 converter): ``to_hls4ml``,
  ``export('hls4ml', ...)``, ``verify_hls4ml`` and the analytic hls4ml resource
  estimators (``hls4ml_estimate``: DSP, BRAM, FF, parameters per layer), which
  ``cost()`` uses by default when available.  Any Keras backend works with an hls4ml
  whose QKeras quantizer wrappers are backend-agnostic; older hls4ml versions call
  ``.numpy()`` on quantizer outputs and need ``KERAS_BACKEND=tensorflow``
  (``hls4ml_backend_ok`` tells which case applies).

Supported layers: InputLayer, QDense (kernel/bias quantizers quantized_bits with a
power-of-two grid, i.e. alpha=1 or None; activation = linear or a quantizer),
QActivation(quantized_relu | quantized_bits), keras Activation('relu'|'linear').
"""

from __future__ import annotations

import math
import os

import numpy as np
from sklearn.base import BaseEstimator

from ..fixed import FixedType, requant
from ..ir import QAffine, QArgMax, QGraph, QOutput, QReLU, QRequant, QThreshold

# qkeras-v3 >= 1.3.1 no longer depends on TensorFlow; JAX is the default backend here
os.environ.setdefault("KERAS_BACKEND", "jax")


def _check():
    from . import qkeras_flavor

    fl = qkeras_flavor()
    if fl != "qkeras-v3":
        raise ImportError(
            f"qkeras-v3 not usable (found: {fl}). hgq2 installs its own 'qkeras' shim that replaces "
            "qkeras-v3; use a separate environment with `pip install qkeras-v3` and without hgq2."
        )


def _np(t):
    import keras

    return np.asarray(keras.ops.convert_to_numpy(t), dtype=np.float64)


def _grid_type(vals, max_frac=40):
    """Smallest-frac signed FixedType on whose grid all values lie exactly."""
    v = np.asarray(vals, dtype=np.float64).ravel()
    for f in range(-8, max_frac):
        c = v * 2.0**f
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
    f_in = t.frac + 3  # probe on a grid 8x finer than the output LSB
    span = max(abs(t.min_value), abs(t.max_value)) * 1.5 + t.lsb * 4
    n = int(min(2 * span * 2**f_in, 200000))
    codes = np.unique(np.round(np.linspace(-span, span, n) * 2**f_in)).astype(np.int64)
    x = codes * 2.0**-f_in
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
    t_in = FixedType.parse(input_type) if isinstance(input_type, str) else input_type
    ops, t, n = [], t_in, model.input_shape[-1]
    layers = [l for l in model.layers if type(l).__name__ != "InputLayer"]
    for L in layers:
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
            bc = np.round(bf * 2.0**acc_frac).astype(np.int64)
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
                        pass  # SAT to an unsigned type clips negatives to 0, identical to relu+quantize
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


# =====================================================================================
# hls4ml path (conversion, verification, analytic resource estimation)
# =====================================================================================


def hls4ml_supports_qkeras_v3() -> bool:
    """True if the installed hls4ml has the Keras-3 QKeras converter (hls4ml main / >= 1.4)."""
    import importlib.util

    try:
        return importlib.util.find_spec("hls4ml.converters.keras_v3.qkeras") is not None
    except (ImportError, ValueError):
        return False


_BACKEND_OK = {}


def hls4ml_backend_ok() -> bool:
    """True if hls4ml can evaluate QKeras quantizers on the active Keras backend.

    Tested directly: older hls4ml calls ``.numpy()`` on quantizer outputs, which only TensorFlow tensors have."""
    import keras

    be = keras.backend.backend()
    if be not in _BACKEND_OK:
        try:
            from hls4ml.model.quantizers import QKerasQuantizer

            q = QKerasQuantizer(
                {"class_name": "quantized_bits", "config": {"bits": 4, "integer": 0, "keep_negative": True, "alpha": 1}}
            )
            out = np.asarray(q(np.array([0.1, -0.3, 0.7], dtype="float32")))
            _BACKEND_OK[be] = out.shape == (3,)
        except Exception:
            _BACKEND_OK[be] = False
    return _BACKEND_OK[be]


def _require_hls4ml():
    _check()
    if not hls4ml_supports_qkeras_v3():
        raise ImportError(
            "this hls4ml has no qkeras-v3 converter; install hls4ml from main "
            "(pip install git+https://github.com/fastmachinelearning/hls4ml.git)"
        )
    if not hls4ml_backend_ok():
        import keras

        raise RuntimeError(
            f"this hls4ml cannot evaluate QKeras quantizers on the {keras.backend.backend()} backend "
            "(it calls .numpy() on their outputs); use an hls4ml with backend-agnostic quantizer "
            "wrappers, or set KERAS_BACKEND=tensorflow before importing keras"
        )


def hls4ml_config(
    model, input_type, backend="Vitis", default_precision="fixed<32,16>", reuse_factor=1, strategy="Latency"
):
    """hls4ml config for a qkeras-v3 model: weights/activations from the quantizers, the input pinned to the
    firmware ``input_type``, and wide 'auto' accumulators so hls4ml is bit-exact with Keras."""
    import hls4ml

    t_in = FixedType.parse(input_type) if isinstance(input_type, str) else input_type
    cfg = hls4ml.utils.config_from_keras_model(
        model,
        granularity="name",
        backend=backend,
        default_precision=default_precision,
        default_reuse_factor=reuse_factor,
    )
    cfg["Model"]["Strategy"] = strategy
    in_name = model.layers[0].name if type(model.layers[0]).__name__ == "InputLayer" else None
    names = [n for n in cfg.get("LayerName", {}) if n == in_name or "input" in n.lower()]
    sgn = "fixed" if t_in.signed else "ufixed"
    for n in names[:1]:
        cfg["LayerName"][n].setdefault("Precision", {})
        if isinstance(cfg["LayerName"][n]["Precision"], dict):
            cfg["LayerName"][n]["Precision"]["result"] = f"{sgn}<{t_in.width},{t_in.integer}>"
        else:
            cfg["LayerName"][n]["Precision"] = f"{sgn}<{t_in.width},{t_in.integer}>"
    return cfg


def qkeras_to_hls4ml(
    model,
    input_type,
    output_dir=None,
    backend="Vitis",
    part="xcvu9p-flgb2104-2L-e",
    clock_period=5.0,
    io_type="io_parallel",
    reuse_factor=1,
    strategy="Latency",
    hls_config=None,
    **kw,
):
    """Convert a trained qkeras-v3 model with hls4ml's Keras-3 QKeras converter."""
    _require_hls4ml()
    import tempfile

    import hls4ml

    cfg = hls_config or hls4ml_config(model, input_type, backend, reuse_factor=reuse_factor, strategy=strategy)
    out = output_dir or tempfile.mkdtemp(prefix="qlearn_qkeras_hls4ml_")
    return hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=out,
        backend=backend,
        part=part,
        clock_period=clock_period,
        io_type=io_type,
        **kw,
    )


def _formula_estimates(weight_shape, output_shape, wbits, obits, io_type, strategy, rf):
    """hls4ml's Vivado objective estimators (hls4ml.optimization.dsp_aware_pruning, VivadoDSPEstimator,
    VivadoMultiObjectiveEstimator, VivadoFFEstimator, ParameterEstimator), re-implemented one to one.

    That hls4ml package imports TensorFlow at module level, so it cannot be used in a TensorFlow-free
    environment; tests check that these formulas give the same numbers as hls4ml where both run."""
    n_w = int(np.prod(weight_shape))
    n_out = int(np.prod(output_shape))
    lat = strategy.lower() == "latency"
    dsp = 0 if wbits < 9 else n_w // rf
    mults = n_w // rf
    bram = 0 if (lat or rf == 1) else int(math.ceil(n_w * wbits / (rf * 36)))
    if io_type == "io_stream":
        ff = n_w * wbits if lat else 0
    else:
        ff = n_out * obits + (n_w * wbits if lat else 0)
    return dsp, mults, bram, ff, n_w


def hls4ml_estimate(
    model, input_type, hls_model=None, io_type="io_parallel", strategy="Latency", reuse_factor=1
) -> dict:
    """hls4ml's analytic resource estimate (the dsp_aware_pruning objective estimators) for a qkeras-v3 model.

    The estimators read precisions from an hls4ml config; 'auto' there would fall back to the default
    precision, so the per-layer weight / result types are taken from the *converted* hls4ml model.
    hls4ml's estimator package needs TensorFlow; without it the same formulas are evaluated here
    (``_formula_estimates``) and ``result['estimator']`` says which was used.

    Returns {'layers': {name: {...}}, 'dsps', 'brams', 'ffs', 'params', 'mults', 'nonzero_weights', 'estimator'}:
    DSP  - VivadoDSPEstimator (weights narrower than 9 bits map to LUTs -> 0 DSP)
    BRAM - VivadoMultiObjectiveEstimator (weights in BRAM only for Resource strategy, RF > 1)
    FF   - VivadoFFEstimator
    mults- multiplications per inference / reuse factor (VivadoMultiObjectiveEstimator's DSP term)
    """
    _require_hls4ml()
    hm = hls_model or qkeras_to_hls4ml(model, input_type, io_type=io_type, strategy=strategy, reuse_factor=reuse_factor)
    layer_prec = {}
    for l in hm.get_layers():
        w = l.weights.get("weight") if hasattr(l, "weights") else None
        if w is None:
            continue
        layer_prec[l.name] = (w.type.precision, l.get_output_variable().type.precision)

    try:
        from hls4ml.optimization.dsp_aware_pruning.attributes import get_attributes_from_keras_model_and_hls4ml_config
        from hls4ml.optimization.dsp_aware_pruning.objectives import ParameterEstimator
        from hls4ml.optimization.dsp_aware_pruning.objectives.vivado_objectives import (
            VivadoDSPEstimator,
            VivadoFFEstimator,
            VivadoMultiObjectiveEstimator,
        )

        use_hls4ml = True
    except ImportError:  # hls4ml's estimator package imports tensorflow
        use_hls4ml = False

    per_layer = {}
    if use_hls4ml:
        cfg = {
            "IOType": io_type,
            "Model": {"ReuseFactor": reuse_factor, "Strategy": strategy, "Precision": "fixed<32,16>"},
            "LayerName": {
                n: {
                    "Precision": {"weight": str(p[0]), "result": str(p[1])},
                    "ReuseFactor": reuse_factor,
                    "Strategy": strategy,
                }
                for n, p in layer_prec.items()
            },
        }
        for name, a in get_attributes_from_keras_model_and_hls4ml_config(model, cfg).items():
            if "hls4ml_attributes" not in a.args:
                continue
            h = a.args["hls4ml_attributes"]
            mo = VivadoMultiObjectiveEstimator.layer_resources(a)
            per_layer[name] = dict(
                weight_precision=str(h.weight_precision),
                result_precision=str(h.output_precision),
                strategy=h.strategy,
                reuse_factor=int(h.reuse_factor),
                dsps=int(VivadoDSPEstimator.layer_resources(a)[0]),
                mults=int(mo[0]),
                brams=int(mo[1]),
                ffs=int(VivadoFFEstimator.layer_resources(a)[0]),
                params=int(ParameterEstimator.layer_resources(a)[0]),
            )
    else:
        for name, (wp, op) in layer_prec.items():
            layer = model.get_layer(name)
            if type(layer).__name__ not in ("QDense", "Dense", "QConv2D", "Conv2D"):
                continue  # the same layer set as hls4ml's SUPPORTED_LAYERS
            dsp, mults, bram, ff, par = _formula_estimates(
                tuple(layer.kernel.shape),
                tuple(layer.output.shape[1:]),
                wp.width,
                op.width,
                io_type,
                strategy,
                reuse_factor,
            )
            per_layer[name] = dict(
                weight_precision=str(wp),
                result_precision=str(op),
                strategy=strategy,
                reuse_factor=int(reuse_factor),
                dsps=dsp,
                mults=mults,
                brams=bram,
                ffs=ff,
                params=par,
            )

    res = {
        "layers": {},
        "dsps": 0,
        "brams": 0,
        "ffs": 0,
        "params": 0,
        "mults": 0,
        "nonzero_weights": 0,
        "estimator": "hls4ml" if use_hls4ml else "hls4ml formulas (hls4ml's estimator package needs tensorflow)",
    }
    for name, v in per_layer.items():
        layer = model.get_layer(name)
        kq = getattr(layer, "kernel_quantizer_internal", None)
        W = _np(kq(layer.kernel)) if kq is not None else _np(layer.kernel)
        v["nonzero_weights"] = int(np.count_nonzero(W))
        res["layers"][name] = v
        for k in ("dsps", "brams", "ffs", "params", "mults", "nonzero_weights"):
            res[k] += v[k]
    return res


class QKerasClassifier(BaseEstimator):
    """qkeras-v3 multilayer-perceptron classifier trained with QAT.

    After ``fit`` the network is also lowered to a qlearn graph (``graph_``), so it exports through qlearn's
    C / HLS / VHDL backends; ``to_hls4ml`` / ``export("hls4ml", ...)`` use hls4ml instead.

    Args:
        hidden: Widths of the hidden layers.
        input_type: Firmware input type; inputs are quantized to it before entering the network.
        weight_bits: Width of the ``quantized_bits`` kernel quantizers.
        bias_bits: Width of the bias quantizers.
        act_bits: Width of the ``quantized_relu`` activations.
        act_integer: Integer bits of the activations.
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        random_state: Random seed.
        verbose: Keras verbosity.

    Attributes:
        model_: The trained qkeras-v3 Keras model.
        graph_: The lowered qlearn graph (bit-exact with ``model_`` on quantized inputs).
    """

    def __init__(
        self,
        hidden=(32,),
        input_type="ap_fixed<16,6>",
        weight_bits=6,
        bias_bits=10,
        act_bits=8,
        act_integer=3,
        epochs=100,
        batch_size=256,
        lr=3e-3,
        random_state=0,
        verbose=0,
    ):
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
        from qkeras import QActivation, QDense, quantized_bits, quantized_relu

        keras.utils.set_random_seed(self.random_state)

        def kq():
            return quantized_bits(self.weight_bits, 0, alpha=1)

        def bq():
            return quantized_bits(self.bias_bits, 4, alpha=1)

        layers = [keras.Input((n_in,))]
        for h in self.hidden:
            layers += [
                QDense(h, kernel_quantizer=kq(), bias_quantizer=bq()),
                QActivation(quantized_relu(self.act_bits, self.act_integer)),
            ]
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

    def cost(self, params=None, source: str = "auto"):
        """Resource estimate.

        Args:
            params: :class:`~qlearn.CostParams` for qlearn's part of the estimate.
            source: ``"hls4ml"``: DSP / BRAM / FF from hls4ml's analytic estimators on the converted model;
                hls4ml has no LUT or latency model, so those two come from qlearn's estimate of the same
                network. ``"qlearn"``: qlearn's own model of its generated VHDL / HLS. ``"auto"``:
                ``"hls4ml"`` if this hls4ml has the qkeras-v3 converter and handles the active Keras backend.

        Returns:
            :class:`~qlearn.cost.Cost` with a per-layer ``detail`` that names the source of each number.
        """
        from ..cost import Cost, estimate

        q = estimate(self.graph_, params)
        if source == "auto":
            source = "hls4ml" if (hls4ml_supports_qkeras_v3() and hls4ml_backend_ok()) else "qlearn"
        if source == "qlearn":
            return q
        est = self.hls4ml_estimate()
        # qlearn's LUT count builds every constant multiplier from shift-add logic; where hls4ml puts a dense
        # layer's multiplications on DSPs, remove those multiplier LUTs so nothing is counted twice
        luts = q.luts
        dense_q = [d for d in q.detail if d["op"] == "QAffine"]
        for d, v in zip(dense_q, est["layers"].values(), strict=False):
            if v["mults"]:
                luts -= d.get("mult_luts", 0) * min(1.0, v["dsps"] / v["mults"])
        c = Cost(luts=luts, ffs=float(est["ffs"]), dsps=int(est["dsps"]), latency=q.latency, brams=int(est["brams"]))
        c.detail = [dict(op=n, source="hls4ml", **v) for n, v in est["layers"].items()]
        c.detail.append(
            dict(op="luts, latency", source="qlearn (multipliers on DSPs removed)", luts=round(luts), latency=q.latency)
        )
        return c

    # ---- hls4ml path ----------------------------------------------------------------
    def to_hls4ml(self, output_dir=None, **kw):
        """hls4ml model of the trained network (kw: backend, part, clock_period, io_type, reuse_factor, strategy)."""
        return qkeras_to_hls4ml(self.model_, self._t(), output_dir, **kw)

    def hls4ml_estimate(self, io_type="io_parallel", strategy="Latency", reuse_factor=1):
        key = (io_type, strategy, reuse_factor)
        cache = self.__dict__.setdefault("_hls4ml_est_cache", {})
        if key not in cache:
            cache[key] = hls4ml_estimate(
                self.model_, self._t(), io_type=io_type, strategy=strategy, reuse_factor=reuse_factor
            )
        return cache[key]

    def verify_hls4ml(self, X, n: int = 500) -> bool:
        """Compile the hls4ml C++ model and check it is bit-exact with the Keras model and with qlearn's graph."""
        hm = self.to_hls4ml()
        hm.compile()
        Xq = np.ascontiguousarray(self._qx(np.asarray(X)[:n]))
        a = np.asarray(hm.predict(Xq), dtype=np.float64).reshape(len(Xq), -1)
        b = np.asarray(self.model_.predict(Xq, verbose=0), dtype=np.float64).reshape(len(Xq), -1)
        head_in = self.graph_.ops[-1].in_type
        c = self.graph_.decision_codes(np.asarray(X)[:n]).astype(np.float64) * head_in.lsb
        return bool(np.array_equal(a, b) and np.array_equal(a, c))

    def export(self, backend, out_dir, name="qmodel", **kw):
        """backend: 'c' | 'hls' | 'vhdl' (qlearn generators) or 'hls4ml' (hls4ml project; kw go to to_hls4ml)."""
        if backend == "hls4ml":
            hm = self.to_hls4ml(out_dir, **kw)
            hm.write()
            return {"project": out_dir}
        from ..backends.cgen import write_c, write_hls
        from ..backends.vhdl import write_vhdl

        return {"c": write_c, "hls": write_hls, "vhdl": write_vhdl}[backend](self.graph_, out_dir, name, **kw)

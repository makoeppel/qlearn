"""Build a :class:`~qlearn.nn.spec.NetSpec` as a qkeras-v3 or an HGQ2 Keras model.

qkeras-v3: every weighted layer gets its own ``quantized_bits`` kernel quantizer and its own
activation quantizer (``quantized_relu`` after ReLU, ``quantized_bits`` after a linear hidden
layer), so the bit widths are searched per layer, as AutoQKeras did.

HGQ2: bit widths are trained per weight and per activation; the search sets the starting bit
widths and the strength of the resource (EBOPs) regularization instead.
"""

from __future__ import annotations

import os

from .spec import NetSpec

os.environ.setdefault("KERAS_BACKEND", "jax")


def _qk_activation(relu: bool, bits: int, integer: int):
    from qkeras import QActivation, quantized_bits, quantized_relu

    if relu:
        return QActivation(quantized_relu(int(bits), int(integer)))
    return QActivation(quantized_bits(int(bits), int(integer), alpha=1))


def build_qkeras(spec: NetSpec, input_shape, quant: list[dict], bias_bits: int = 12, bias_integer: int = 5, seed=0):
    """qkeras-v3 model of ``spec``.

    Args:
        spec: The architecture (its output layer already has the right width).
        input_shape: Shape of one sample.
        quant: One dict per weighted layer with ``weight_bits``, ``weight_integer``, ``act_bits``, ``act_integer``.
        bias_bits: Width of every bias quantizer.
        bias_integer: Integer bits of the bias quantizers.
        seed: Weight initialization seed.
    """
    import keras
    from qkeras import QConv1D, QConv2D, QConv2DBatchnorm, QDense, quantized_bits

    keras.utils.set_random_seed(int(seed))
    widx = spec.weighted
    if len(quant) != len(widx):
        raise ValueError(f"{len(quant)} quantizer settings for {len(widx)} weighted layers")
    out = [keras.Input(tuple(input_shape))]
    last_q = None
    skip = set()
    for i, l in enumerate(spec.layers):
        if i in skip:
            continue
        c = l.cfg
        if l.weighted:
            q = quant[widx.index(i)]
            last_q = q
            kq = quantized_bits(int(q["weight_bits"]), int(q["weight_integer"]), alpha=1)
            bq = quantized_bits(int(bias_bits), int(bias_integer), alpha=1)
            act = c["activation"]
            nxt = spec.layers[i + 1] if i + 1 < len(spec.layers) else None
            if l.kind == "dense":
                out.append(QDense(c["units"], kernel_quantizer=kq, bias_quantizer=bq))
            else:
                conv_kw = dict(
                    filters=c["filters"], kernel_size=c["kernel_size"], strides=c["strides"], padding=c["padding"]
                )
                if l.kind == "conv2d" and nxt is not None and nxt.kind == "batchnorm" and act == "linear":
                    # folded conv + batchnorm, which hls4ml converts exactly
                    out.append(QConv2DBatchnorm(**conv_kw, kernel_quantizer=kq, bias_quantizer=bq))
                    skip.add(i + 1)
                    act = nxt.cfg["activation"]
                else:
                    Conv = QConv1D if l.kind == "conv1d" else QConv2D
                    out.append(Conv(**conv_kw, kernel_quantizer=kq, bias_quantizer=bq))
            if i != widx[-1]:
                out.append(_qk_activation(act == "relu", q["act_bits"], q["act_integer"]))
        elif l.kind == "batchnorm":
            out.append(keras.layers.BatchNormalization())
            if last_q is not None:
                out.append(_qk_activation(c["activation"] == "relu", last_q["act_bits"], last_q["act_integer"]))
        else:
            out.append(_plain_layer(l))
            if l.kind == "activation" and c["activation"] == "relu" and last_q is not None:
                out[-1] = _qk_activation(True, last_q["act_bits"], last_q["act_integer"])
    return keras.Sequential(out)


def build_hgq2(
    spec: NetSpec,
    input_shape,
    beta0: float = 1e-5,
    weight_bits0: int = 6,
    act_frac0: int = 4,
    act_int0: int = 3,
    seed=0,
):
    """HGQ2 model of ``spec`` with learned per-weight and per-activation bit widths.

    Args:
        spec: The architecture (its output layer already has the right width).
        input_shape: Shape of one sample.
        beta0: Strength of the EBOPs regularization (larger: smaller, cheaper networks).
        weight_bits0: Starting bit width of every weight.
        act_frac0: Starting fractional bits of every activation.
        act_int0: Starting integer bits of every activation.
        seed: Weight initialization seed.
    """
    import keras
    from hgq import layers as H
    from hgq.config import LayerConfigScope, QuantizerConfigScope

    keras.utils.set_random_seed(int(seed))
    with (
        QuantizerConfigScope(place="all", default_q_type="kbi", overflow_mode="SAT_SYM"),
        QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP"),
        QuantizerConfigScope(q_type="kbi", place="weight", b0=int(weight_bits0)),
        QuantizerConfigScope(q_type="kif", place="datalane", f0=int(act_frac0), i0=int(act_int0)),
        LayerConfigScope(enable_ebops=True, beta0=float(beta0)),
    ):
        out = [keras.Input(tuple(input_shape))]
        for l in spec.layers:
            c = l.cfg
            act = None if c.get("activation", "linear") == "linear" else c["activation"]
            if l.kind == "dense":
                out.append(H.QDense(c["units"], activation=act))
            elif l.kind in ("conv1d", "conv2d"):
                Conv = H.QConv1D if l.kind == "conv1d" else H.QConv2D
                out.append(
                    Conv(c["filters"], c["kernel_size"], strides=c["strides"], padding=c["padding"], activation=act)
                )
            elif l.kind == "batchnorm":
                out.append(H.QBatchNormalization())
                if act:
                    out.append(keras.layers.Activation(act))
            elif l.kind in ("maxpool1d", "maxpool2d", "avgpool1d", "avgpool2d"):
                cls = {
                    "maxpool1d": H.QMaxPooling1D,
                    "maxpool2d": H.QMaxPooling2D,
                    "avgpool1d": H.QAveragePooling1D,
                    "avgpool2d": H.QAveragePooling2D,
                }[l.kind]
                out.append(cls(pool_size=c["pool_size"], strides=c["strides"], padding=c["padding"]))
            elif l.kind.startswith("g"):
                cls = {
                    "gavgpool1d": H.QGlobalAveragePooling1D,
                    "gavgpool2d": H.QGlobalAveragePooling2D,
                    "gmaxpool1d": H.QGlobalMaxPooling1D,
                    "gmaxpool2d": H.QGlobalMaxPooling2D,
                }[l.kind]
                out.append(cls())
            else:
                out.append(_plain_layer(l))
        return keras.Sequential(out)


def _plain_layer(l):
    import keras

    c = l.cfg
    if l.kind == "flatten":
        return keras.layers.Flatten()
    if l.kind == "activation":
        return keras.layers.Activation(c["activation"])
    if l.kind in ("maxpool1d", "maxpool2d", "avgpool1d", "avgpool2d"):
        cls = {
            "maxpool1d": keras.layers.MaxPooling1D,
            "maxpool2d": keras.layers.MaxPooling2D,
            "avgpool1d": keras.layers.AveragePooling1D,
            "avgpool2d": keras.layers.AveragePooling2D,
        }[l.kind]
        return cls(pool_size=c["pool_size"], strides=c["strides"], padding=c["padding"])
    if l.kind.startswith("g"):
        return {
            "gavgpool1d": keras.layers.GlobalAveragePooling1D,
            "gavgpool2d": keras.layers.GlobalAveragePooling2D,
            "gmaxpool1d": keras.layers.GlobalMaxPooling1D,
            "gmaxpool2d": keras.layers.GlobalMaxPooling2D,
        }[l.kind]()
    raise ValueError(f"no plain Keras layer for {l.kind}")

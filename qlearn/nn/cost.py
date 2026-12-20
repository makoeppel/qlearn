"""One resource model for qkeras-v3 and HGQ2 networks, so a search can compare them.

The model counts EBOPs (effective bit operations, the resource proxy of the HGQ papers):
for every multiplication ``bits(weight) x bits(input)``, summed over the network, with
zero weights free. Multiplications by weights of 9 bits or more go to DSPs instead,
the same rule as hls4ml's DSP estimator. Every layer is fully parallel (hls4ml's
``io_parallel``, the only I/O type that HGQ2's heterogeneous activations support), so a
conv layer is counted once per output position, as HGQ2 counts it by default.

``luts`` is the EBOPs of the LUT-mapped multiplications (HGQ reports EBOPs to track LUT
usage closely), ``dsps`` the number of DSP multiplications, ``ffs`` the registers between
layers and ``latency`` a pipeline-depth estimate (adder-tree depth per layer). These are estimates for ranking
candidates, not synthesis results.
"""

from __future__ import annotations

import math

import numpy as np

from ..cost import Cost

DSP_MIN_WEIGHT_BITS = 9


def _np(t):
    try:
        import keras

        return np.asarray(keras.ops.convert_to_numpy(t))
    except Exception:
        return np.asarray(t)


def _layer_cost(kind, w_bits, in_bits, out_shape, bias_bits, act_bits):
    """w_bits: per-weight bits (kernel shape); in_bits: per input channel (last axis of the kernel's fan-in)."""
    w_bits = np.asarray(w_bits, dtype=np.float64)
    in_bits = np.asarray(in_bits, dtype=np.float64)
    lut_w = np.where(w_bits < DSP_MIN_WEIGHT_BITS, w_bits, 0.0)
    if kind == "dense":
        ebops = float(np.sum(in_bits[:, None] * lut_w))
        dsps = int(np.count_nonzero((w_bits >= DSP_MIN_WEIGHT_BITS) & (in_bits[:, None] > 0)))
        n_out = w_bits.shape[-1]
        fan_in = w_bits.shape[0]
        lat = 1 + math.ceil(math.log2(fan_in + 1))
        ffs = n_out * act_bits
    else:  # conv: kernel (*k, cin, cout), in_bits (cin,) averaged over positions; every position in parallel
        positions = int(np.prod(out_shape[:-1]))
        ebops = positions * float(np.sum(in_bits[:, None] * lut_w.reshape(-1, *w_bits.shape[-2:]).sum(0)))
        dsps = positions * int(np.count_nonzero(w_bits >= DSP_MIN_WEIGHT_BITS))
        n_out = positions * w_bits.shape[-1]
        fan_in = int(np.prod(w_bits.shape[:-1]))
        lat = 1 + math.ceil(math.log2(fan_in + 1))
        ffs = n_out * act_bits
    ebops += float(bias_bits) * n_out
    return ebops, dsps, ffs, lat


def qkeras_layer_bits(model, input_type):
    """[(kind, name, w_bits, in_bits, out_shape, bias_bits, act_bits)] for the weighted layers of a qkeras-v3 model."""
    rows = []
    cur_bits = float(input_type.width)
    layers = list(model.layers)
    for i, L in enumerate(layers):
        cls = type(L).__name__
        if cls == "QActivation":
            q = L.activation
            cur_bits = float(getattr(q, "bits", cur_bits))
            continue
        if cls not in ("QDense", "QConv1D", "QConv2D", "QConv2DBatchnorm"):
            continue
        kq = L.kernel_quantizer_internal
        if cls == "QConv2DBatchnorm":
            kernel = L.get_folded_weights()[0] if hasattr(L, "get_folded_weights") else L.kernel
        else:
            kernel = L.kernel
        Wq = _np(kq(kernel)) if kq is not None else _np(kernel)
        w_bits = np.where(Wq != 0, float(kq.bits), 0.0)
        cin = Wq.shape[-2] if cls != "QDense" else Wq.shape[0]
        in_bits = np.full(cin, cur_bits)
        bq = L.bias_quantizer_internal
        bias_bits = float(getattr(bq, "bits", 0)) if bq is not None else 0.0
        act_bits = cur_bits
        for nxt in layers[i + 1 :]:
            if type(nxt).__name__ == "QActivation":
                act_bits = float(getattr(nxt.activation, "bits", cur_bits))
                break
            if type(nxt).__name__ in ("QDense", "QConv1D", "QConv2D", "QConv2DBatchnorm"):
                break
        else:
            act_bits = 16.0  # output logits
        kind = "dense" if cls == "QDense" else "conv"
        rows.append((kind, L.name, w_bits, in_bits, tuple(L.output.shape[1:]), bias_bits, act_bits))
    return rows


def hgq2_layer_bits(model):
    """The same rows for an HGQ2 model (bit widths as trained; call after ``trace_minmax``)."""
    rows = []
    layers = [L for L in model.layers if type(L).__name__ in ("QDense", "QConv1D", "QConv2D")]
    for j, L in enumerate(layers):
        kernel_shape = tuple(L.kernel.shape)
        w_bits = _np(L.kq.bits_(kernel_shape))
        Wq = _np(L.kq(L.kernel, training=False))
        w_bits = np.where(Wq != 0, w_bits, 0.0)
        in_shape = (1,) + tuple(L.input.shape[1:])
        b = _np(L.iq.bits_(in_shape)).reshape(in_shape[1:])
        if b.ndim > 1:  # conv: mean over positions -> per channel
            b = b.reshape(-1, b.shape[-1]).mean(axis=0)
        in_bits = np.broadcast_to(b, (w_bits.shape[-2] if L.__class__.__name__ != "QDense" else w_bits.shape[0],))
        bias_bits = float(np.mean(_np(L.bq.bits_(tuple(L.bias.shape))))) if L.bq is not None else 0.0
        if j + 1 < len(layers):
            nxt = layers[j + 1]
            nb = _np(nxt.iq.bits_((1,) + tuple(nxt.input.shape[1:])))
            act_bits = float(nb.mean())
        else:
            act_bits = 16.0
        kind = "dense" if type(L).__name__ == "QDense" else "conv"
        rows.append((kind, L.name, w_bits, np.asarray(in_bits), tuple(L.output.shape[1:]), bias_bits, act_bits))
    return rows


def net_cost(rows) -> Cost:
    """:class:`~qlearn.cost.Cost` from the rows of :func:`qkeras_layer_bits` or :func:`hgq2_layer_bits`."""
    c = Cost()
    for kind, name, w_bits, in_bits, out_shape, bias_bits, act_bits in rows:
        ebops, dsps, ffs, lat = _layer_cost(kind, w_bits, in_bits, out_shape, bias_bits, act_bits)
        c.add(name, luts=ebops, ffs=ffs, dsps=dsps, latency=lat)
        c.detail[-1].update(
            ebops=round(ebops),
            mean_weight_bits=round(float(w_bits[w_bits > 0].mean()) if np.any(w_bits > 0) else 0.0, 2),
            nonzero_weights=int(np.count_nonzero(w_bits)),
        )
    return c

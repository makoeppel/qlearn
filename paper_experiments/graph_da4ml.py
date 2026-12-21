"""Trace a qlearn integer graph into da4ml, so that linear models and dense qkeras-v3 networks get the same
Verilog route as HGQ2 networks: every constant matrix-vector product becomes a shift-and-add adder graph
(da4ml's CMVM optimization), with no multipliers.

Supported ops: QAffine (with its requantization), QRequant (with or without ReLU) and QReLU, i.e. linear models
(logreg, linsvc, lda, ridge, ...) and dense qkeras-v3 networks. Like the HGQ2 route, the traced design outputs the
scores before the head (argmax / threshold), so both network flavors are compared on the same footing.
Other ops (polynomial features, distances, lookup tables, trees) raise NotImplementedError; gatemate.py then
falls back to qlearn's VHDL.
"""

from __future__ import annotations

import numpy as np


def _kif(t):
    """(signed, integer bits without sign, fractional bits) of a qlearn FixedType."""
    k = 1 if t.signed else 0
    return k, t.width - t.frac - k, t.frac


def _requant(x, f_in, t_out, rounding, overflow):
    """qlearn's requant (shift-round to t_out.frac, then overflow) on a da4ml array whose values sit on the grid of
    2**-f_in. da4ml rounds TRN and RND itself; RND_CONV (round half to even, qkeras' default) is reduced to TRN:
    floor((c + 2**(s-1) - 1 + b) / 2**s) with b the bit of c at weight 2**s, which equals round-half-even."""
    k, i, f = _kif(t_out)
    s = f_in - f
    if rounding == "RND_CONV" and s > 0:
        b = x.quantize(k=0, i=1 - f, f=f, overflow_mode="WRAP", round_mode="TRN")  # b * 2**-f
        x = x + (2.0 ** (s - 1) - 1) * 2.0**-f_in + b * 2.0**-s
        rounding = "TRN"
    return x.quantize(k=k, i=i, f=f, overflow_mode=overflow, round_mode=rounding if s > 0 else "TRN")


def supported(graph) -> bool:
    return all(type(op).__name__ in ("QAffine", "QRequant", "QReLU") for op in graph.ops[:-1])


def trace_graph(graph):
    """Return (inputs, outputs) FixedVariableArrays of the graph up to (not including) its head."""
    from da4ml.trace import FixedVariableArray

    if not supported(graph):
        bad = sorted({type(op).__name__ for op in graph.ops[:-1]} - {"QAffine", "QRequant", "QReLU"})
        raise NotImplementedError(f"no da4ml route for {bad}")
    t0 = graph.ops[0].in_type
    n_in = graph.ops[0].W.shape[1] if hasattr(graph.ops[0], "W") else graph.ops[0].n
    k, i, f = _kif(t0)
    inp = FixedVariableArray.from_kif(np.full(n_in, k), np.full(n_in, i), np.full(n_in, f))
    x = inp
    for op in graph.ops[:-1]:
        name = type(op).__name__
        if name == "QAffine":
            W = op.W.astype(np.float64) * 2.0**-op.w_type.frac  # (out, in)
            b = op.b.astype(np.float64) * 2.0 ** -(op.in_type.frac + op.w_type.frac)
            x = x @ W.T + b
            if op.requantizes:
                x = _requant(x, op.acc_type.frac, op.out_type, op.rounding, op.overflow)
        elif name == "QRequant":
            if op.relu:
                x = x.relu()
            x = _requant(x, op.in_type.frac, op.out_type, op.rounding, op.overflow)
        elif name == "QReLU":
            x = x.relu()
    return inp, x


def reference_scores(graph, X):
    """The graph's pre-head values (real numbers) for inputs X, to check the traced design against."""
    pre = graph.ops[-1].in_type
    return graph.decision_codes(X).astype(np.float64) * 2.0**-pre.frac


def quantized_inputs(graph, X):
    return graph.quantize_input(X).astype(np.float64) * 2.0**-graph.ops[0].in_type.frac

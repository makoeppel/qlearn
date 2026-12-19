"""Analytic FPGA resource / latency model for QGraphs.

These are *estimates* meant to rank candidates in a search, matching the
structure that the VHDL backend generates (one register stage per op, registered
adder/comparator trees).  Calibrate ``CostParams`` against real synthesis
results of your device with ``CostParams.fit`` once a few reports exist.

Model:

* constant multiplication in fabric costs (nonzero CSD digits - 1) adders of the
  product width (shift-add, what synthesis does for constants); zero weights and
  powers of two are free.
* variable x variable products (Poly2, L2 distance) use DSPs when both operands
  fit 18x27, else ~w1*w2/2 LUTs.
* an adder of width w costs w LUTs (carry chain); every pipeline register costs
  its width in FFs.
* LUT ops are distributed ROMs: ceil(entries/64) * out_width LUTs per lane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .ir import (
    QAffine,
    QArgMax,
    QArgMin,
    QBinarize,
    QDistance,
    QGraph,
    QLut,
    QOutput,
    QOvoVote,
    QPoly2,
    QReLU,
    QRequant,
    QThreshold,
    QTopKMean,
    QTopKVote,
)


def csd_digits(v: int) -> int:
    """Number of nonzero digits in the canonical signed-digit form of v."""
    v = abs(int(v))
    n = 0
    while v:
        if v & 1:
            n += 1
            v = v - 1 if (v & 3) == 1 else v + 1
        v >>= 1
    return n


@dataclass
class CostParams:
    """Coefficients of the analytic cost model (see :func:`~qlearn.estimate`).

    Args:
        lut_per_adder_bit: LUTs per bit of an adder.
        lut_per_mult_bit2: LUTs per bit-product of a variable multiplier built in fabric.
        dsp_max_a: Wider DSP operand (27 for DSP48E2).
        dsp_max_b: Narrower DSP operand (18 for DSP48E2).
        use_dsp: Map variable products that fit the DSP to DSPs.
        lut_scale: Global LUT calibration factor (see :meth:`fit`).
        ff_scale: Global FF calibration factor.
    """

    lut_per_adder_bit: float = 1.0
    lut_per_mult_bit2: float = 0.5
    dsp_max_a: int = 27
    dsp_max_b: int = 18
    use_dsp: bool = True
    lut_scale: float = 1.0  # global calibration factor
    ff_scale: float = 1.0

    @classmethod
    def fit(cls, graphs, reported_luts, reported_ffs=None, base: CostParams = None) -> CostParams:
        """Calibrate the global LUT/FF scale factors from synthesis reports of a few designs
        (least-squares through the origin)."""
        base = base or cls()
        est = [estimate(g, base) for g in graphs]
        el = np.array([e.luts for e in est])
        rl = np.asarray(reported_luts, float)
        p = cls(**{**base.__dict__})
        p.lut_scale = base.lut_scale * float(el @ rl / max(el @ el, 1e-9))
        if reported_ffs is not None:
            ef = np.array([e.ffs for e in est])
            p.ff_scale = base.ff_scale * float(ef @ np.asarray(reported_ffs, float) / max(ef @ ef, 1e-9))
        return p


@dataclass
class Cost:
    """Resource estimate of one design: LUTs, FFs, DSPs, BRAMs and latency in clock cycles, plus a
    per-op breakdown in ``detail``."""

    luts: float = 0.0
    ffs: float = 0.0
    dsps: int = 0
    latency: int = 0  # clock cycles
    detail: list = field(default_factory=list)
    brams: int = 0  # 36k BRAM blocks (only reported by estimators that model them)

    def add(self, name, luts=0.0, ffs=0.0, dsps=0, latency=0):
        self.luts += luts
        self.ffs += ffs
        self.dsps += dsps
        self.latency += latency
        self.detail.append(dict(op=name, luts=round(luts), ffs=round(ffs), dsps=dsps, latency=latency))

    def as_dict(self):
        return dict(
            luts=int(round(self.luts)),
            ffs=int(round(self.ffs)),
            dsps=int(self.dsps),
            brams=int(self.brams),
            latency_cycles=int(self.latency),
        )

    def __repr__(self):
        d = self.as_dict()
        b = f", BRAM {d['brams']}" if d["brams"] else ""
        return f"Cost(LUT~{d['luts']}, FF~{d['ffs']}, DSP {d['dsps']}{b}, latency {d['latency_cycles']} cycles)"


def _tree(n):
    return max(0, math.ceil(math.log2(max(n, 1))))


def _var_mult(w1, w2, p: CostParams):
    a, b = max(w1, w2), min(w1, w2)
    if p.use_dsp and a <= p.dsp_max_a and b <= p.dsp_max_b:
        return 0.0, 1
    return p.lut_per_mult_bit2 * w1 * w2, 0


def estimate(g: QGraph, p: CostParams = None) -> Cost:
    """Estimate the FPGA resources and latency of the VHDL that qlearn generates for ``g``.

    Args:
        g: Quantized graph.
        p: Model coefficients (default: ``CostParams()``).

    Returns:
        The estimate, with one ``detail`` entry per op.
    """
    p = p or CostParams()
    c = Cost()
    for op in g.ops:
        name = type(op).__name__
        if isinstance(op, QAffine):
            accw = op.acc_type.width
            xw = op.in_type.width
            lut = 0.0
            mult_lut = 0.0
            for o in range(op.W.shape[0]):
                row = op.W[o]
                nz = row[row != 0]
                mult_lut += sum(max(csd_digits(w) - 1, 0) for w in nz) * (xw + op.w_type.width) * p.lut_per_adder_bit
                lut += max(len(nz) + (op.b[o] != 0) - 1, 0) * accw * p.lut_per_adder_bit
            lut += mult_lut
            levels = _tree(op.W.shape[1] + 1)
            ff = op.W.shape[0] * accw * (levels + 1)
            lat = 1 + levels
            if op.requantizes:
                lut += op.W.shape[0] * op.out_type.width
                ff += op.W.shape[0] * op.out_type.width
                lat += 1
            c.add(name, lut, ff, 0, lat)
            c.detail[-1]["mult_luts"] = round(mult_lut * p.lut_scale)
        elif isinstance(op, QPoly2):
            w = op.in_type.width
            lut, d = 0.0, 0
            for _ in op.pairs():
                l1, d1 = _var_mult(w, w, p)
                lut += l1
                d += d1
            ow = op.out_type.width
            c.add(name, lut + (op.n_out * ow if op.out_type != op.prod_type else 0), op.n_out * ow * 2, d, 2)
        elif isinstance(op, QDistance):
            m, n = op.C.shape
            w = op.in_type.width + 1
            lut = m * n * w  # subtractors
            d = 0
            if op.metric == "l2sq":
                for _ in range(m * n):
                    l1, d1 = _var_mult(w, w, p)
                    lut += l1
                    d += d1
            else:
                lut += m * n * w  # abs
            accw = op.acc_type.width
            lut += m * (n - 1) * accw
            levels = _tree(n)
            c.add(name, lut, m * accw * (levels + 2), d, 2 + levels + (1 if op.out_type != op.acc_type else 0))
        elif isinstance(op, QLut):
            entries = len(op.table)
            c.add(name, op.n * math.ceil(entries / 64) * op.out_type.width, op.n * op.out_type.width, 0, 1)
        elif isinstance(op, (QRequant, QReLU)):
            n = op.n
            c.add(name, n * op.out_type.width, n * op.out_type.width, 0, 1)
        elif isinstance(op, QBinarize):
            c.add(name, op.n_out * op.in_type.width / 2, op.n_out, 0, 1)
        elif isinstance(op, (QArgMax, QArgMin)):
            n = op.n
            w = op.in_type.width
            iw = max(1, math.ceil(math.log2(max(n, 2))))
            levels = _tree(n)
            c.add(name, (n - 1) * (w + iw), (n - 1) * (w + iw), 0, max(levels, 1))
        elif isinstance(op, QThreshold):
            c.add(name, op.in_type.width / 2, 1, 0, 1)
        elif isinstance(op, QOvoVote):
            K = op.n_classes
            vw = max(1, math.ceil(math.log2(K)))
            c.add(name, K * (K - 1) / 2 + K * vw * 2 + (K - 1) * (vw + 2), K * vw * 2, 0, 2 + _tree(K))
        elif isinstance(op, (QTopKVote, QTopKMean)):
            m = len(op.proto_class) if isinstance(op, QTopKVote) else len(op.targets)
            w = op.in_type.width
            c.add(name, op.k * (m - 1) * (w + 16), op.k * m * w, 0, op.k * (_tree(m) + 1))
        elif isinstance(op, QOutput):
            c.add(name, 0, op.n * op.in_type.width, 0, 0)
    c.luts *= p.lut_scale
    c.ffs *= p.ff_scale
    return c

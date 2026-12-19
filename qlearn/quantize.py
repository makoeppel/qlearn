"""Post-training quantization: FloatModel + calibration data -> QGraph."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .fixed import FixedType, type_for_value_range
from .ir import (
    FAffine,
    FArgMax,
    FArgMin,
    FBinarize,
    FDistance,
    FLut,
    FOutput,
    FOvoVote,
    FPoly2,
    FQuantAct,
    FReLU,
    FThreshold,
    FTopKMean,
    FTopKVote,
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
from .lower import FloatModel


@dataclass
class QConfig:
    """Quantization settings.

    Args:
        input_type: Fixed-point type of the firmware input, as a :class:`~qlearn.FixedType` or a string such
            as ``"ap_fixed<16,6>"``. If ``None``, the input is ``input_bits`` wide with its integer bits
            chosen from the calibration range.
        input_bits: Input width used when ``input_type`` is ``None``.
        weight_bits: Width of every weight tensor (per-tensor power-of-two scale).
        act_bits: Width of intermediate activations (after quadratic features, distances, hidden affine layers).
        lut_in_bits: Index width of lookup tables (``exp``, ``cos``, ...); at most 16.
        lut_out_bits: Output width of lookup tables.
        target_bits: Width of the stored targets of kNN regression.
        rounding: ``"RND"`` (half up), ``"TRN"`` (floor) or ``"RND_CONV"`` (half to even).
        overflow: ``"SAT"`` (saturate) or ``"WRAP"`` (two's-complement wrap-around).
        headroom: Extra integer bits added to calibrated activation ranges.
    """

    input_type: FixedType | str | None = None
    input_bits: int = 16
    weight_bits: int = 8
    act_bits: int = 16
    lut_in_bits: int = 10
    lut_out_bits: int = 12
    target_bits: int = 16  # kNN-regression stored targets
    rounding: str = "RND"
    overflow: str = "SAT"
    headroom: int = 0

    def resolved_input_type(self, X):
        if isinstance(self.input_type, str):
            return FixedType.parse(self.input_type)
        if isinstance(self.input_type, FixedType):
            return self.input_type
        return type_for_value_range(np.min(X), np.max(X), self.input_bits, signed=bool(np.min(X) < 0))

    def to_dict(self):
        d = (
            asdict(self)
            if not isinstance(self.input_type, FixedType)
            else {**asdict(self), "input_type": str(self.input_type)}
        )
        return d


def _weight_type(W, bits):
    m = float(np.max(np.abs(W))) if np.size(W) else 1.0
    return type_for_value_range(-m, m, bits, signed=True)


def _act_type(v, bits, headroom, signed=None):
    lo, hi = float(np.min(v)), float(np.max(v))
    return type_for_value_range(lo, hi, bits, signed=(lo < 0) if signed is None else signed, headroom=headroom)


def quantize(fm: FloatModel, X_calib, cfg: QConfig = None) -> QGraph:
    """Post-training quantization of a lowered float model.

    Args:
        fm: Float op chain from :func:`~qlearn.lower` (usually after :func:`~qlearn.fold`).
        X_calib: Calibration inputs; activation ranges are taken from them.
        cfg: Quantization settings.

    Returns:
        The quantized graph, whose ``predict`` is the bit-exact reference of every backend.
    """
    cfg = cfg or QConfig()
    X = np.asarray(X_calib, dtype=np.float64)
    t_in = cfg.resolved_input_type(X)
    R, O = cfg.rounding, cfg.overflow

    # calibration activations of the float model (input quantized like the firmware)
    xq = t_in.to_float(t_in.quantize(X, R, "SAT"))
    acts = [xq]
    for op in fm.ops[:-1]:
        acts.append(op.forward(acts[-1]))

    ops = []
    t = t_in
    n = X.shape[1]
    fops = fm.ops
    for k, op in enumerate(fops):
        nxt = fops[k + 1] if k + 1 < len(fops) else None
        a_out = acts[k + 1] if k + 1 < len(acts) else None
        feeds_head = nxt is not None and nxt.is_head
        if isinstance(op, FAffine):
            wt = _weight_type(op.W, cfg.weight_bits)
            Wq = wt.quantize(op.W, "RND", "SAT")
            acc_frac = t.frac + wt.frac
            bq = np.round(op.b * 2.0**acc_frac).astype(np.int64)
            q = QAffine(Wq, wt, bq, t, rounding=R, overflow=O)
            if not feeds_head and not isinstance(nxt, FLut):
                q.out_type = _act_type(a_out, cfg.act_bits, cfg.headroom)
            elif isinstance(nxt, FLut):
                q.out_type = _act_type(a_out, cfg.lut_in_bits, cfg.headroom)
            ops.append(q)
        elif isinstance(op, FPoly2):
            q = QPoly2(t, n, op.mode, rounding=R, overflow=O)
            if not feeds_head:
                q.out_type = _act_type(a_out, cfg.act_bits, cfg.headroom)
            ops.append(q)
        elif isinstance(op, FDistance):
            Cq = t.quantize(op.C, "RND", "SAT")
            q = QDistance(Cq, t, op.metric, rounding=R, overflow="SAT")
            if isinstance(nxt, FLut):
                q.out_type = _act_type(a_out, cfg.lut_in_bits, cfg.headroom, signed=False)
            elif not feeds_head:
                q.out_type = _act_type(a_out, cfg.act_bits, cfg.headroom, signed=False)
            ops.append(q)
        elif isinstance(op, FLut):
            ops.append(QLut.build(op.kind, op.params, t, cfg.lut_out_bits, n, R))
        elif isinstance(op, FBinarize):
            # x > t  <=>  code > floor(t * 2^f)
            tq = np.floor(np.asarray(op.t, float) * 2.0**t.frac).astype(np.int64)
            ops.append(QBinarize(tq, t))
        elif isinstance(op, FReLU):
            ops.append(QReLU(t, n))
        elif isinstance(op, FQuantAct):
            ops.append(QRequant(t, op.t, n, op.rounding, op.overflow, relu=op.relu))
        elif isinstance(op, FArgMax):
            ops.append(QArgMax(t, n))
        elif isinstance(op, FArgMin):
            ops.append(QArgMin(t, n, op.proto_class))
        elif isinstance(op, FThreshold):
            ops.append(QThreshold(t))
        elif isinstance(op, FTopKVote):
            ops.append(QTopKVote(t, op.k, op.proto_class, op.n_classes))
        elif isinstance(op, FTopKMean):
            tt = _act_type(op.targets, cfg.target_bits, 0)
            ops.append(QTopKMean(t, op.k, tt.quantize(op.targets, "RND", "SAT"), tt))
        elif isinstance(op, FOvoVote):
            ops.append(QOvoVote(t, op.n_classes))
        elif isinstance(op, FOutput):
            ops.append(QOutput(t, n))
        else:
            raise TypeError(f"cannot quantize {op!r}")
        last = ops[-1]
        if not last.is_head:
            t, n = last.out_type, last.n_out
    return QGraph(t_in, X.shape[1], ops, fm.task, fm.labels, R, dict(fm.meta))

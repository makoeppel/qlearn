"""qlearn intermediate representation.

A model is a *chain* of ops.  Two levels exist:

* Float ops (``F*``): exact float semantics of the trained sklearn model.  The
  lowering produces these; pipeline folding works on them.
* Quantized ops (``Q*``): integer parameters, explicit FixedTypes on every
  tensor.  ``forward`` runs on int64 codes and is the bit-exact reference for
  all code generators.

Heads (last op) turn the final tensor into a prediction: a class index
(``ArgMax``, ``ArgMin``, ``Threshold``, ``TopKVote``, ``OvoVote``) or values
(``Output``).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .fixed import FixedType, check_width, requant, type_for_code_range

# =====================================================================================
# elementwise functions usable in LUTs
# =====================================================================================


def lut_function(kind: str, params: dict):
    if kind == "exp_neg":  # exp(-gamma * d)
        g = float(params["gamma"])
        return lambda d: np.exp(-g * d)
    if kind == "cos":
        return np.cos
    if kind == "sigmoid":
        return lambda z: 1.0 / (1.0 + np.exp(-z))
    if kind == "tanh":
        return np.tanh
    if kind == "poly":  # (gamma*z + coef0)^degree  (z already the dot product)
        g, c, d = float(params["gamma"]), float(params["coef0"]), int(params["degree"])
        return lambda z: (g * z + c) ** d
    raise ValueError(f"unknown LUT function {kind}")


# =====================================================================================
# float ops
# =====================================================================================


class FOp:
    is_head = False

    def forward(self, x):
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}()"


@dataclass(repr=False)
class FAffine(FOp):
    W: np.ndarray  # (out, in)
    b: np.ndarray  # (out,)

    def forward(self, x):
        return x @ self.W.T + self.b

    def __repr__(self):
        return f"FAffine({self.W.shape[1]}->{self.W.shape[0]})"


@dataclass(repr=False)
class FBinarize(FOp):
    t: np.ndarray  # per-feature threshold, x > t -> 1

    def forward(self, x):
        return (x > self.t).astype(np.float64)


@dataclass(repr=False)
class FPoly2(FOp):
    mode: str = "diag"  # 'diag': [x, x^2] ; 'full': [x, x_i*x_j for i<=j]

    def pairs(self, n):
        if self.mode == "diag":
            return [(i, i) for i in range(n)]
        return [(i, j) for i in range(n) for j in range(i, n)]

    def forward(self, x):
        n = x.shape[1]
        p = self.pairs(n)
        return np.hstack([x, np.stack([x[:, i] * x[:, j] for i, j in p], axis=1)])

    def __repr__(self):
        return f"FPoly2({self.mode})"


@dataclass(repr=False)
class FDistance(FOp):
    C: np.ndarray  # (m, in) prototypes
    metric: str = "l2sq"  # 'l2sq' | 'l1'

    def forward(self, x):
        d = x[:, None, :] - self.C[None, :, :]
        return (d * d).sum(-1) if self.metric == "l2sq" else np.abs(d).sum(-1)

    def __repr__(self):
        return f"FDistance({self.metric}, {self.C.shape[0]} prototypes)"


@dataclass(repr=False)
class FLut(FOp):
    kind: str
    params: dict = field(default_factory=dict)

    def forward(self, x):
        return lut_function(self.kind, self.params)(x)

    def __repr__(self):
        return f"FLut({self.kind})"


class FReLU(FOp):
    def forward(self, x):
        return np.maximum(x, 0.0)


@dataclass(repr=False)
class FQuantAct(FOp):
    """Explicit quantization point (e.g. from a QKeras activation quantizer)."""

    t: FixedType
    rounding: str = "RND"
    overflow: str = "SAT"
    relu: bool = False

    def forward(self, x):
        if self.relu:
            x = np.maximum(x, 0.0)
        return self.t.to_float(self.t.quantize(x, self.rounding, self.overflow))

    def __repr__(self):
        return f"FQuantAct({self.t}{', relu' if self.relu else ''})"


# ---- heads --------------------------------------------------------------------------
class FHead(FOp):
    is_head = True


@dataclass(repr=False)
class FArgMax(FHead):
    def forward(self, x):
        return np.argmax(x, axis=1)


@dataclass(repr=False)
class FArgMin(FHead):
    proto_class: np.ndarray | None = None  # map prototype index -> class index

    def forward(self, x):
        i = np.argmin(x, axis=1)
        return i if self.proto_class is None else self.proto_class[i]


@dataclass(repr=False)
class FThreshold(FHead):
    def forward(self, x):
        return (x[:, 0] > 0).astype(np.int64)


@dataclass(repr=False)
class FTopKVote(FHead):
    k: int
    proto_class: np.ndarray  # class index of each stored point
    n_classes: int

    def forward(self, x):
        idx = np.argsort(x, axis=1, kind="stable")[:, : self.k]
        cls = self.proto_class[idx]
        votes = np.stack([(cls == c).sum(1) for c in range(self.n_classes)], axis=1)
        return np.argmax(votes, axis=1)


@dataclass(repr=False)
class FTopKMean(FHead):
    """kNN regression head: mean target of the k nearest points."""

    k: int
    targets: np.ndarray  # (m, n_out)

    def forward(self, x):
        idx = np.argsort(x, axis=1, kind="stable")[:, : self.k]
        return self.targets[idx].mean(axis=1)


@dataclass(repr=False)
class FOvoVote(FHead):
    n_classes: int

    def pairs(self):
        return list(itertools.combinations(range(self.n_classes), 2))

    def forward(self, x):
        votes = np.zeros((x.shape[0], self.n_classes), dtype=np.int64)
        for p, (i, j) in enumerate(self.pairs()):
            win_i = x[:, p] > 0
            votes[:, i] += win_i
            votes[:, j] += ~win_i
        return np.argmax(votes, axis=1)


@dataclass(repr=False)
class FOutput(FHead):
    def forward(self, x):
        return x


def run_float(ops, X, upto=None):
    x = np.asarray(X, dtype=np.float64)
    for op in ops[:upto]:
        x = op.forward(x)
    return x


# =====================================================================================
# quantized ops
# =====================================================================================


def _iv_mul(lo1, hi1, lo2, hi2):
    c = [lo1 * lo2, lo1 * hi2, hi1 * lo2, hi1 * hi2]
    return min(c), max(c)


class QOp:
    """Base for quantized ops. ``in_type``/``out_type`` are FixedTypes.
    Heads have ``out_type=None`` and return class indices (or values for QOutput)."""

    is_head = False
    in_type: FixedType
    out_type: FixedType | None

    def forward(self, c: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

    @property
    def n_out(self) -> int:
        raise NotImplementedError

    def describe(self) -> str:
        return f"{type(self).__name__}: {self.in_type} -> {self.out_type}"


def _arr(a):
    return np.asarray(a, dtype=np.int64)


@dataclass
class QAffine(QOp):
    """y = requant(sum_i W[o,i] * x[i] + b[o]).

    The product sum is exact at frac ``in_type.frac + w_frac`` (``acc_type``).
    If ``out_type`` is the acc type, no requant happens."""

    W: np.ndarray  # int codes (out, in)
    w_type: FixedType
    b: np.ndarray  # int codes at acc frac
    in_type: FixedType
    out_type: FixedType = None
    rounding: str = "RND"
    overflow: str = "SAT"
    acc_type: FixedType = None

    def __post_init__(self):
        self.W, self.b = _arr(self.W), _arr(self.b)
        lo, hi = self.acc_bounds()
        check_width(lo, hi, "affine accumulator")
        self.acc_type = type_for_code_range(lo, hi, self.in_type.frac + self.w_type.frac)
        if self.out_type is None:
            self.out_type = self.acc_type

    def acc_bounds(self):
        xl, xh = self.in_type.lo, self.in_type.hi
        # covers every partial sum of an adder tree, with or without the bias term
        lo = np.where(self.W >= 0, self.W * xl, self.W * xh).sum(1) + np.minimum(self.b, 0)
        hi = np.where(self.W >= 0, self.W * xh, self.W * xl).sum(1) + np.maximum(self.b, 0)
        return int(min(lo.min(), 0)), int(max(hi.max(), 0))

    @property
    def requantizes(self):
        return self.out_type != self.acc_type

    def accumulate(self, c):
        return c @ self.W.T + self.b

    def forward(self, c):
        a = self.accumulate(_arr(c))
        if not self.requantizes:
            return a
        return requant(a, self.acc_type.frac, self.out_type, self.rounding, self.overflow)

    @property
    def n_out(self):
        return self.W.shape[0]

    def describe(self):
        nz = int((self.W != 0).sum())
        return (
            f"QAffine {self.W.shape[1]}->{self.W.shape[0]} (nonzero weights {nz}): "
            f"x {self.in_type}, w {self.w_type}, acc {self.acc_type}, out {self.out_type}"
        )

    def to_dict(self):
        return dict(
            op="QAffine",
            W=self.W.tolist(),
            w_type=self.w_type.to_dict(),
            b=self.b.tolist(),
            in_type=self.in_type.to_dict(),
            out_type=self.out_type.to_dict(),
            rounding=self.rounding,
            overflow=self.overflow,
        )


@dataclass
class QRequant(QOp):
    in_type: FixedType
    out_type: FixedType
    n: int
    rounding: str = "RND"
    overflow: str = "SAT"
    relu: bool = False

    def forward(self, c):
        c = _arr(c)
        if self.relu:
            c = np.maximum(c, 0)
        return requant(c, self.in_type.frac, self.out_type, self.rounding, self.overflow)

    @property
    def n_out(self):
        return self.n

    def describe(self):
        relu = " +ReLU" if self.relu else ""
        return f"QRequant{relu} x{self.n}: {self.in_type} -> {self.out_type} ({self.rounding}/{self.overflow})"

    def to_dict(self):
        return dict(
            op="QRequant",
            in_type=self.in_type.to_dict(),
            out_type=self.out_type.to_dict(),
            n=self.n,
            rounding=self.rounding,
            overflow=self.overflow,
            relu=self.relu,
        )


@dataclass
class QReLU(QOp):
    in_type: FixedType
    n: int
    out_type: FixedType = None

    def __post_init__(self):
        self.out_type = (
            FixedType(max(1, self.in_type.width - (1 if self.in_type.signed else 0)), self.in_type.frac, False)
            if self.in_type.signed
            else self.in_type
        )

    def forward(self, c):
        return np.maximum(_arr(c), 0)

    @property
    def n_out(self):
        return self.n

    def to_dict(self):
        return dict(op="QReLU", in_type=self.in_type.to_dict(), n=self.n)


@dataclass
class QBinarize(QOp):
    t: np.ndarray  # threshold codes in in_type frac: out = c > t
    in_type: FixedType
    out_type: FixedType = None

    def __post_init__(self):
        self.t = _arr(self.t)
        self.out_type = FixedType(1, 0, False)

    def forward(self, c):
        return (_arr(c) > self.t).astype(np.int64)

    @property
    def n_out(self):
        return len(self.t)

    def to_dict(self):
        return dict(op="QBinarize", t=self.t.tolist(), in_type=self.in_type.to_dict())


@dataclass
class QPoly2(QOp):
    """Outputs [x (shifted to product frac), x_i*x_j ...], exact, then optional requant."""

    in_type: FixedType
    n_in: int
    mode: str = "diag"
    out_type: FixedType = None
    rounding: str = "RND"
    overflow: str = "SAT"
    prod_type: FixedType = None

    def __post_init__(self):
        lo, hi = self.in_type.lo, self.in_type.hi
        plo, phi = _iv_mul(lo, hi, lo, hi)
        if self.mode == "diag":
            plo = max(plo, 0)  # squares
        f = self.in_type.frac
        s = 1 << f  # x shifted to frac 2f
        lo2, hi2 = min(plo, lo * s), max(phi, hi * s)
        check_width(lo2, hi2, "poly2 product")
        self.prod_type = type_for_code_range(lo2, hi2, 2 * f)
        if self.out_type is None:
            self.out_type = self.prod_type

    def pairs(self):
        return FPoly2(self.mode).pairs(self.n_in)

    def forward(self, c):
        c = _arr(c)
        f = self.in_type.frac
        prods = [c[:, i] * c[:, j] for i, j in self.pairs()]
        y = np.hstack([c << np.int64(f), np.stack(prods, axis=1)])
        if self.out_type == self.prod_type:
            return y
        return requant(y, self.prod_type.frac, self.out_type, self.rounding, self.overflow)

    @property
    def n_out(self):
        return self.n_in + len(self.pairs())

    def to_dict(self):
        return dict(
            op="QPoly2",
            in_type=self.in_type.to_dict(),
            n_in=self.n_in,
            mode=self.mode,
            out_type=self.out_type.to_dict(),
            rounding=self.rounding,
            overflow=self.overflow,
        )


@dataclass
class QDistance(QOp):
    C: np.ndarray  # prototype codes, same frac as in_type
    in_type: FixedType
    metric: str = "l2sq"
    out_type: FixedType = None
    rounding: str = "RND"
    overflow: str = "SAT"
    acc_type: FixedType = None

    def __post_init__(self):
        self.C = _arr(self.C)
        n = self.C.shape[1]
        dmax = int(max(self.in_type.hi - self.C.min(), self.C.max() - self.in_type.lo))
        per = dmax * dmax if self.metric == "l2sq" else dmax
        hi = per * n
        check_width(0, hi, "distance accumulator")
        f = self.in_type.frac * (2 if self.metric == "l2sq" else 1)
        self.acc_type = type_for_code_range(0, hi, f)
        if self.out_type is None:
            self.out_type = self.acc_type

    def accumulate(self, c):
        d = _arr(c)[:, None, :] - self.C[None, :, :]
        return (d * d).sum(-1) if self.metric == "l2sq" else np.abs(d).sum(-1)

    def forward(self, c):
        a = self.accumulate(c)
        if self.out_type == self.acc_type:
            return a
        return requant(a, self.acc_type.frac, self.out_type, self.rounding, self.overflow)

    @property
    def n_out(self):
        return self.C.shape[0]

    def describe(self):
        return (
            f"QDistance {self.metric} {self.C.shape[1]}-dim x {self.C.shape[0]} prototypes: "
            f"x {self.in_type}, acc {self.acc_type}, out {self.out_type}"
        )

    def to_dict(self):
        return dict(
            op="QDistance",
            C=self.C.tolist(),
            in_type=self.in_type.to_dict(),
            metric=self.metric,
            out_type=self.out_type.to_dict(),
            rounding=self.rounding,
            overflow=self.overflow,
        )


@dataclass
class QLut(QOp):
    """Elementwise lookup table: out = table[c - in_type.lo]."""

    table: np.ndarray
    in_type: FixedType
    out_type: FixedType
    n: int
    kind: str = ""
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        self.table = _arr(self.table)
        assert len(self.table) == self.in_type.hi - self.in_type.lo + 1

    @classmethod
    def build(cls, kind, params, in_type, out_width, n, rounding="RND"):
        if in_type.width > 16:
            raise ValueError(f"LUT input width {in_type.width} too large (max 16 bits); lower lut_in_bits")
        codes = np.arange(in_type.lo, in_type.hi + 1, dtype=np.int64)
        vals = lut_function(kind, params)(in_type.to_float(codes))
        from .fixed import type_for_value_range

        out_type = type_for_value_range(vals.min(), vals.max(), out_width, signed=bool(vals.min() < 0))
        return cls(out_type.quantize(vals, rounding, "SAT"), in_type, out_type, n, kind, dict(params))

    def forward(self, c):
        return self.table[_arr(c) - self.in_type.lo]

    @property
    def n_out(self):
        return self.n

    def describe(self):
        return f"QLut {self.kind} x{self.n}: {self.in_type} -> {self.out_type} ({len(self.table)} entries)"

    def to_dict(self):
        return dict(
            op="QLut",
            table=self.table.tolist(),
            in_type=self.in_type.to_dict(),
            out_type=self.out_type.to_dict(),
            n=self.n,
            kind=self.kind,
            params=self.params,
        )


# ---- quantized heads ------------------------------------------------------------------
class QHead(QOp):
    is_head = True
    out_type = None


@dataclass
class QArgMax(QHead):
    in_type: FixedType
    n: int

    def forward(self, c):
        return np.argmax(_arr(c), axis=1)  # ties -> lowest index

    def to_dict(self):
        return dict(op="QArgMax", in_type=self.in_type.to_dict(), n=self.n)


@dataclass
class QArgMin(QHead):
    in_type: FixedType
    n: int
    proto_class: np.ndarray | None = None

    def forward(self, c):
        i = np.argmin(_arr(c), axis=1)
        return i if self.proto_class is None else _arr(self.proto_class)[i]

    def to_dict(self):
        return dict(
            op="QArgMin",
            in_type=self.in_type.to_dict(),
            n=self.n,
            proto_class=None if self.proto_class is None else _arr(self.proto_class).tolist(),
        )


@dataclass
class QThreshold(QHead):
    in_type: FixedType

    def forward(self, c):
        return (_arr(c)[:, 0] > 0).astype(np.int64)

    def to_dict(self):
        return dict(op="QThreshold", in_type=self.in_type.to_dict())


@dataclass
class QTopKVote(QHead):
    in_type: FixedType
    k: int
    proto_class: np.ndarray
    n_classes: int

    def forward(self, c):
        return FTopKVote(self.k, _arr(self.proto_class), self.n_classes).forward(_arr(c))

    def to_dict(self):
        return dict(
            op="QTopKVote",
            in_type=self.in_type.to_dict(),
            k=self.k,
            proto_class=_arr(self.proto_class).tolist(),
            n_classes=self.n_classes,
        )


@dataclass
class QTopKMean(QHead):
    """kNN regression: sum of k target codes (exact); value = sum / k."""

    in_type: FixedType
    k: int
    targets: np.ndarray  # (m, n_out) codes
    t_type: FixedType

    def forward(self, c):
        idx = np.argsort(_arr(c), axis=1, kind="stable")[:, : self.k]
        return _arr(self.targets)[idx].sum(axis=1)

    def to_dict(self):
        return dict(
            op="QTopKMean",
            in_type=self.in_type.to_dict(),
            k=self.k,
            targets=_arr(self.targets).tolist(),
            t_type=self.t_type.to_dict(),
        )


@dataclass
class QOvoVote(QHead):
    in_type: FixedType
    n_classes: int

    def forward(self, c):
        return FOvoVote(self.n_classes).forward(_arr(c))

    def to_dict(self):
        return dict(op="QOvoVote", in_type=self.in_type.to_dict(), n_classes=self.n_classes)


@dataclass
class QOutput(QHead):
    """Regression output: codes of in_type (dequantized by the host)."""

    in_type: FixedType
    n: int

    def forward(self, c):
        return _arr(c)

    def to_dict(self):
        return dict(op="QOutput", in_type=self.in_type.to_dict(), n=self.n)


_QOPS = {
    c.__name__: c
    for c in [
        QAffine,
        QRequant,
        QReLU,
        QBinarize,
        QPoly2,
        QDistance,
        QLut,
        QArgMax,
        QArgMin,
        QThreshold,
        QTopKVote,
        QTopKMean,
        QOvoVote,
        QOutput,
    ]
}


def qop_from_dict(d: dict) -> QOp:
    d = dict(d)
    cls = _QOPS[d.pop("op")]
    for k in list(d):
        if k.endswith("type") and isinstance(d[k], dict):
            d[k] = FixedType.from_dict(d[k])
    for k in ("W", "b", "C", "t", "table", "proto_class", "targets"):
        if k in d and d[k] is not None:
            d[k] = np.asarray(d[k], dtype=np.int64)
    return cls(**d)


# =====================================================================================
# quantized graph
# =====================================================================================


@dataclass
class QGraph:
    input_type: FixedType
    n_in: int
    ops: list
    task: str  # 'classify' | 'regress'
    labels: np.ndarray | None = None
    input_rounding: str = "RND"
    meta: dict = field(default_factory=dict)

    @property
    def head(self):
        return self.ops[-1]

    def quantize_input(self, X):
        return self.input_type.quantize(X, self.input_rounding, "SAT")

    def forward_codes(self, codes, upto=None):
        c = _arr(codes)
        for op in self.ops[:upto]:
            c = op.forward(c)
        return c

    def output_scale(self) -> float:
        h = self.head
        if isinstance(h, QOutput):
            return h.in_type.lsb
        if isinstance(h, QTopKMean):
            return h.t_type.lsb / h.k
        raise TypeError("not a regression head")

    def predict(self, X):
        out = self.forward_codes(self.quantize_input(X))
        if self.task == "classify":
            return self.labels[out]
        y = out * self.output_scale()
        return y[:, 0] if y.shape[1] == 1 and self.meta.get("y_1d", True) else y

    def decision_codes(self, X):
        """Tensor entering the head (integer codes)."""
        return self.forward_codes(self.quantize_input(X), upto=len(self.ops) - 1)

    def summary(self) -> str:
        lines = [f"QGraph task={self.task} input {self.n_in} x {self.input_type}"]
        for i, op in enumerate(self.ops):
            lines.append(f"  [{i}] {op.describe()}")
        return "\n".join(lines)

    def to_dict(self):
        return dict(
            input_type=self.input_type.to_dict(),
            n_in=self.n_in,
            task=self.task,
            labels=None if self.labels is None else np.asarray(self.labels).tolist(),
            input_rounding=self.input_rounding,
            meta=self.meta,
            ops=[op.to_dict() for op in self.ops],
        )

    @classmethod
    def from_dict(cls, d):
        return cls(
            FixedType.from_dict(d["input_type"]),
            d["n_in"],
            [qop_from_dict(o) for o in d["ops"]],
            d["task"],
            None if d["labels"] is None else np.asarray(d["labels"]),
            d.get("input_rounding", "RND"),
            d.get("meta", {}),
        )

"""C99 and Vitis/Vivado-HLS C++ code generation from a QGraph.

Both share one generator; they differ in tensor types (int64_t vs exact-width
ap_int) and in the helper that implements requantization.  The generated code
is bit-exact with ``QGraph.forward_codes``.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from ..fixed import FixedType
from ..ir import (
    FOvoVote,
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

_MODE = {"TRN": 0, "RND": 1, "RND_CONV": 2}
_OVF = {"SAT": 0, "WRAP": 1}

C_HELPERS = r"""
/* ---- qlearn fixed-point helpers (bit-exact with the Python emulator) ---- */
static inline int64_t ql_floor_shr(int64_t x, int s) {          /* floor(x / 2^s), s >= 0 */
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}
static inline int64_t ql_shift(int64_t x, int s, int mode) {    /* round(x / 2^s) */
    if (s <= 0) return x * ((int64_t)1 << (-s));
    if (mode == 0) return ql_floor_shr(x, s);
    if (mode == 1) return ql_floor_shr(x + ((int64_t)1 << (s - 1)), s);
    {
        int64_t q = ql_floor_shr(x, s);
        int64_t r = x - q * ((int64_t)1 << s);
        int64_t half = (int64_t)1 << (s - 1);
        return q + ((r > half) || (r == half && (q & 1)));
    }
}
static inline int64_t ql_overflow(int64_t x, int ovf, int64_t lo, int64_t hi, int w) {
    if (ovf == 0) return x < lo ? lo : (x > hi ? hi : x);
    {
        uint64_t m = ((uint64_t)1 << w);
        uint64_t u = ((uint64_t)(x - lo)) & (m - 1);
        return (int64_t)u + lo;
    }
}
static inline int64_t ql_requant(int64_t x, int s, int mode, int ovf, int64_t lo, int64_t hi, int w) {
    return ql_overflow(ql_shift(x, s, mode), ovf, lo, hi, w);
}
"""

HLS_HELPERS = r"""
#ifndef QLEARN_HLS_HELPERS_H
#define QLEARN_HLS_HELPERS_H
#include "ap_int.h"
/* All tensors are signed ap_int; an unsigned type of width w is held in ap_int<w+1>. */
template<int WO, int S, int MODE, int OVF, long long LO, long long HI, int OW, int WI>
ap_int<WO> ql_requant(ap_int<WI> x) {
#pragma HLS INLINE
    const int LS = S < 0 ? -S : 0;
    const int RS = S > 0 ? S : 0;
    ap_int<WI + LS + 2> z = x;
    if (S < 0) {
        z = z << LS;
    } else if (S > 0) {
        if (MODE == 1) {
            ap_int<WI + 2> h = 1;
            z = (z + (h << (RS - 1))) >> RS;
        } else if (MODE == 0) {
            z = z >> RS;
        } else {
            ap_int<WI + 2> q = z >> RS;
            ap_int<WI + 2> r = z - (q << RS);
            ap_int<WI + 2> h = 1;
            h = h << (RS - 1);
            z = q + ((r > h || (r == h && q[0] == 1)) ? 1 : 0);
        }
    }
    ap_int<WO> y;
    if (OVF == 0) {
        if (z < (ap_int<WI + LS + 2>)LO) y = LO;
        else if (z > (ap_int<WI + LS + 2>)HI) y = HI;
        else y = z;
    } else {
        ap_int<WI + LS + 2> d = z - (ap_int<WI + LS + 2>)LO;
        ap_uint<OW> u = d(OW - 1, 0);
        ap_int<WO> uu = u;
        y = uu + (ap_int<WO>)LO;
    }
    return y;
}
#endif
"""


def _lit(v: int) -> str:
    v = int(v)
    if v == -(1 << 63):
        return "INT64_MIN"
    return f"{v}LL" if abs(v) > 2**31 - 1 else str(v)


def _raw_width(t: FixedType) -> int:
    return t.width + (0 if t.signed else 1)


def _iw(n: int) -> int:
    return max(1, math.ceil(math.log2(max(n, 2)))) + 1


class _Gen:
    def __init__(self, g: QGraph, name: str, lang: str):
        assert lang in ("c", "hls")
        self.g, self.name, self.lang = g, name, lang
        self.consts: list[str] = []
        self.body: list[str] = []

    # ---- types ---------------------------------------------------------------------
    def ty(self, t: FixedType | int) -> str:
        if self.lang == "c":
            return "int64_t"
        w = t if isinstance(t, int) else _raw_width(t)
        return f"ap_int<{w}>"

    def cty(self, lo, hi) -> str:
        """type for a constant array with values in [lo, hi]."""
        if self.lang == "c":
            return "int32_t" if -(2**31) <= lo and hi < 2**31 else "int64_t"
        from ..fixed import bits_for_range

        w, s = bits_for_range(lo, hi)
        return f"ap_int<{w + (0 if s else 1)}>"

    def const_array(self, cname, arr):
        arr = np.asarray(arr, dtype=np.int64)
        lo, hi = (int(arr.min()), int(arr.max())) if arr.size else (0, 0)
        t = self.cty(lo, hi)
        dims = "".join(f"[{d}]" for d in arr.shape)

        def fmt(a):
            if a.ndim == 1:
                return "{" + ", ".join(_lit(v) for v in a) + "}"
            return "{\n  " + ",\n  ".join(fmt(r) for r in a) + "}"

        self.consts.append(f"static const {t} {cname}{dims} = {fmt(arr)};")

    def requant_expr(self, v: str, in_frac: int, in_t_width: int, out: FixedType, mode: str, ovf: str) -> str:
        s = in_frac - out.frac
        if self.lang == "c":
            return f"ql_requant({v}, {s}, {_MODE[mode]}, {_OVF[ovf]}, {_lit(out.lo)}, {_lit(out.hi)}, {out.width})"
        return (
            f"ql_requant<{_raw_width(out)}, {s}, {_MODE[mode]}, {_OVF[ovf]}, {_lit(out.lo)}, {_lit(out.hi)}, "
            f"{out.width}, {in_t_width}>({v})"
        )

    def unroll(self):
        return ["#pragma HLS UNROLL"] if self.lang == "hls" else []

    def decl(self, ty, name, n):
        self.body.append(f"{ty} {name}[{n}];")
        if self.lang == "hls":
            self.body.append(f"#pragma HLS ARRAY_PARTITION variable={name} complete")

    # ---- ops -----------------------------------------------------------------------
    def emit(self):
        g = self.g
        x = "x_in"
        for k, op in enumerate(g.ops):
            y = f"t{k}"
            B = self.body
            if isinstance(op, QAffine):
                self.const_array(f"W{k}", op.W)
                self.const_array(f"B{k}", op.b)
                no, ni = op.W.shape
                acc_t = self.ty(op.acc_type)
                self.decl(self.ty(op.out_type), y, no)
                B += [
                    f"for (int o = 0; o < {no}; o++) {{",
                    *self.unroll(),
                    f"  {acc_t} acc = B{k}[o];",
                    f"  for (int i = 0; i < {ni}; i++) {{",
                    *["  " + p for p in self.unroll()],
                    (
                        f"    acc += (int64_t)W{k}[o][i] * {x}[i];"
                        if self.lang == "c"
                        else f"    acc += W{k}[o][i] * {x}[i];"
                    ),
                    "  }",
                ]
                if op.requantizes:
                    B.append(
                        f"  {y}[o] = "
                        + self.requant_expr(
                            "acc", op.acc_type.frac, _raw_width(op.acc_type), op.out_type, op.rounding, op.overflow
                        )
                        + ";"
                    )
                else:
                    B.append(f"  {y}[o] = acc;")
                B.append("}")
            elif isinstance(op, QRequant):
                self.decl(self.ty(op.out_type), y, op.n)
                v = f"{x}[i]"
                if op.relu:
                    v = f"({x}[i] > 0 ? {x}[i] : ({self.ty(op.in_type)})0)"
                    if self.lang == "c":
                        v = f"({x}[i] > 0 ? {x}[i] : 0)"
                B += [
                    f"for (int i = 0; i < {op.n}; i++) {{",
                    *self.unroll(),
                    f"  {y}[i] = "
                    + self.requant_expr(
                        v, op.in_type.frac, _raw_width(op.in_type), op.out_type, op.rounding, op.overflow
                    )
                    + ";",
                    "}",
                ]
            elif isinstance(op, QReLU):
                self.decl(self.ty(op.out_type), y, op.n)
                B += [
                    f"for (int i = 0; i < {op.n}; i++) {{",
                    *self.unroll(),
                    f"  {y}[i] = {x}[i] > 0 ? {x}[i] : 0;"
                    if self.lang == "c"
                    else f"  {y}[i] = {x}[i] > 0 ? ({self.ty(op.out_type)}){x}[i] : ({self.ty(op.out_type)})0;",
                    "}",
                ]
            elif isinstance(op, QBinarize):
                self.const_array(f"T{k}", op.t)
                self.decl(self.ty(op.out_type), y, len(op.t))
                B += [
                    f"for (int i = 0; i < {len(op.t)}; i++) {{",
                    *self.unroll(),
                    f"  {y}[i] = ({x}[i] > T{k}[i]) ? 1 : 0;",
                    "}",
                ]
            elif isinstance(op, QPoly2):
                pairs = np.array(op.pairs(), dtype=np.int64)
                self.const_array(f"P{k}", pairs)
                n, npairs = op.n_in, len(pairs)
                pt = self.ty(op.prod_type)
                self.decl(self.ty(op.out_type), y, op.n_out)
                f = op.in_type.frac
                conv = (
                    (lambda v: v)
                    if op.out_type == op.prod_type
                    else (
                        lambda v, op=op: self.requant_expr(
                            v, op.prod_type.frac, _raw_width(op.prod_type), op.out_type, op.rounding, op.overflow
                        )
                    )
                )
                shift = f"({pt}){x}[i] * ({pt}){_lit(1 << f)}" if f >= 0 else None
                if f < 0:
                    raise NotImplementedError("negative input frac in Poly2")
                B += [
                    f"for (int i = 0; i < {n}; i++) {{",
                    *self.unroll(),
                    f"  {pt} v = {shift};",
                    f"  {y}[i] = {conv('v')};",
                    "}",
                    f"for (int p = 0; p < {npairs}; p++) {{",
                    *self.unroll(),
                    f"  {pt} v = ({pt}){x}[P{k}[p][0]] * ({pt}){x}[P{k}[p][1]];",
                    f"  {y}[{n} + p] = {conv('v')};",
                    "}",
                ]
            elif isinstance(op, QDistance):
                self.const_array(f"C{k}", op.C)
                m, n = op.C.shape
                at = self.ty(op.acc_type)
                dt = self.ty(op.in_type.width + 2)
                self.decl(self.ty(op.out_type), y, m)
                term = "d * d" if op.metric == "l2sq" else "(d < 0 ? -d : d)"
                if self.lang == "hls":
                    term = f"({at})d * ({at})d" if op.metric == "l2sq" else f"(d < 0 ? ({at})(-d) : ({at})d)"
                B += [
                    f"for (int j = 0; j < {m}; j++) {{",
                    *self.unroll(),
                    f"  {at} acc = 0;",
                    f"  for (int i = 0; i < {n}; i++) {{",
                    *["  " + p for p in self.unroll()],
                    f"    {dt} d = ({dt}){x}[i] - ({dt})C{k}[j][i];",
                    f"    acc += {term};",
                    "  }",
                ]
                if op.out_type != op.acc_type:
                    B.append(
                        f"  {y}[j] = "
                        + self.requant_expr(
                            "acc", op.acc_type.frac, _raw_width(op.acc_type), op.out_type, op.rounding, op.overflow
                        )
                        + ";"
                    )
                else:
                    B.append(f"  {y}[j] = acc;")
                B.append("}")
            elif isinstance(op, QLut):
                self.const_array(f"L{k}", op.table)
                self.decl(self.ty(op.out_type), y, op.n)
                B += [
                    f"for (int i = 0; i < {op.n}; i++) {{",
                    *self.unroll(),
                    f"  {y}[i] = L{k}[(int)({x}[i] - ({_lit(op.in_type.lo)}))];",
                    "}",
                ]
            elif op.is_head:
                self.emit_head(k, op, x)
                return
            x = y

    def emit_head(self, k, op, x):
        B = self.body
        if isinstance(op, (QArgMax, QArgMin)):
            cmp = ">" if isinstance(op, QArgMax) else "<"
            B += [
                "int best = 0;",
                f"for (int i = 1; i < {op.n}; i++) {{",
                *self.unroll(),
                f"  if ({x}[i] {cmp} {x}[best]) best = i;",
                "}",
            ]
            if isinstance(op, QArgMin) and op.proto_class is not None:
                self.const_array(f"PC{k}", op.proto_class)
                B.append(f"return PC{k}[best];" if self.lang == "c" else f"*y_out = PC{k}[best];")
            else:
                B.append("return best;" if self.lang == "c" else "*y_out = best;")
        elif isinstance(op, QThreshold):
            B.append(f"return {x}[0] > 0 ? 1 : 0;" if self.lang == "c" else f"*y_out = {x}[0] > 0 ? 1 : 0;")
        elif isinstance(op, QOvoVote):
            K = op.n_classes
            pairs = np.array(FOvoVote(K).pairs(), dtype=np.int64)
            self.const_array(f"OV{k}", pairs)
            self.decl("int", "votes", K)
            B += [
                f"for (int c = 0; c < {K}; c++) {{",
                *self.unroll(),
                "  votes[c] = 0;",
                "}",
                f"for (int p = 0; p < {len(pairs)}; p++) {{",
                *self.unroll(),
                f"  if ({x}[p] > 0) votes[OV{k}[p][0]]++; else votes[OV{k}[p][1]]++;",
                "}",
                "int best = 0;",
                f"for (int c = 1; c < {K}; c++) {{",
                *self.unroll(),
                "  if (votes[c] > votes[best]) best = c;",
                "}",
                "return best;" if self.lang == "c" else "*y_out = best;",
            ]
        elif isinstance(op, (QTopKVote, QTopKMean)):
            m = len(op.proto_class) if isinstance(op, QTopKVote) else len(op.targets)
            self.decl("int", "used", m)
            B += [f"for (int j = 0; j < {m}; j++) {{", *self.unroll(), "  used[j] = 0;", "}"]
            if isinstance(op, QTopKVote):
                self.const_array(f"PC{k}", op.proto_class)
                self.decl("int", "votes", op.n_classes)
                B += [f"for (int c = 0; c < {op.n_classes}; c++) {{", *self.unroll(), "  votes[c] = 0;", "}"]
            else:
                self.const_array(f"YT{k}", op.targets)
                nout = op.targets.shape[1]
                at = self.ty(64) if self.lang == "hls" else "int64_t"
                self.decl(at, "ysum", nout)
                B += [f"for (int o = 0; o < {nout}; o++) {{", *self.unroll(), "  ysum[o] = 0;", "}"]
            B += [
                f"for (int r = 0; r < {op.k}; r++) {{",
                *self.unroll(),
                "  int best = -1;",
                f"  for (int j = 0; j < {m}; j++) {{",
                *["  " + p for p in self.unroll()],
                f"    if (!used[j] && (best < 0 || {x}[j] < {x}[best])) best = j;",
                "  }",
                "  used[best] = 1;",
            ]
            if isinstance(op, QTopKVote):
                B += [
                    f"  votes[PC{k}[best]]++;",
                    "}",
                    "int bc = 0;",
                    f"for (int c = 1; c < {op.n_classes}; c++) {{",
                    *self.unroll(),
                    "  if (votes[c] > votes[bc]) bc = c;",
                    "}",
                    "return bc;" if self.lang == "c" else "*y_out = bc;",
                ]
            else:
                B += [
                    f"  for (int o = 0; o < {nout}; o++) ysum[o] += YT{k}[best][o];",
                    "}",
                    f"for (int o = 0; o < {nout}; o++) y_out[o] = ysum[o];",
                ]
        elif isinstance(op, QOutput):
            B += [f"for (int o = 0; o < {op.n}; o++) {{", *self.unroll(), f"  y_out[o] = {x}[o];", "}"]
        else:
            raise NotImplementedError(type(op).__name__)


def _out_info(g: QGraph):
    h = g.head
    if g.task == "classify":
        return None
    if isinstance(h, QOutput):
        return h.n, h.in_type
    if isinstance(h, QTopKMean):
        return h.targets.shape[1], None
    raise TypeError(h)


def _meta(g: QGraph, name):
    return {
        "name": name,
        "task": g.task,
        "n_in": g.n_in,
        "input_type": str(g.input_type),
        "input_frac": g.input_type.frac,
        "input_rounding": g.input_rounding,
        "labels": None if g.labels is None else [x.item() if hasattr(x, "item") else x for x in g.labels],
        "output_scale": None if g.task == "classify" else g.output_scale(),
    }


def write_c(g: QGraph, out_dir: str, name: str = "qmodel") -> dict:
    """Write ``<name>.h`` / ``<name>.c`` (C99, no libc needed except stdint)."""
    os.makedirs(out_dir, exist_ok=True)
    gen = _Gen(g, name, "c")
    gen.emit()
    oi = _out_info(g)
    t = g.input_type
    if oi is None:
        sig = f"int {name}_predict(const int32_t x_in[{g.n_in}])"
    else:
        sig = f"void {name}_predict(const int32_t x_in[{g.n_in}], int64_t y_out[{oi[0]}])"
    qsig = f"void {name}_quantize_input(const double x[{g.n_in}], int32_t codes[{g.n_in}])"
    h = [
        f"/* generated by qlearn: {name} */",
        f"#ifndef {name.upper()}_H",
        f"#define {name.upper()}_H",
        "#include <stdint.h>",
        f"#define {name.upper()}_N_IN {g.n_in}",
        f"/* input codes: {t} (value = code * 2^-{t.frac}) */",
    ]
    if oi is not None:
        h += [
            f"#define {name.upper()}_N_OUT {oi[0]}",
            f"#define {name.upper()}_OUTPUT_SCALE {g.output_scale()!r} /* y = code * scale */",
        ]
    else:
        h += [f"#define {name.upper()}_N_CLASSES {len(g.labels)}"]
    h += [sig + ";", qsig + ";", "#endif", ""]
    rnd = {"RND": "floor(v + 0.5)", "TRN": "floor(v)", "RND_CONV": "nearbyint(v)"}[g.input_rounding]
    c = [
        f"/* generated by qlearn: {name} */",
        "#include <math.h>",
        f'#include "{name}.h"',
        C_HELPERS,
        *gen.consts,
        "",
        qsig + " {",
        f"  for (int i = 0; i < {g.n_in}; i++) {{",
        f"    double v = ldexp(x[i], {t.frac});",
        f"    double c = {rnd};",
        f"    if (c < {t.lo}.0) c = {t.lo}.0; if (c > {t.hi}.0) c = {t.hi}.0;",
        "    codes[i] = (int32_t)c;",
        "  }",
        "}",
        "",
        sig + " {",
        *["  " + l for l in gen.body],
        "}",
        "",
    ]
    paths = {
        "header": os.path.join(out_dir, f"{name}.h"),
        "source": os.path.join(out_dir, f"{name}.c"),
        "meta": os.path.join(out_dir, f"{name}.json"),
    }
    open(paths["header"], "w").write("\n".join(h))
    open(paths["source"], "w").write("\n".join(c))
    json.dump(_meta(g, name), open(paths["meta"], "w"), indent=1)
    return paths


def write_hls(g: QGraph, out_dir: str, name: str = "qmodel", ii: int = 1) -> dict:
    """Write a Vitis/Vivado HLS C++ top function ``<name>`` plus helpers and a Tcl script."""
    os.makedirs(out_dir, exist_ok=True)
    gen = _Gen(g, name, "hls")
    gen.emit()
    t = g.input_type
    in_t = f"ap_int<{_raw_width(t)}>"
    oi = _out_info(g)
    if oi is None:
        ow = max(1, math.ceil(math.log2(max(len(g.labels), 2))))
        out_decl = f"ap_uint<{ow}> *y_out"
        out_typedef = f"typedef ap_uint<{ow}> {name}_out_t;"
    else:
        h = g.head
        ot = f"ap_int<{_raw_width(h.in_type)}>" if isinstance(h, QOutput) else "ap_int<64>"
        out_decl = f"{ot} y_out[{oi[0]}]"
        out_typedef = f"typedef {ot} {name}_out_t;"
    sig = f"void {name}(const {in_t} x_in[{g.n_in}], {out_decl})"
    hdr = [
        f"// generated by qlearn: {name}",
        f"#ifndef {name.upper()}_H",
        f"#define {name.upper()}_H",
        '#include "ap_int.h"',
        f"#define {name.upper()}_N_IN {g.n_in}",
        f"typedef {in_t} {name}_in_t; // input {t}: value = code * 2^-{t.frac}",
        out_typedef,
        sig + ";",
        "#endif",
        "",
    ]
    body = [
        f"// generated by qlearn: {name}",
        f'#include "{name}.h"',
        '#include "qlearn_hls.h"',
        *gen.consts,
        "",
        sig + " {",
        f"#pragma HLS PIPELINE II={ii}",
        "#pragma HLS ARRAY_PARTITION variable=x_in complete",
    ]
    if oi is not None:
        body.append("#pragma HLS ARRAY_PARTITION variable=y_out complete")
    body += ["  " + l for l in gen.body] + ["}", ""]
    paths = {
        "header": os.path.join(out_dir, f"{name}.h"),
        "source": os.path.join(out_dir, f"{name}.cpp"),
        "helpers": os.path.join(out_dir, "qlearn_hls.h"),
        "tcl": os.path.join(out_dir, "build.tcl"),
        "meta": os.path.join(out_dir, f"{name}.json"),
    }
    open(paths["header"], "w").write("\n".join(hdr))
    open(paths["source"], "w").write("\n".join(body))
    open(paths["helpers"], "w").write(HLS_HELPERS)
    open(paths["tcl"], "w").write(
        f"# vitis_hls -f build.tcl\nopen_project -reset {name}_prj\nset_top {name}\n"
        f"add_files {name}.cpp\nopen_solution -reset sol1\nset_part {{xcvu9p-flgb2104-2-e}}\n"
        f"create_clock -period 4 -name default\ncsynth_design\nexit\n"
    )
    json.dump(_meta(g, name), open(paths["meta"], "w"), indent=1)
    return paths

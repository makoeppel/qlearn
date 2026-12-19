"""Fixed-point types and bit-exact integer arithmetic.

A value v of type FixedType(width, frac, signed) is stored as an integer code c
with v = c * 2**-frac.  All arithmetic in qlearn's emulator is done on these
integer codes with numpy int64, so it is bit-exact with the generated C, HLS
and VHDL as long as every intermediate fits in 62 bits (checked).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ROUNDING_MODES = ("RND", "TRN", "RND_CONV")  # half-up, floor, half-even
OVERFLOW_MODES = ("SAT", "WRAP")
MAX_WIDTH = 62


@dataclass(frozen=True)
class FixedType:
    """Fixed-point type: a value is stored as an integer code ``c`` with value ``c * 2**-frac``.

    The equivalent HLS type is ``ap_fixed<width, width - frac>`` (signed) or ``ap_ufixed<width, width - frac>``
    (unsigned). ``frac`` may be negative or larger than ``width``.

    Args:
        width: Total number of bits (at most 62).
        frac: Number of fractional bits.
        signed: Two's-complement signed (default) or unsigned.

    Example:
        >>> FixedType.parse("ap_fixed<16,6>")
        FixedType(width=16, frac=10, signed=True)
    """

    width: int
    frac: int
    signed: bool = True

    def __post_init__(self):
        if self.width < 1:
            raise ValueError("width must be >= 1")
        if self.width > MAX_WIDTH:
            raise ValueError(f"width {self.width} exceeds {MAX_WIDTH} bits supported by the emulator")

    # ---- convenience constructors -------------------------------------------------
    @classmethod
    def ap_fixed(cls, width: int, integer: int) -> FixedType:
        return cls(width, width - integer, True)

    @classmethod
    def ap_ufixed(cls, width: int, integer: int) -> FixedType:
        return cls(width, width - integer, False)

    @classmethod
    def parse(cls, s: str) -> FixedType:
        """Parse 'ap_fixed<16,6>' / 'ap_ufixed<8,3>' / 'ap_int<8>' / 'ap_uint<4>'."""
        s = s.replace(" ", "")
        name, args = s.split("<", 1)
        args = [int(a) for a in args.rstrip(">").split(",")[:2]]
        if name == "ap_fixed":
            return cls.ap_fixed(args[0], args[1])
        if name == "ap_ufixed":
            return cls.ap_ufixed(args[0], args[1])
        if name == "ap_int":
            return cls(args[0], 0, True)
        if name == "ap_uint":
            return cls(args[0], 0, False)
        raise ValueError(f"cannot parse fixed type {s!r}")

    # ---- properties --------------------------------------------------------------
    @property
    def integer(self) -> int:
        """Integer bits incl. sign bit (ap_fixed convention)."""
        return self.width - self.frac

    @property
    def lo(self) -> int:
        return -(1 << (self.width - 1)) if self.signed else 0

    @property
    def hi(self) -> int:
        return (1 << (self.width - 1)) - 1 if self.signed else (1 << self.width) - 1

    @property
    def lsb(self) -> float:
        return 2.0**-self.frac

    @property
    def min_value(self) -> float:
        return self.lo * self.lsb

    @property
    def max_value(self) -> float:
        return self.hi * self.lsb

    def __str__(self):
        n = "ap_fixed" if self.signed else "ap_ufixed"
        return f"{n}<{self.width},{self.integer}>"

    def to_dict(self):
        return {"width": self.width, "frac": self.frac, "signed": self.signed}

    @classmethod
    def from_dict(cls, d):
        return cls(int(d["width"]), int(d["frac"]), bool(d["signed"]))

    # ---- conversions --------------------------------------------------------------
    def quantize(self, x, rounding: str = "RND", overflow: str = "SAT") -> np.ndarray:
        """Float -> integer codes."""
        v = np.asarray(x, dtype=np.float64) * (2.0**self.frac)
        if rounding == "RND":
            c = np.floor(v + 0.5)
        elif rounding == "TRN":
            c = np.floor(v)
        elif rounding == "RND_CONV":
            c = np.rint(v)
        else:
            raise ValueError(rounding)
        c = np.clip(c, -(2.0**62), 2.0**62).astype(np.int64)
        return apply_overflow(c, self, overflow)

    def to_float(self, codes) -> np.ndarray:
        return np.asarray(codes, dtype=np.float64) * self.lsb


def bits_for_range(lo: int, hi: int) -> tuple[int, bool]:
    """Minimal (width, signed) whose code range contains [lo, hi]."""
    lo, hi = int(lo), int(hi)
    if lo >= 0:
        return max(1, int(hi).bit_length()), False
    w = max(int(hi).bit_length(), int(-lo - 1).bit_length()) + 1
    return max(w, 1), True


def type_for_code_range(lo: int, hi: int, frac: int) -> FixedType:
    w, s = bits_for_range(lo, hi)
    return FixedType(w, frac, s)


def type_for_value_range(
    vmin: float, vmax: float, width: int, signed: bool | None = None, headroom: int = 0
) -> FixedType:
    """Choose a type of total ``width`` with the fewest integer bits covering [vmin, vmax]."""
    vmin, vmax = float(vmin), float(vmax)
    if signed is None:
        signed = vmin < 0
    m = max(abs(vmin), abs(vmax), 1e-300)
    # need hi * 2^-f >= m  with hi = 2^(w-s) - 1   ->   integer part bits
    ib = math.floor(math.log2(m)) + 1  # bits left of the binary point (magnitude)
    ib += headroom
    integer = ib + (1 if signed else 0)
    t = FixedType(width, width - integer, signed)
    # grow if rounding at the top still overflows
    while t.max_value < vmax or t.min_value > vmin:
        integer += 1
        t = FixedType(width, width - integer, signed)
    return t


def apply_overflow(c: np.ndarray, t: FixedType, overflow: str = "SAT") -> np.ndarray:
    c = np.asarray(c, dtype=np.int64)
    if overflow == "SAT":
        return np.clip(c, t.lo, t.hi)
    if overflow == "WRAP":
        m = np.int64(1) << np.int64(t.width)
        return ((c - t.lo) % m) + t.lo
    raise ValueError(overflow)


def shift_round(c: np.ndarray, s: int, rounding: str) -> np.ndarray:
    """Return round(c / 2**s) for integer codes, s may be <= 0 (exact left shift)."""
    c = np.asarray(c, dtype=np.int64)
    if s <= 0:
        return c << np.int64(-s)
    if rounding == "TRN":
        return c >> np.int64(s)
    if rounding == "RND":
        return (c + (np.int64(1) << np.int64(s - 1))) >> np.int64(s)
    if rounding == "RND_CONV":
        q = c >> np.int64(s)
        r = c - (q << np.int64(s))
        half = np.int64(1) << np.int64(s - 1)
        return q + ((r > half) | ((r == half) & ((q & 1) == 1))).astype(np.int64)
    raise ValueError(rounding)


def requant(c: np.ndarray, frac_in: int, t_out: FixedType, rounding="RND", overflow="SAT") -> np.ndarray:
    return apply_overflow(shift_round(c, frac_in - t_out.frac, rounding), t_out, overflow)


def check_width(lo: int, hi: int, what: str = "value"):
    w, _ = bits_for_range(lo, hi)
    if w > MAX_WIDTH:
        raise OverflowError(
            f"{what} needs {w} bits, more than the {MAX_WIDTH} the emulator supports; "
            "reduce input/weight/activation widths"
        )
    return w

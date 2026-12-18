import numpy as np
import pytest
from qlearn.fixed import FixedType, requant, shift_round, apply_overflow, type_for_value_range


def test_parse_and_props():
    t = FixedType.parse("ap_fixed<16,6>")
    assert (t.width, t.frac, t.signed) == (16, 10, True)
    assert t.lo == -32768 and t.hi == 32767
    u = FixedType.parse("ap_ufixed<8,3>")
    assert (u.lo, u.hi, u.frac) == (0, 255, 5)
    assert str(t) == "ap_fixed<16,6>" and str(u) == "ap_ufixed<8,3>"


@pytest.mark.parametrize("mode", ["RND", "TRN", "RND_CONV"])
def test_shift_round_matches_float(mode):
    c = np.arange(-1000, 1000)
    for s in range(1, 6):
        v = c / 2.0 ** s
        ref = {"RND": np.floor(v + 0.5), "TRN": np.floor(v), "RND_CONV": np.rint(v)}[mode]
        assert np.array_equal(shift_round(c, s, mode), ref.astype(np.int64))
    assert np.array_equal(shift_round(c, -3, mode), c * 8)


def test_overflow():
    t = FixedType(4, 0, True)
    c = np.arange(-20, 20)
    assert np.array_equal(apply_overflow(c, t, "SAT"), np.clip(c, -8, 7))
    w = apply_overflow(c, t, "WRAP")
    assert np.array_equal(w, ((c + 8) % 16) - 8)
    u = FixedType(4, 0, False)
    assert np.array_equal(apply_overflow(c, u, "WRAP"), c % 16)


def test_quantize_float_and_type_for_range():
    t = type_for_value_range(-3.2, 5.7, 12)
    assert t.min_value <= -3.2 and t.max_value >= 5.7
    x = np.linspace(-3, 5, 101)
    assert np.max(np.abs(t.to_float(t.quantize(x)) - x)) <= t.lsb / 2 + 1e-12


def test_requant_frac_change():
    t_out = FixedType(8, 2, True)
    c = np.array([0, 3, 4, 5, 6, -5, -6, 1000])          # frac 3
    r = requant(c, 3, t_out, "RND", "SAT")
    assert list(r) == [0, 2, 2, 3, 3, -2, -3, 127]

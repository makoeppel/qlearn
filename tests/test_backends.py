"""Generated C / HLS / VHDL must be bit-exact with the Python emulator."""
import numpy as np
import pytest
from conftest import CASES, CASE_IDS, fitted, has_ghdl, has_gcc, has_ap_headers
from qlearn import quantize, fold, lower, QConfig
from qlearn.backends.harness import run_generated

CFGS = {
    "default": QConfig(input_bits=12, weight_bits=6, act_bits=14),
    # exotic modes; inputs are scaled up at test time so saturation / wrapping actually happens
    "wrap_conv": QConfig(input_bits=10, weight_bits=5, act_bits=8, rounding="RND_CONV", overflow="WRAP"),
    "trn_sat": QConfig(input_bits=10, weight_bits=4, act_bits=7, rounding="TRN", overflow="SAT"),
}


def graph(case, cfg):
    est, X, y = fitted(case)
    g = quantize(fold(lower(est)), X, CFGS[cfg])
    Xt = X[:120] * (1.0 if cfg == "default" else 1.7)
    return g, g.quantize_input(Xt)


@pytest.mark.skipif(not has_gcc, reason="gcc missing")
@pytest.mark.parametrize("cfg", list(CFGS))
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_c_bit_exact(case, cfg):
    g, codes = graph(case, cfg)
    ref = g.forward_codes(codes)
    out = run_generated(g, codes, "c")
    assert np.array_equal(out.reshape(ref.shape), ref)


HLS_CASES = [c for c in CASES if c[0].split("-")[-1] in
             ("logreg", "gnb", "qda", "nc_l1", "knn5", "svc_rbf", "nusvc", "bnb", "rff", "poly2", "svr", "knnr", "mnb")]


@pytest.mark.skipif(not has_ap_headers(), reason="ap_int.h not found (install hls4ml or set QLEARN_AP_INCLUDE)")
@pytest.mark.parametrize("cfg", list(CFGS))
@pytest.mark.parametrize("case", HLS_CASES, ids=[c[0] for c in HLS_CASES])
def test_hls_bit_exact(case, cfg):
    g, codes = graph(case, cfg)
    ref = g.forward_codes(codes)
    out = run_generated(g, codes, "hls")
    assert np.array_equal(out.reshape(ref.shape), ref)


VHDL_CASES = [c for c in CASES if not any(k in c[0] for k in ("knn5", "knn3", "-knnr"))] + \
             [c for c in CASES if c[0] == "reg-knnr1"]


@pytest.mark.skipif(not has_ghdl, reason="ghdl missing")
@pytest.mark.parametrize("cfg", ["default", "wrap_conv"])
@pytest.mark.parametrize("case", VHDL_CASES, ids=[c[0] for c in VHDL_CASES])
def test_vhdl_bit_exact(case, cfg):
    from qlearn.backends.vhdl import run_ghdl
    g, codes = graph(case, cfg)
    codes = codes[:40]
    ref = g.forward_codes(codes)
    out = run_ghdl(g, codes)
    assert np.array_equal(out.reshape(ref.shape), ref)


@pytest.mark.skipif(not has_ghdl, reason="ghdl missing")
def test_vhdl_knn_k_gt_1_not_implemented():
    from qlearn.backends.vhdl import write_vhdl
    case = [c for c in CASES if c[0] == "bin-knn5"][0]
    g, _ = graph(case, "default")
    with pytest.raises(NotImplementedError):
        write_vhdl(g, "/tmp/qlearn_knn5")

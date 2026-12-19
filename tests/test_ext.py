"""External adapters. Each test is skipped when its package is missing.
hgq2 and qkeras-v3 cannot share an environment (hgq2 ships its own 'qkeras')."""
import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from qlearn.ext import available

AV = available()


@pytest.fixture(scope="module")
def data3():
    return make_classification(900, 8, n_informative=5, n_redundant=0, n_classes=3, n_clusters_per_class=1,
                               random_state=0)


@pytest.mark.skipif(not AV["conifer"], reason="conifer not installed")
@pytest.mark.parametrize("kind", ["gb_bin", "gb_multi", "rf_bin", "rf_multi", "gbr", "rfr"])
def test_conifer_tree_models(kind, data3, tmp_path):
    from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier, GradientBoostingRegressor,
                                  RandomForestRegressor)
    from qlearn.ext.conifer import ConiferModel, env_check
    if not env_check()["ok"]:
        pytest.skip("conifer C++ headers missing")
    X3, y3 = data3
    X2, y2 = make_classification(900, 8, n_informative=5, n_redundant=0, random_state=1)
    Xr, yr = make_regression(600, 6, noise=1, random_state=0)
    est, X, y = {"gb_bin": (GradientBoostingClassifier(n_estimators=15), X2, y2),
                 "gb_multi": (GradientBoostingClassifier(n_estimators=15), X3, y3),
                 "rf_bin": (RandomForestClassifier(10, max_depth=5, random_state=0), X2, y2),
                 "rf_multi": (RandomForestClassifier(10, max_depth=5, random_state=0), X3, y3),
                 "gbr": (GradientBoostingRegressor(n_estimators=20), Xr, yr),
                 "rfr": (RandomForestRegressor(10, max_depth=6, random_state=0), Xr, yr)}[kind]
    m = ConiferModel(est, input_type="ap_fixed<14,6>", score_type="ap_fixed<22,10>").fit(X, y)
    pf = m.estimator_.predict(m._qx(X))
    if m.classes_ is not None:
        assert np.mean(m.predict(X) == pf) > 0.98
    else:
        assert np.max(np.abs(m.predict(X) - pf)) < 0.05 * np.std(yr)
    m.export("vhdl", str(tmp_path / "vhdl"))
    assert m.cost().luts > 0


@pytest.mark.skipif(not (AV["hgq2"] and AV["hls4ml"]), reason="hgq2/hls4ml not installed")
def test_hgq2_bit_exact_with_hls4ml(data3):
    from qlearn.ext.hgq2 import HGQ2Classifier
    X, y = data3
    m = HGQ2Classifier(hidden=(12,), input_type="ap_fixed<12,4>", epochs=10).fit(X, y)
    assert m.score(X, y) > 0.5 and m.ebops_ > 0
    assert m.verify(X, 100)


@pytest.mark.skipif(AV["qkeras"] != "qkeras-v3", reason="qkeras-v3 not installed (or replaced by hgq2's shim)")
def test_qkeras_v3_lowering_bit_exact(data3, tmp_path):
    from qlearn.ext.qkeras_v3 import QKerasClassifier
    from qlearn.backends.harness import run_generated
    X, y = data3
    m = QKerasClassifier(hidden=(12,), input_type="ap_fixed<12,4>", epochs=10).fit(X, y)
    # integer graph logits equal the Keras logits exactly
    z = np.asarray(m.model_.predict(m._qx(X), verbose=0))
    head_in = m.graph_.ops[-1].in_type
    assert np.array_equal(m.graph_.decision_codes(X) * head_in.lsb, z.astype(np.float64))
    codes = m.graph_.quantize_input(X[:80])
    assert np.array_equal(run_generated(m.graph_, codes, "c"), m.graph_.forward_codes(codes))


def _qkeras_hls4ml_ready():
    if AV["qkeras"] != "qkeras-v3" or not AV["hls4ml"]:
        return False
    from qlearn.ext.qkeras_v3 import hls4ml_supports_qkeras_v3, hls4ml_backend_ok
    return hls4ml_supports_qkeras_v3() and hls4ml_backend_ok()


@pytest.mark.skipif(not _qkeras_hls4ml_ready(),
                    reason="needs qkeras-v3 and an hls4ml with the qkeras-v3 converter that handles this Keras backend")
@pytest.mark.parametrize("weight_bits", [6, 10])
def test_qkeras_v3_hls4ml_path(weight_bits, data3, tmp_path):
    from qlearn.ext.qkeras_v3 import QKerasClassifier
    X, y = data3
    m = QKerasClassifier(hidden=(12,), input_type="ap_fixed<12,4>", weight_bits=weight_bits, epochs=5).fit(X, y)
    # hls4ml C++ == Keras == qlearn integer graph, bit for bit
    assert m.verify_hls4ml(X, 200)
    est = m.hls4ml_estimate()
    assert set(est["layers"]) == {l.name for l in m.model_.layers if type(l).__name__ == "QDense"}
    assert est["mults"] == 8 * 12 + 12 * 3
    # hls4ml's DSP estimator maps < 9-bit weights to LUTs
    assert (est["dsps"] == 0) == (weight_bits < 9)
    c, q = m.cost(), m.cost(source="qlearn")
    assert c.dsps == est["dsps"] and c.ffs == est["ffs"]
    assert (c.luts < q.luts) if est["dsps"] else (c.luts == q.luts)
    paths = m.export("hls4ml", str(tmp_path / "prj"))
    assert (tmp_path / "prj" / "firmware").exists() and paths["project"]


@pytest.mark.skipif(not _qkeras_hls4ml_ready(), reason="needs qkeras-v3 and an hls4ml with the qkeras-v3 converter")
@pytest.mark.parametrize("io_type,strategy,rf", [("io_parallel", "Latency", 1), ("io_parallel", "Resource", 4),
                                                 ("io_stream", "Latency", 1), ("io_stream", "Resource", 2)])
def test_formula_estimates_match_hls4ml(io_type, strategy, rf, data3, monkeypatch):
    """The TensorFlow-free re-implementation must give hls4ml's numbers (runs where hls4ml's estimators import)."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("keras_tuner")
    import builtins
    from qlearn.ext import qkeras_v3 as qk
    X, y = data3
    m = qk.QKerasClassifier(hidden=(12,), input_type="ap_fixed<12,4>", weight_bits=10, epochs=2).fit(X, y)
    hm = m.to_hls4ml(io_type=io_type, strategy=strategy, reuse_factor=rf)
    ref = qk.hls4ml_estimate(m.model_, m._t(), hls_model=hm, io_type=io_type, strategy=strategy, reuse_factor=rf)
    assert ref["estimator"] == "hls4ml"
    real_import = builtins.__import__

    def no_estimators(name, *a, **k):
        if name.startswith("hls4ml.optimization"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_estimators)
    alt = qk.hls4ml_estimate(m.model_, m._t(), hls_model=hm, io_type=io_type, strategy=strategy, reuse_factor=rf)
    assert alt["estimator"].startswith("hls4ml formulas")
    assert alt["layers"] == ref["layers"]

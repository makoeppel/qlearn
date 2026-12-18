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

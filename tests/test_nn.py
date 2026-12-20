"""Quantized networks (qlearn.nn) and the network families of the search.

The spec tests need nothing beyond numpy; ``from_keras`` needs Keras; the flavor tests are skipped unless
qkeras-v3 (and hls4ml with its Keras-3 QKeras converter) or HGQ2 (and hls4ml) is installed. qkeras-v3 and
HGQ2 cannot share an environment, so each CI job runs one half."""

import importlib.util
import math

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

import qlearn
from qlearn.ext import available
from qlearn.nn import LayerSpec, NetSpec, NotSupportedLayer, cnn, mlp
from qlearn.nn.spec import output_size

AV = available()
HAS_QK = AV["qkeras"] == "qkeras-v3"
HAS_HGQ = bool(AV["hgq2"] and AV["hls4ml"])
HAS_KERAS = importlib.util.find_spec("keras") is not None


def _qk_hls4ml_ready():
    if not (HAS_QK and AV["hls4ml"]):
        return False
    from qlearn.ext.qkeras_v3 import hls4ml_backend_ok, hls4ml_supports_qkeras_v3

    return hls4ml_supports_qkeras_v3() and hls4ml_backend_ok()


@pytest.fixture(scope="module")
def data3():
    return make_classification(
        600, 8, n_informative=5, n_redundant=0, n_classes=3, n_clusters_per_class=1, random_state=0
    )


@pytest.fixture(scope="module")
def images():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 8, 8, 1))
    y = (X[:, 2:6, 2:6, 0].mean((1, 2)) > 0).astype(int)
    return X, y


# =====================================================================================
# spec (no framework)
# =====================================================================================
def test_spec_merges_activations_and_linear_output():
    s = NetSpec(
        [
            LayerSpec("dense", units=8),
            LayerSpec("activation", activation="relu"),
            LayerSpec("dense", units=4, activation="relu"),
            LayerSpec("activation", activation="relu"),
        ]
    )
    assert [l.kind for l in s.layers] == ["dense", "dense"]
    assert s.layers[0].cfg["activation"] == "relu"
    assert s.layers[-1].cfg["activation"] == "linear"  # outputs are logits
    assert s.weighted == [0, 1] and s.hidden == [0]


def test_spec_scaling_and_output():
    s = mlp((16, 8), n_out=1).with_output(5)
    assert s.layers[-1].width == 5
    t = s.scaled([0.5, 2.0])
    assert [l.width for l in t.layers] == [8, 16, 5]
    assert [l.width for l in s.scaled(0.25).layers] == [4, 2, 5]
    with pytest.raises(ValueError):
        s.scaled([1.0])
    assert t.describe() == "D8r-D16r-D5"


def test_spec_rejects_unsupported():
    with pytest.raises(NotSupportedLayer):
        LayerSpec("lstm", units=4)
    with pytest.raises(NotSupportedLayer):
        LayerSpec("dense", units=4, activation="tanh")
    with pytest.raises(NotSupportedLayer):
        NetSpec([LayerSpec("flatten")])


@pytest.mark.parametrize("shape", [(8, 8, 1), (12, 3), (5, 5, 2)])
def test_cnn_template_shapes(shape):
    s = cnn(shape, filters=(4, 8), n_out=3)
    outs = output_size(s, shape)
    assert outs[-1] == (3,)
    assert all(min(o) >= 1 for o in outs)
    assert s.layers[0].kind == f"conv{len(shape) - 1}d"


# =====================================================================================
# reading Keras models
# =====================================================================================
@pytest.mark.skipif(not HAS_KERAS, reason="keras not installed")
def test_from_keras_float_model():
    import keras

    m = keras.Sequential(
        [
            keras.Input((8, 8, 1)),
            keras.layers.Conv2D(4, 3),
            keras.layers.BatchNormalization(),
            keras.layers.ReLU(),
            keras.layers.MaxPooling2D(),
            keras.layers.Flatten(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(10, activation="softmax"),
        ]
    )
    s = qlearn.nn.from_keras(m)
    assert s.input_shape == (8, 8, 1)
    assert [l.kind for l in s.layers] == ["conv2d", "batchnorm", "maxpool2d", "flatten", "dense", "dense"]
    assert s.layers[1].cfg["activation"] == "relu"  # ReLU folded into the batchnorm before it
    assert s.layers[-1].cfg["activation"] == "linear"  # softmax dropped
    assert s.layers[0].cfg["kernel_size"] == (3, 3)


@pytest.mark.skipif(not HAS_KERAS, reason="keras not installed")
def test_from_keras_rejects_unsupported():
    import keras

    bad_act = keras.Sequential([keras.Input((4,)), keras.layers.Dense(4, activation="tanh"), keras.layers.Dense(2)])
    with pytest.raises(NotSupportedLayer, match="tanh"):
        qlearn.nn.from_keras(bad_act)
    bad_layer = keras.Sequential([keras.Input((5, 3)), keras.layers.LSTM(4), keras.layers.Dense(2)])
    with pytest.raises(NotSupportedLayer, match="LSTM"):
        qlearn.nn.from_keras(bad_layer)


# =====================================================================================
# search plumbing (no framework)
# =====================================================================================
def test_spatial_inputs_need_network_families(images):
    X, y = images
    with pytest.raises(ValueError, match="feature vectors"):
        qlearn.search(X, y, families=["logreg"], n_trials=1, verbose=False)
    if not (HAS_QK or HAS_HGQ):
        with pytest.raises(ValueError, match="qkeras-v3 or HGQ2"):
            qlearn.search(X, y, n_trials=1, verbose=False)


def test_network_families_registered():
    for f in ("qkeras_net", "hgq2_net"):
        assert qlearn.FAMILIES[f]["task"] == "any" and qlearn.FAMILIES[f]["inputs"] == "any"
    assert "qkeras_net" in qlearn.list_families("regress", available_only=False)
    assert "logreg" not in qlearn.list_families("classify", available_only=False, inputs="any")


@pytest.mark.skipif(HAS_QK or HAS_HGQ, reason="a network framework is installed")
def test_autoquantize_needs_a_framework(data3):
    X, y = data3
    with pytest.raises(ImportError):
        qlearn.autoquantize(None, X, y)


# =====================================================================================
# qkeras-v3
# =====================================================================================
needs_qk = pytest.mark.skipif(not HAS_QK, reason="qkeras-v3 not installed (or replaced by hgq2's shim)")


@needs_qk
def test_qkeras_per_layer_quantizers_and_lowering(data3, tmp_path):
    from qlearn.backends.harness import run_generated
    from qlearn.nn import QNetClassifier

    X, y = data3
    quant = [dict(weight_bits=4, act_bits=6, act_integer=2), dict(weight_bits=6, act_bits=8), dict(weight_bits=5)]
    m = QNetClassifier("qkeras", spec=mlp((12, 6)), input_type="ap_fixed<12,4>", quant=quant, epochs=8).fit(X, y)
    dense = [l for l in m.model_.layers if type(l).__name__ == "QDense"]
    acts = [l for l in m.model_.layers if type(l).__name__ == "QActivation"]
    assert [d.kernel_quantizer_internal.bits for d in dense] == [4, 6, 5]
    assert [a.activation.bits for a in acts] == [6, 8]
    # dense qkeras nets lower to qlearn's graph: predictions bit-exact with Keras and with generated C
    assert m.graph_ is not None
    z = m._raw(X)
    assert np.array_equal(m.predict(X), m.classes_[np.argmax(z, 1)])
    codes = m.graph_.quantize_input(X[:50])
    assert np.array_equal(run_generated(m.graph_, codes, "c"), m.graph_.forward_codes(codes))
    paths = m.export("c", str(tmp_path / "c"))
    assert paths and (tmp_path / "c").exists()


@needs_qk
def test_qkeras_cost_is_ebops(data3):
    from qlearn.nn import QNetClassifier
    from qlearn.nn.cost import _np

    X, y = data3
    m = QNetClassifier(
        "qkeras",
        spec=mlp((6,)),
        input_type="ap_fixed<10,4>",
        quant=[dict(weight_bits=4, act_bits=5), dict(weight_bits=12)],
        bias_bits=8,
        epochs=3,
    ).fit(X, y)
    d0, d1 = [l for l in m.model_.layers if type(l).__name__ == "QDense"]
    nz0 = np.count_nonzero(_np(d0.kernel_quantizer_internal(d0.kernel)))
    nz1 = np.count_nonzero(_np(d1.kernel_quantizer_internal(d1.kernel)))
    c = m.cost()
    # layer 0: 4-bit weights x 10-bit inputs on LUTs (+ bias bits); layer 1: 12-bit weights -> DSPs
    assert c.detail[0]["ebops"] == nz0 * 4 * 10 + 8 * 6
    assert c.dsps == nz1
    assert c.detail[1]["ebops"] == 8 * 3
    assert c.latency == (1 + math.ceil(math.log2(9))) + (1 + math.ceil(math.log2(7)))


@needs_qk
def test_qkeras_conv_with_batchnorm(images):
    import keras

    from qlearn.nn import QNetClassifier

    X, y = images
    km = keras.Sequential(
        [
            keras.Input((8, 8, 1)),
            keras.layers.Conv2D(4, 3),
            keras.layers.BatchNormalization(),
            keras.layers.ReLU(),
            keras.layers.MaxPooling2D(),
            keras.layers.Flatten(),
            keras.layers.Dense(2, activation="softmax"),
        ]
    )
    m = QNetClassifier("qkeras", spec=km, input_type="ap_fixed<10,3>", epochs=3).fit(X, y)
    assert type(m.model_.layers[0]).__name__ == "QConv2DBatchnorm"
    assert m.graph_ is None
    c = m.cost()
    assert c.luts > 0 and c.detail[0]["op"] == m.model_.layers[0].name
    if _qk_hls4ml_ready():
        assert m.verify(X, 40)


@needs_qk
def test_qkeras_regressor(tmp_path):
    from qlearn.nn import QNetRegressor

    X, y = make_regression(400, 5, noise=1, random_state=0)
    y = y / np.std(y)
    m = QNetRegressor("qkeras", spec=mlp((12,)), epochs=40).fit(X, y)
    assert m.score(X, y) > 0.6
    assert np.array_equal(m.predict(X), m._raw(X)[:, 0])


@needs_qk
@pytest.mark.skipif(not _qk_hls4ml_ready(), reason="needs hls4ml with the qkeras-v3 converter")
def test_qkeras_net_hls4ml(data3, tmp_path):
    from qlearn.nn import QNetClassifier

    X, y = data3
    m = QNetClassifier("qkeras", spec=mlp((8,)), input_type="ap_fixed<12,4>", epochs=3).fit(X, y)
    assert m.verify(X, 100)
    assert m.export("hls4ml", str(tmp_path / "prj"))["project"]
    assert (tmp_path / "prj" / "firmware").exists()


@needs_qk
def test_qkeras_search_and_autoquantize(data3, images):
    import keras

    X, y = data3
    km = keras.Sequential(
        [keras.Input((8,)), keras.layers.Dense(10, activation="relu"), keras.layers.Dense(3, activation="softmax")]
    )
    res = qlearn.autoquantize(
        km, X, y, n_trials=3, nn_epochs=3, verbose=False, input_type="ap_fixed<12,4>", use_optuna=False
    )
    assert len(res.ok) == 3 and {c.family for c in res.ok} == {"qkeras_net"}
    for c in res.ok:
        assert {"width0", "wbits0", "abits0", "aint0", "wbits1"} <= set(c.params)
        assert c.model.spec_.layers[0].width == max(1, round(10 * c.params["width0"]))
    space = qlearn.nn.NetSpace(granularity="model", width_factors=None)
    res = qlearn.search(
        X, y, model=km, nn_space=space, families=["qkeras_net"], n_trials=2, nn_epochs=2, verbose=False,
        use_optuna=False,
    )  # fmt: skip
    assert all(set(c.params) == {"wbits", "abits", "aint"} for c in res.ok)
    Xi, yi = images
    res = qlearn.search(Xi, yi, n_trials=2, nn_epochs=2, verbose=False, use_optuna=False)
    assert res.ok and all(c.family in qlearn.list_families(inputs="any") for c in res.ok)
    assert all("blocks" in c.params for c in res.ok if c.family == "qkeras_net")


# =====================================================================================
# HGQ2
# =====================================================================================
needs_hgq = pytest.mark.skipif(not HAS_HGQ, reason="hgq2/hls4ml not installed")


@needs_hgq
def test_hgq2_dense_cost_and_bit_exact(data3):
    from qlearn.nn import QNetClassifier

    X, y = data3
    m = QNetClassifier("hgq2", spec=mlp((12, 6)), input_type="ap_fixed<12,4>", epochs=6, beta0=1e-6).fit(X, y)
    c = m.cost()
    # the shared EBOPs model agrees with HGQ2's own count up to the zero weights it leaves out
    assert 0.75 * m.ebops_ <= c.luts + 50 * c.dsps <= 1.05 * m.ebops_
    assert m.verify(X, 100)


@needs_hgq
def test_hgq2_conv_bit_exact(images):
    from qlearn.nn import QNetClassifier

    X, y = images
    m = QNetClassifier("hgq2", spec=cnn((8, 8, 1), filters=(3,), dense=(6,)), input_type="ap_fixed<10,3>", epochs=3)
    m.fit(X, y)
    assert 0.75 * m.ebops_ <= m.cost().luts + 50 * m.cost().dsps <= 1.05 * m.ebops_
    assert m.verify(X, 40)


@needs_hgq
def test_hgq2_search_and_autoquantize(data3, images):
    import keras

    X, y = data3
    km = keras.Sequential(
        [keras.Input((8,)), keras.layers.Dense(10, activation="relu"), keras.layers.Dense(3, activation="softmax")]
    )
    res = qlearn.autoquantize(km, X, y, n_trials=2, nn_epochs=2, verbose=False, use_optuna=False)
    assert {c.family for c in res.ok} == {"hgq2_net"}
    assert all({"beta0", "beta_ramp", "wbits0", "afrac0", "width0"} <= set(c.params) for c in res.ok)
    Xr, yr = make_regression(300, 5, noise=1, random_state=0)
    res = qlearn.search(Xr, yr, families=["hgq2_net"], n_trials=1, nn_epochs=2, verbose=False, use_optuna=False)
    assert isinstance(res.ok[0].model, qlearn.nn.QNetRegressor)
    Xi, yi = images
    res = qlearn.search(Xi, yi, families=["hgq2_net"], n_trials=1, nn_epochs=1, verbose=False, use_optuna=False)
    assert res.ok[0].model.spec_.layers[0].kind == "conv2d"

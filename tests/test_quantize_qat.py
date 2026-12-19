import numpy as np
import pytest
from conftest import CASE_IDS, CASES, fitted

from qlearn import QATConfig, QConfig, QModel, fold, lower, quantize


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_high_precision_ptq_matches_float(case):
    est, X, y = fitted(case)
    g = quantize(
        fold(lower(est)), X, QConfig(input_bits=18, weight_bits=16, act_bits=20, lut_in_bits=14, lut_out_bits=16)
    )
    p, ps = g.predict(X), est.predict(X)
    if g.task == "regress":
        assert np.sqrt(np.mean((p - ps) ** 2)) / np.std(ps) < 0.02
    else:
        assert np.mean(p == ps) >= 0.97


@pytest.mark.parametrize("case", CASES[:8], ids=CASE_IDS[:8])
def test_graph_json_roundtrip(case, tmp_path):
    est, X, y = fitted(case)
    qm = QModel.from_fitted(est, X, y, QConfig(weight_bits=6))
    path = tmp_path / "g.json"
    qm.save(path)
    g2 = QModel.load_graph(path)
    assert np.array_equal(g2.predict(X), qm.predict(X))


@pytest.mark.parametrize("name", ["logreg", "lda", "gnb", "svc_rbf", "linsvc"])
def test_qat_improves_low_bit_models(name):
    from sklearn.datasets import make_classification
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    est = {
        "logreg": LogisticRegression(max_iter=1000),
        "lda": LinearDiscriminantAnalysis(),
        "gnb": GaussianNB(),
        "svc_rbf": SVC(C=3),
        "linsvc": LinearSVC(),
    }[name]
    X, y = make_classification(
        2000, 8, n_informative=6, n_redundant=0, n_classes=3, n_clusters_per_class=1, random_state=3
    )
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
    cfg = QConfig(input_bits=10, weight_bits=3, act_bits=10)
    ptq = QModel(make_pipeline(StandardScaler(), est), cfg).fit(Xtr, ytr)
    qat = QModel(make_pipeline(StandardScaler(), est), cfg, qat=QATConfig(epochs=40, greedy_passes=0)).fit(Xtr, ytr)
    assert qat.qat_report_["score_after"] >= qat.qat_report_["score_before"]
    assert qat.score(Xte, yte) >= ptq.score(Xte, yte) - 0.02


def test_regression_qat():
    from sklearn.datasets import make_regression
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = make_regression(1000, 6, noise=5, random_state=0)
    cfg = QConfig(input_bits=10, weight_bits=3)
    ptq = QModel(make_pipeline(StandardScaler(), Ridge()), cfg).fit(X, y)
    qat = QModel(make_pipeline(StandardScaler(), Ridge()), cfg, qat=QATConfig(epochs=60)).fit(X, y)
    assert qat.score(X, y) >= ptq.score(X, y) - 1e-3

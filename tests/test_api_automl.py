import os

import numpy as np
import pytest
from conftest import has_gcc, has_ghdl
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import qlearn
from qlearn import QConfig, QModel, search


@pytest.fixture(scope="module")
def clf_data():
    return make_classification(
        800, 6, n_informative=4, n_redundant=0, n_classes=3, n_clusters_per_class=1, random_state=0
    )


def test_qmodel_end_to_end(clf_data, tmp_path):
    X, y = clf_data
    qm = QModel(
        make_pipeline(StandardScaler(), LogisticRegression()),
        QConfig(input_type="ap_fixed<12,4>", weight_bits=5),
        qat=True,
    ).fit(X, y)
    assert qm.score(X, y) > 0.7
    assert set(qm.classes_) == set(np.unique(y))
    for be in ("c", "hls", "vhdl", "json"):
        paths = qm.export(be, str(tmp_path / be))
        assert all(os.path.exists(p) for p in paths.values())
    assert "QAffine" in qm.summary()
    c = qm.cost()
    assert c.luts > 0 and c.latency > 0
    backends = tuple(b for b, ok in (("c", has_gcc), ("vhdl", has_ghdl)) if ok)
    assert all(qm.verify(X, backends, n=50).values())


def test_cost_calibration(clf_data):
    X, y = clf_data
    gs = [
        QModel(make_pipeline(StandardScaler(), LogisticRegression()), QConfig(weight_bits=w)).fit(X, y).graph_
        for w in (4, 8)
    ]
    est = [qlearn.estimate(g).luts for g in gs]
    p = qlearn.CostParams.fit(gs, [2 * e for e in est])
    assert abs(p.lut_scale - 2.0) < 1e-6


def _non_dominated(res):
    f = qlearn.automl.COST_METRICS[res.cost_metric]
    front = res.pareto
    for a in front:
        for b in front:
            if a is not b:
                assert not (
                    b.score >= a.score and f(b.cost) <= f(a.cost) and (b.score > a.score or f(b.cost) < f(a.cost))
                )
    return front


def test_search_random_classify(clf_data):
    X, y = clf_data
    res = search(
        X,
        y,
        input_type="ap_fixed<12,4>",
        families=["logreg", "gnb", "centroid", "lda"],
        n_trials=12,
        qat_epochs=10,
        use_optuna=False,
        verbose=False,
        budget={"luts": 50000},
    )
    assert len(res.ok) >= 10
    front = _non_dominated(res)
    assert front and res.best() is not None
    assert "family" in res.table()


def test_search_optuna_regress():
    pytest.importorskip("optuna")
    X, y = make_regression(500, 5, noise=2, random_state=0)
    res = search(
        X,
        y,
        input_type="ap_fixed<14,6>",
        families=["ridge", "poly2_ridge", "rff_ridge"],
        n_trials=10,
        qat_epochs=10,
        verbose=False,
    )
    assert res.task == "regress" and len(res.ok) >= 8
    _non_dominated(res)

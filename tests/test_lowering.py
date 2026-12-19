import numpy as np
import pytest
from conftest import CASE_IDS, CASES, fitted

from qlearn.ir import FAffine
from qlearn.lower import NotSupported, fold, lower


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_float_lowering_is_exact(case):
    est, X, y = fitted(case)
    fm = fold(lower(est))
    p, ps = fm.predict(X), est.predict(X)
    if fm.task == "regress":
        np.testing.assert_allclose(p, ps, rtol=1e-6, atol=1e-6)
    else:
        assert np.array_equal(p, ps)


def test_folding_collapses_affines():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.random.default_rng(0).normal(size=(200, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    p = make_pipeline(StandardScaler(), PCA(3), LogisticRegression()).fit(X, y)
    fm = fold(lower(p))
    assert sum(isinstance(o, FAffine) for o in fm.ops) == 1


def test_unsupported_raises():
    from sklearn.tree import DecisionTreeClassifier

    X = np.random.default_rng(0).normal(size=(50, 3))
    m = DecisionTreeClassifier().fit(X, X[:, 0] > 0)
    with pytest.raises(NotSupported):
        lower(m)

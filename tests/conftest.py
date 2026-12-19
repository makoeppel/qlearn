import shutil
import warnings

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")


def data():
    Xb, yb = make_classification(500, 6, n_informative=4, n_redundant=0, random_state=1)
    Xm, ym = make_classification(
        500, 6, n_informative=4, n_redundant=0, n_classes=4, n_clusters_per_class=1, random_state=2
    )
    Xr, yr = make_regression(400, 5, noise=3, random_state=0)
    return (Xb, yb), (Xm, ym), (Xr, yr)


def model_cases():
    """(id, estimator, X, y) for every natively supported model family."""
    from sklearn.cluster import KMeans
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.linear_model import (
        Lasso,
        LinearRegression,
        LogisticRegression,
        Perceptron,
        Ridge,
        RidgeClassifier,
        SGDClassifier,
    )
    from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestCentroid
    from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR, NuSVC

    (Xb, yb), (Xm, ym), (Xr, yr) = data()

    def S(m):
        return make_pipeline(StandardScaler(), m)

    cases = []
    for tag, X, y in (("bin", Xb, yb), ("multi", Xm, ym)):
        for nm, m in [
            ("logreg", LogisticRegression(max_iter=500)),
            ("linsvc", LinearSVC()),
            ("ridgec", RidgeClassifier()),
            ("sgd", SGDClassifier(random_state=0)),
            ("perc", Perceptron()),
            ("lda", LinearDiscriminantAnalysis()),
            ("gnb", GaussianNB()),
            ("qda", QuadraticDiscriminantAnalysis(reg_param=0.01)),
            ("nc", NearestCentroid()),
            ("nc_l1", NearestCentroid(metric="manhattan")),
            ("knn1", KNeighborsClassifier(1)),
            ("knn5", KNeighborsClassifier(5)),
            ("knn3_l1", KNeighborsClassifier(3, p=1)),
            ("svc_rbf", SVC()),
            ("svc_lin", SVC(kernel="linear")),
            ("svc_poly", SVC(kernel="poly", degree=2)),
            ("nusvc", NuSVC()),
            ("bnb", BernoulliNB(binarize=0.0)),
        ]:
            cases.append((f"{tag}-{nm}", S(m), X, y))
        cases.append(
            (f"{tag}-pca_logreg", make_pipeline(StandardScaler(), PCA(4, whiten=True), LogisticRegression()), X, y)
        )
        cases.append(
            (
                f"{tag}-rff",
                make_pipeline(MinMaxScaler(), RBFSampler(n_components=30, random_state=0), LogisticRegression()),
                X,
                y,
            )
        )
        cases.append(
            (
                f"{tag}-poly2",
                make_pipeline(StandardScaler(), PolynomialFeatures(2), LogisticRegression(max_iter=2000)),
                X,
                y,
            )
        )
    Xc = np.abs(Xm * 3).round()
    cases += [
        ("mnb", MultinomialNB(), Xc, ym),
        ("cnb", ComplementNB(), Xc, ym),
        ("kmeans", KMeans(5, n_init=3, random_state=0), Xm, None),
    ]
    for nm, m in [
        ("linreg", LinearRegression()),
        ("ridge", Ridge()),
        ("lasso", Lasso(0.1)),
        ("svr", SVR(C=50)),
        ("knnr", KNeighborsRegressor(4)),
        ("knnr1", KNeighborsRegressor(1)),
        ("linsvr", LinearSVR(max_iter=5000)),
    ]:
        cases.append((f"reg-{nm}", S(m), Xr, yr))
    return cases


CASES = model_cases()
CASE_IDS = [c[0] for c in CASES]


def fitted(case):
    _, est, X, y = case
    est.fit(X, y) if y is not None else est.fit(X)
    return est, X, y


has_ghdl = shutil.which("ghdl") is not None
has_gcc = shutil.which("gcc") is not None


def has_ap_headers():
    from qlearn.backends.harness import find_ap_include

    return find_ap_include() is not None

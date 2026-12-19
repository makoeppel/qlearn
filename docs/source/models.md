# Supported models

| Kind | Estimators |
|---|---|
| Linear classifiers | LogisticRegression(CV), LinearSVC, RidgeClassifier(CV), SGDClassifier, Perceptron, PassiveAggressiveClassifier, LinearDiscriminantAnalysis |
| Linear regressors | LinearRegression, Ridge(CV), Lasso(CV), ElasticNet(CV), SGDRegressor, BayesianRidge, ARDRegression, HuberRegressor, LinearSVR, Lars, LassoLars, TheilSenRegressor, OrthogonalMatchingPursuit, QuantileRegressor, PassiveAggressiveRegressor, TweedieRegressor(power=0) |
| Probabilistic | GaussianNB, MultinomialNB, ComplementNB, BernoulliNB, QuadraticDiscriminantAnalysis |
| Prototype | NearestCentroid (euclidean / manhattan), KMeans, MiniBatchKMeans, BisectingKMeans (`predict`), KNeighborsClassifier / KNeighborsRegressor (uniform weights, L1 / L2) |
| Kernel | SVC / NuSVC (linear, rbf, poly, sigmoid; binary and one-vs-one), SVR / NuSVR (linear, rbf) |
| Transformers | StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, PCA (with whitening), IncrementalPCA, TruncatedSVD, Binarizer, PolynomialFeatures(degree=2), RBFSampler |

{func}`qlearn.supported_estimators` returns the same lists. Any other estimator raises
{class}`qlearn.NotSupported`, which names the adapter to use instead: tree ensembles go through conifer,
neural networks through HGQ2 or qkeras-v3 ({doc}`adapters`).

## Backend coverage

All ops are supported by the emulator, C99 and HLS backends. The VHDL backend implements every op except
kNN with *k* > 1 (`k = 1` is supported for classification and regression).

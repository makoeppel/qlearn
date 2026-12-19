# Hardware-aware search

{func}`qlearn.search` samples a model family, its hyperparameters and its bit widths, trains the
candidate, scores it *bit-exactly* on validation data, estimates its cost, and returns the Pareto front
of score versus cost.

```python
res = qlearn.search(
    X,
    y,
    input_type="ap_fixed<12,4>",  # shared by every candidate
    families=["logreg", "gnb", "qda", "svc_rbf", "conifer_gbdt"],
    n_trials=80,
    budget={"luts": 5000, "dsps": 0, "latency": 12},
    cost_metric="lut_eq",  # LUT + 50 x DSP; or luts, dsps, brams, latency, ffs
)
print(res.table())  # the Pareto front
res.best(luts=2000)  # best feasible candidate under an extra limit
res.to_dataframe()  # every candidate (needs pandas)
```

With optuna installed, the search uses its NSGA-II sampler with the budget as a constraint; otherwise it
samples at random. {func}`qlearn.list_families` lists the families available for a task, including the
external ones whose packages are installed.

## Custom families

A family is a function that takes an optuna-style trial and a context and returns an unfitted model with
`fit`, `score` and `cost()`:

```python
from qlearn import family, QModel, QConfig
from sklearn.linear_model import RidgeClassifier


@family("ridge_clf")
def ridge_clf(trial, ctx):
    alpha = trial.suggest_float("alpha", 1e-3, 1e2, log=True)
    bits = trial.suggest_int("weight_bits", 2, 10)
    return QModel(RidgeClassifier(alpha=alpha), QConfig(input_type=ctx.input_type, weight_bits=bits))
```

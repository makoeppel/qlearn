# Hardware-aware search

{func}`qlearn.search` is qlearn's AutoML entry point: give it a task (training data, the firmware input
type and a resource budget) and it looks for the best quantized model to solve it. It samples a model
family, its hyperparameters and its bit widths, trains the candidate, scores it *bit-exactly* on validation
data, estimates its cost, and returns the Pareto front of score versus cost.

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

## Families

| Family | Model | Needs |
|---|---|---|
| `logreg`, `linsvc`, `lda`, `gnb`, `qda`, `poly2`, `centroid`, `svc_rbf`, `rff`, `knn` (classification); `ridge`, `poly2_ridge`, `svr_rbf`, `rff_ridge` (regression) | qlearn's native quantized sklearn models | - |
| `conifer_gbdt`, `conifer_rf`, `conifer_gbdt_reg` | boosted trees and forests | conifer |
| `qkeras_net` | qkeras-v3 network, per-layer bit widths and layer widths searched | qkeras-v3 |
| `hgq2_net` | HGQ2 network, learned bit widths; regularization and layer widths searched | HGQ2, hls4ml |
| `qkeras_mlp`, `hgq2_mlp`, `hgq2_mlp_reg` | the earlier fixed MLP adapters; not searched unless named | qkeras-v3 / HGQ2 |

`knn` and `conifer_rf` are only searched when named. The network families search MLP templates, CNN
templates for inputs with spatial axes (`(n, length, channels)` or `(n, height, width, channels)`, which
only the network families accept), or the architecture of a model you pass with `model=`; see
{doc}`networks` and {func}`qlearn.autoquantize`.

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

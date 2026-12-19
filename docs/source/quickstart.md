# Quickstart

## Quantize one model

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from qlearn import QModel, QConfig, QATConfig

X, y = make_classification(
    3000, 10, n_informative=6, n_redundant=0, n_classes=3, n_clusters_per_class=1, random_state=3
)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

qm = QModel(
    make_pipeline(StandardScaler(), GaussianNB()),
    QConfig(input_type="ap_fixed<10,4>", weight_bits=3, act_bits=10),
    qat=QATConfig(epochs=60),
).fit(X_train, y_train)

print(qm.score(X_test, y_test))  # accuracy of the bit-exact integer model
print(qm.summary())  # the quantized graph, its types and the estimated cost
```

`QModel.fit` trains the float pipeline, lowers it, folds the scaler into the quadratic form of the naive
Bayes model, quantizes it to the requested widths and fine-tunes the last layer with QAT.
`QModel.predict` then runs the integer emulator, which is bit-exact with every backend.

## Export firmware

```python
qm.export("vhdl", "fw_vhdl/")  # qlearn_pkg.vhd, qmodel.vhd, qmodel_tb.vhd, qmodel.json
qm.export("hls", "fw_hls/")  # qmodel.cpp/.h, qlearn_hls.h, build.tcl
qm.export("c", "fw_c/")  # qmodel.c/.h for microcontrollers
qm.verify(X_test, ("c", "hls", "vhdl"))  # {'c': True, 'hls': True, 'vhdl': True}
```

The `.json` file next to each export holds the class labels, the input type and, for regression, the
output scale.

## Search for the best model under a budget

```python
import qlearn

res = qlearn.search(X, y, input_type="ap_fixed<12,4>", n_trials=60, budget={"luts": 20000, "latency": 20})
print(res.table())  # Pareto front of score versus LUT-equivalents
best = res.best(luts=3000)  # best feasible model under 3000 LUTs
best.model.export("vhdl", "fw/")
```

The full scripts are in the repository's
[examples folder](https://github.com/makoeppel/qlearn/tree/main/examples).

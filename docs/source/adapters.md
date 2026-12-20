# Adapters to external tools

## conifer: tree ensembles

{class}`qlearn.ext.conifer.ConiferModel` wraps GradientBoosting, RandomForest and ExtraTrees classifiers
and regressors (and xgboost models). It trains on inputs already quantized to the firmware type, so every
threshold is exact in firmware; only the leaf scores are rounded, and conifer's C++ backend emulates that
bit-exactly. qlearn writes conifer's ensemble description itself, because conifer's own scikit-learn
converter has no regressors and scores forests differently from scikit-learn.

```python
from sklearn.ensemble import GradientBoostingClassifier
from qlearn.ext.conifer import ConiferModel

m = ConiferModel(
    GradientBoostingClassifier(n_estimators=30, max_depth=3), input_type="ap_fixed<14,6>", score_type="ap_fixed<18,8>"
).fit(X, y)
m.export("vhdl", "fw_bdt/")  # or "hls"
```

## HGQ2: neural networks with learned bit widths

{class}`qlearn.ext.hgq2.HGQ2Classifier` and {class}`~qlearn.ext.hgq2.HGQ2Regressor` train HGQ2
multilayer perceptrons, whose Keras model is bit-exact with the hls4ml firmware. `verify` checks that, and
`cost()` reports EBOPs.

## qkeras-v3: neural networks

{class}`qlearn.ext.qkeras_v3.QKerasClassifier` trains a qkeras-v3 multilayer perceptron and has two
firmware paths:

- **qlearn's backends**: the network is lowered into qlearn's IR. Rounding and overflow modes are
  detected by probing each quantizer, and the integer logits equal the Keras logits exactly.
- **hls4ml** (main branch): `to_hls4ml`, `export("hls4ml", ...)`, `verify_hls4ml` (hls4ml C++ == Keras
  == qlearn graph) and hls4ml's analytic resource estimates.

Any trained qkeras-v3 `Sequential` MLP can be lowered with
{func}`qlearn.ext.qkeras_v3.qgraph_from_qkeras`.

## Searchable networks

The two neural-network adapters above train fixed MLPs. {mod}`qlearn.nn` supersedes them for the search: it
builds any supported architecture in qkeras-v3 or HGQ2, searches per-layer quantization and layer widths,
and costs both frameworks with one model. See {doc}`networks`. The MLP adapters stay available, and their
search families (`qkeras_mlp`, `hgq2_mlp`, `hgq2_mlp_reg`) are searched only when named.

## Environment notes

- hgq2 and qkeras-v3 need separate environments (see {doc}`installation`).
- Both neural-network adapters default to `KERAS_BACKEND=jax` if it is not set.
  {func}`qlearn.ext.qkeras_v3.hls4ml_backend_ok` tells whether the installed hls4ml can evaluate QKeras
  quantizers on the active backend; older versions need TensorFlow.
- hls4ml's resource-estimator package imports TensorFlow; without it, qlearn evaluates the same formulas
  itself.

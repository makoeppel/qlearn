<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/makoeppel/qlearn/main/docs/source/_static/qlearn_logo_dark.svg">
    <img src="https://raw.githubusercontent.com/makoeppel/qlearn/main/docs/source/_static/qlearn_logo.svg" alt="qlearn" width="420">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/qlearn/"><img src="https://img.shields.io/pypi/v/qlearn.svg" alt="PyPI"></a>
  <a href="https://pypi.org/project/qlearn/"><img src="https://img.shields.io/pypi/pyversions/qlearn.svg" alt="Python versions"></a>
  <a href="https://github.com/makoeppel/qlearn/actions/workflows/ci.yml"><img src="https://github.com/makoeppel/qlearn/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://qlearn-automl.readthedocs.io"><img src="https://readthedocs.org/projects/qlearn/badge/?version=latest" alt="Documentation"></a>
  <a href="https://github.com/makoeppel/qlearn/tree/python-coverage-comment-action-data"><img src="https://raw.githubusercontent.com/makoeppel/qlearn/python-coverage-comment-action-data/badge.svg" alt="Coverage"></a>
  <a href="https://github.com/makoeppel/qlearn/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

Quantization-aware scikit-learn models for FPGAs and edge devices, with a
hardware-aware AutoML search.

qlearn takes a fitted sklearn model (or Pipeline) and lowers it to a small
integer IR, quantizes it (with optional quantization-aware fine-tuning), and
generates **bit-exact** C99, Vitis/Vivado-HLS C++ or plain VHDL. Trees and
neural networks come from external tools that qlearn wraps: **conifer** for
BDTs and forests, **HGQ2** (via hls4ml) and **qkeras-v3** for neural networks.
The `search` function is an AutoML tool for quantized models: give it a task and
it compares all of them on one score-vs-resources Pareto front. `autoquantize`
searches the per-layer quantization and layer widths of your own Keras network in
qkeras-v3 and HGQ2, the job AutoQKeras did for QKeras.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from qlearn import QModel, QConfig

qm = QModel(
    make_pipeline(StandardScaler(), GaussianNB()),
    QConfig(input_type="ap_fixed<12,4>", weight_bits=4, act_bits=10),
    qat=True,
).fit(X_train, y_train)

qm.score(X_test, y_test)  # bit-exact with the firmware
print(qm.summary())  # IR, types, estimated LUT/FF/DSP/latency
qm.export("vhdl", "fw/")  # or "hls", "c", "json"
qm.verify(X_test, ("c", "vhdl"))  # compile/simulate and compare with the emulator
```

```python
from qlearn import search

res = search(X, y, input_type="ap_fixed<12,4>", budget={"luts": 5000, "latency": 12}, n_trials=80)
print(res.table())  # Pareto front: score vs LUT-equivalents
best = res.best(luts=2000).model  # QModel / ConiferModel / QNetClassifier ...
best.export("vhdl", "fw/")
```

```python
from qlearn import autoquantize

# your float (or QKeras / HGQ2) Keras model: only its layers are used
res = autoquantize(keras_model, X, y, input_type="ap_fixed<10,3>", n_trials=60, budget={"luts": 50000})
net = res.best().model  # qkeras-v3 or HGQ2 network, per-layer quantized
net.verify(X)  # hls4ml C++ == Keras, bit for bit
net.export("hls4ml", "prj/")
```

## How it works

```
sklearn estimator / Pipeline
   │  lower()         exact float semantics, one rule per estimator
   ▼
float op chain   FAffine · FPoly2 · FDistance · FLut · FBinarize · heads
   │  fold()          merge affine chains; absorb scalers into quadratic forms
   ▼
   │  quantize()      PTQ: calibrated ranges, per-tensor power-of-two scales,
   │                  exact accumulators, explicit rounding/overflow modes
   ▼
QGraph (int64 emulator = reference)  ──qat_finetune()──►  QGraph
   │
   ├─► C99      (int64 arithmetic, no libc needed except <stdint.h>)
   ├─► HLS C++  (exact-width ap_int, PIPELINE II=1, fully partitioned)
   └─► VHDL     (numeric_std, fully pipelined II=1, registered adder/argmax trees)
```

* **Lowering.** Almost every non-tree, non-NN model is *feature map → affine →
  head*. Scalers, PCA and linear models fold into one matrix. GaussianNB and QDA
  become a quadratic form (`[x, x²]` or all `xᵢxⱼ`) followed by an affine layer.
  NearestCentroid and KMeans become affine (`argmax 2c·x − ‖c‖²`). Kernel SVMs
  become distance → exp lookup table → affine → one-vs-one vote.
* **Heads** never apply sigmoid or softmax. Decisions are taken on the
  accumulator: `argmax`, `> 0`, one-vs-one votes, top-k votes, or the raw value
  for regression.
* **QAT.** The final affine layer is fine-tuned against the *exact integer
  features* of the quantized graph, using fake-quantized weights, a
  straight-through estimator, and losses matching the head (logistic, softmax
  CE, pairwise logistic for one-vs-one, MSE). This is followed by a greedy ±1 LSB
  integer refinement. The best epoch is selected on held-out data, starting from
  the PTQ solution, so it doesn't end worse than PTQ on the selection data.
* **Bit-exactness.** Every intermediate is an integer code with a known
  `FixedType`. Accumulator widths come from interval analysis (adder-tree
  partial sums included). The test suite compiles or simulates every model family
  under three rounding/overflow configurations.

## Supported sklearn models (native)

| Kind | Estimators |
|---|---|
| Linear classifiers | LogisticRegression(CV), LinearSVC, RidgeClassifier(CV), SGDClassifier, Perceptron, PassiveAggressiveClassifier, LinearDiscriminantAnalysis |
| Linear regressors | LinearRegression, Ridge(CV), Lasso(CV), ElasticNet(CV), SGDRegressor, BayesianRidge, ARDRegression, HuberRegressor, LinearSVR, Lars, LassoLars, TheilSen, OMP, QuantileRegressor, TweedieRegressor(power=0) |
| Probabilistic | GaussianNB, MultinomialNB, ComplementNB, BernoulliNB, QuadraticDiscriminantAnalysis |
| Prototype | NearestCentroid (euclidean/manhattan), KMeans / MiniBatchKMeans / BisectingKMeans (predict), KNeighborsClassifier/Regressor (uniform weights, L1/L2) |
| Kernel | SVC / NuSVC (linear, rbf, poly, sigmoid; binary and one-vs-one), SVR / NuSVR (linear, rbf) |
| Transformers | StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, PCA (+whiten), IncrementalPCA, TruncatedSVD, Binarizer, PolynomialFeatures(degree=2), RBFSampler |

`qlearn.supported_estimators()` lists them. Anything else raises `NotSupported`,
naming the adapter to use instead.

## External adapters (`qlearn.ext`)

| Adapter | Models | Firmware | Notes |
|---|---|---|---|
| `ext.conifer.ConiferModel` | GradientBoosting{Classifier,Regressor}, RandomForest*, ExtraTrees*, xgboost | conifer VHDL / HLS / FPU | Trains on inputs already quantized to the firmware type, so thresholds are exact ("QAT for trees"). qlearn writes conifer's ensemble description itself, because conifer's own sklearn converter has no regressors and mis-scores forests. Emulation uses conifer's C++ backend. |
| `nn.QNetClassifier/Regressor`, `autoquantize` | Any chain of Dense, Conv1D/2D, pooling, Flatten, BatchNorm, ReLU, built in **qkeras-v3** (per-layer bit widths) or **HGQ2** (learned bit widths) | hls4ml (`io_parallel`); dense qkeras-v3 nets also qlearn C / HLS / VHDL | One architecture (`NetSpec`, read from your Keras model or an MLP/CNN template), two frameworks, one EBOPs-based cost model, so `search` can rank them. `verify(X)` checks hls4ml C++ against Keras bit for bit. |
| `ext.hgq2.HGQ2Classifier/Regressor` | MLPs with HGQ2 per-weight bit widths | hls4ml (Vitis/Vivado/…) | `verify()` compiles the hls4ml model and checks it is bit-exact; `cost()` reports EBOPs. |
| `ext.qkeras_v3.QKerasClassifier`, `qgraph_from_qkeras(model, ...)`, `qkeras_to_hls4ml`, `hls4ml_estimate` | qkeras-v3 MLPs (QDense, QActivation) | qlearn's own C / HLS / VHDL, **or** hls4ml (main branch, Keras-3 QKeras converter) | Lowered into qlearn's IR (rounding/overflow detected by probing each quantizer; integer logits equal Keras's). With hls4ml main: `export('hls4ml', dir)`, `verify_hls4ml(X)` (hls4ml C++ == Keras == qlearn graph, bit-exact), and `cost()` uses hls4ml's analytic estimators (DSP, BRAM, FF per layer, from the converted model's real precisions); LUTs and latency come from qlearn, with multipliers that hls4ml places on DSPs removed. `cost(source='qlearn')` gives qlearn's own estimate. |

### Environment notes

* **hgq2 and qkeras-v3 cannot be installed together.** hgq2 ships its own
  `qkeras` compatibility package, which overwrites qkeras-v3's files.
  `qlearn.ext.available()` reports which one owns `qkeras`. Use two
  environments if you need both.
* hgq2 0.2.0 breaks with keras 3.16 (`standardize_dtype` import); the `hgq2` extra
  pins `keras>=3.15,<3.16`.
* conifer's pip wheel lacks its git-submodule headers. Run
  `qlearn.ext.conifer.env_check()`; it prints how to link the Xilinx `ap_types`
  (hls4ml ships them) and `nlohmann/json.hpp`, and you also need `pip install pybind11`.
* `KERAS_BACKEND`: both NN adapters default to `jax` if you haven't set it. qkeras-v3 >= 1.3.1 no longer
  needs TensorFlow, and the hls4ml path works on JAX once hls4ml's QKeras quantizer wrappers are backend-agnostic.
  An older hls4ml calls `.numpy()` on quantizer outputs; `qlearn.ext.qkeras_v3.hls4ml_backend_ok()` tests this,
  and the hls4ml path then asks for `KERAS_BACKEND=tensorflow`.
* The hls4ml estimators (`hls4ml.optimization.dsp_aware_pruning`) need `keras-tuner`. They model DSP/BRAM/FF
  only, and treat weights narrower than 9 bits as LUT multipliers (0 DSP).

## Installation

qlearn needs Python 3.11 or newer.

```bash
pip install qlearn                     # core: numpy, scipy, scikit-learn
pip install "qlearn[automl]"           # + optuna (NSGA-II); random search without it
pip install "qlearn[trees]"            # + conifer, pybind11
pip install "qlearn[hgq2]"             # + hgq2, hls4ml, keras 3.15, jax
pip install "qlearn[qkeras]"           # + qkeras-v3[jax], jax, keras-tuner   (separate env from hgq2!)
pip install "hls4ml @ git+https://github.com/fastmachinelearning/hls4ml.git"   # qkeras-v3 -> hls4ml + estimates
```

Toolchain for verification: `gcc` (C), `g++` plus `ap_int.h` (HLS; taken from
hls4ml or `QLEARN_AP_INCLUDE`), and `ghdl` (VHDL).

## Configuration

`QConfig`: `input_type` (e.g. `"ap_fixed<16,6>"`; or `input_bits` with
auto-ranged integer bits), `weight_bits`, `act_bits`, `lut_in_bits`,
`lut_out_bits`, `rounding` (`RND` half-up, `TRN` floor, `RND_CONV`
half-even), `overflow` (`SAT`, `WRAP`), `headroom`.

`QATConfig`: `epochs`, `lr`, `batch_size`, `l2`, `greedy_passes`,
`greedy_max_weights`, `seed`.

## Firmware interfaces

* **C**: `int qmodel_predict(const int32_t x_in[N])` returns the class index
  (map it with `labels` in `qmodel.json`). Regression is
  `void qmodel_predict(const int32_t x_in[N], int64_t y_out[M])` with
  `y = code * QMODEL_OUTPUT_SCALE`. Also provided:
  `qmodel_quantize_input(double*, int32_t*)`.
* **HLS**: `void qmodel(const ap_int<W> x_in[N], ap_uint<C> *y_out)`,
  `PIPELINE II=1`, plus `build.tcl`.
* **VHDL**: entity `qmodel(clk, in_valid, in_data, out_valid, out_class|out_data)`.
  Inputs are packed little-end-first (`in_data((i+1)*W-1 downto i*W)`), with
  II=1 and a `LATENCY` generic. A file-driven testbench `qmodel_tb.vhd` is
  included. The package `qlearn_pkg.vhd` holds the requantization function.

## Cost model

`qm.cost()` gives an analytic estimate that mirrors the generated VHDL:
constant multipliers as shift-add over canonical-signed-digit (CSD) digits,
variable products on DSPs (≤ 27×18), registered adder and comparator trees, and
lookup tables as distributed ROM. It is meant for *ranking* candidates. Once you
have a few synthesis reports, calibrate it with
`CostParams.fit(graphs, reported_luts, reported_ffs)` and pass
`cost_params=...` to `search`.

## Limitations / status

* Verified: bit-exactness of C (gcc), HLS C++ (g++ with ap_types), and VHDL (GHDL)
  against the emulator for all native families. **Not yet run through
  Vivado/Vitis synthesis**, so resource and timing numbers are estimates until
  calibrated.
* The VHDL backend has no kNN with k > 1 (C and HLS have it; k = 1 works).
* QAT tunes the final affine layer. Feature maps (kernel lookup tables,
  quadratic features, prototypes) are quantized post-training.
* Lookup-table inputs are ≤ 16 bits, and emulator intermediates ≤ 62 bits
  (checked; reduce widths if hit).
* Weights use per-tensor power-of-two scales.

## Documentation

Full documentation, including the user guide and the API reference, is at
[qlearn-automl.readthedocs.io](https://qlearn-automl.readthedocs.io).

## Contributing and development

```bash
git clone https://github.com/makoeppel/qlearn.git && cd qlearn
pip install -e ".[dev,automl]"
pytest -rs                      # C/HLS/VHDL tests skip without gcc / ap_types / ghdl
```

See [CONTRIBUTING.md](https://github.com/makoeppel/qlearn/blob/main/CONTRIBUTING.md) for the
development setup, the adapter environments and the pull-request guidelines, and
[CHANGELOG.md](https://github.com/makoeppel/qlearn/blob/main/CHANGELOG.md) for the release history.

## Citation and license

If you use qlearn, please cite it as given in
[CITATION.cff](https://github.com/makoeppel/qlearn/blob/main/CITATION.cff).
qlearn is released under the
[Apache License 2.0](https://github.com/makoeppel/qlearn/blob/main/LICENSE).

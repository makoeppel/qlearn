# Changelog

All notable changes to qlearn are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [0.1.1] - 2026-12-20

### Added

- `qlearn.nn`: quantized neural networks from one framework-neutral architecture (`NetSpec`), built in
  qkeras-v3 (per-layer weight and activation bit widths) or HGQ2 (learned bit widths). `from_keras` reads a
  float, QKeras or HGQ2 Keras model (Dense, Conv1D/2D, pooling, Flatten, BatchNormalization, ReLU/linear);
  `mlp` and `cnn` are templates.
- `QNetClassifier` and `QNetRegressor`: scikit-learn estimators for these networks, with hls4ml export and
  `verify` (hls4ml C++ against Keras, bit for bit); dense qkeras-v3 networks also lower to qlearn's graph
  for bit-exact predictions and the C / HLS / VHDL generators.
- One EBOPs-based cost model for qkeras-v3 and HGQ2 networks (`qlearn.nn.cost`), so the search can rank
  the two frameworks against each other.
- Search families `qkeras_net` and `hgq2_net`, for classification and regression: MLP and CNN templates,
  or the architecture passed with `search(..., model=keras_model)`, with per-layer (or per-model) bit
  widths, layer-width factors and HGQ2 regularization searched; ranges in `NetSpace` (`nn_space=`).
- `qlearn.autoquantize(model, X, y)`: AutoQKeras-style search of a given network across qkeras-v3 and HGQ2.
- `search` accepts inputs with spatial axes (`(n, length, channels)`, `(n, height, width, channels)`) and
  then searches the network families only.

### Changed

- The fixed-MLP search families `qkeras_mlp`, `hgq2_mlp` and `hgq2_mlp_reg` are no longer searched by
  default; `qkeras_net` and `hgq2_net` replace them. They are still available by name.

## [0.1.0] - 2026-12-19

First public release.

### Added

- `QModel`: quantized, hardware-exportable wrapper around fitted scikit-learn estimators and pipelines.
- Lowering of linear models, LDA/QDA, the naive Bayes family, nearest centroid, k-means, kNN and kernel
  SVC/SVR, plus scalers, PCA, TruncatedSVD, Binarizer, `PolynomialFeatures(2)` and `RBFSampler`; pipelines
  are folded (scalers and PCA merge into the model, affine layers in front of quadratic forms are absorbed).
- Post-training quantization with calibrated ranges, exact accumulators and explicit rounding
  (`RND`, `TRN`, `RND_CONV`) and overflow (`SAT`, `WRAP`) modes.
- Quantization-aware fine-tuning of the final affine layer (STE + greedy integer refinement) for
  ArgMax, Threshold, one-vs-one and regression heads.
- Bit-exact backends: C99, Vitis/Vivado HLS C++ and fully pipelined VHDL with a file-driven testbench;
  `QModel.verify` compiles or simulates them against the emulator.
- Analytic FPGA cost model (`estimate`, `CostParams`, calibration with `CostParams.fit`).
- Hardware-aware search (`search`) over native and external model families with budgets and a
  score-vs-cost Pareto front (optuna NSGA-II or random search).
- Adapters: conifer (gradient boosting, random forests, extra trees), HGQ2 via hls4ml, and qkeras-v3
  (lowered into qlearn's IR, or converted with hls4ml including hls4ml's resource estimators).

[Unreleased]: https://github.com/makoeppel/qlearn/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/makoeppel/qlearn/releases/tag/v0.1.1

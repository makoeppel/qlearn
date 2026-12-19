# Changelog

All notable changes to qlearn are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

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

[Unreleased]: https://github.com/makoeppel/qlearn/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/makoeppel/qlearn/releases/tag/v0.1.0

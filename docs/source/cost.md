# Cost model

{meth}`qlearn.QModel.cost` returns an analytic estimate ({class}`qlearn.cost.Cost`) of LUTs, FFs, DSPs
and latency that mirrors the generated VHDL:

- constant multipliers are shift-add logic: one adder per nonzero canonical-signed-digit (CSD) digit
  beyond the first, so zero and power-of-two weights are free;
- variable products (quadratic features, L2 distances) use DSPs when both operands fit 27 × 18 bits;
- adder and comparator trees are registered at every level;
- lookup tables are distributed ROM.

The estimate is meant to *rank* candidates. Once synthesis reports exist for a few designs, calibrate it:

```python
params = qlearn.CostParams.fit(graphs, reported_luts, reported_ffs)
qm.cost(params)
qlearn.search(X, y, cost_params=params)
```

Calibrate against Vivado logic synthesis (for example `synth_design -mode out_of_context`) rather than
HLS C-synthesis reports, whose LUT and FF estimates are far less accurate.

## Adapters

- conifer models report comparators, leaf multiplexers and the score adder tree.
- HGQ2 models report their EBOPs, which approximate LUT + 55 × DSP.
- qkeras-v3 models use hls4ml's analytic estimators for DSP, BRAM and FF when the hls4ml path is
  available, and qlearn's model for LUTs and latency, with multipliers that hls4ml maps to DSPs removed.
  Without TensorFlow, the same formulas are evaluated by qlearn
  ({func}`qlearn.ext.qkeras_v3.hls4ml_estimate`).

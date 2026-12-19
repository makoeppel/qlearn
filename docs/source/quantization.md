# Quantization and QAT

## Post-training quantization

{class}`qlearn.QConfig` sets the widths; the integer bits of every tensor come from its calibrated range:

```python
QConfig(
    input_type="ap_fixed<16,6>",  # firmware input; or input_bits=16 with auto-ranged integer bits
    weight_bits=6,  # every weight tensor, per-tensor power-of-two scale
    act_bits=12,  # intermediate activations (quadratic features, distances, hidden layers)
    lut_in_bits=10,  # index width of lookup tables (exp, cos, ...), at most 16
    lut_out_bits=12,
    rounding="RND",  # RND (half up), TRN (floor), RND_CONV (half to even)
    overflow="SAT",  # SAT or WRAP
)
```

Accumulators are never rounded: they are sized exactly, and biases are stored at the accumulator's
precision.

## Quantization-aware fine-tuning

The final affine layer is fine-tuned against the *exact integer features* produced by the quantized graph,
with fake-quantized weights and a straight-through estimator. The loss matches the head: logistic for
thresholds, softmax cross-entropy for `argmax`, pairwise logistic for one-vs-one votes, squared error for
regression. A greedy pass then moves single weights by ±1 LSB where that lowers the loss. The best epoch
is chosen on held-out data (`QModel(qat_val_fraction=0.2)`), starting from the post-training solution.

```python
QModel(estimator, cfg, qat=QATConfig(epochs=100, lr=0.01, greedy_passes=1))
```

Feature maps (kernel lookup tables, quadratic features, prototypes) are quantized after training.

## Limits

- Lookup-table inputs are at most 16 bits wide.
- Emulator intermediates are at most 62 bits wide; qlearn raises an error if a configuration needs more.
- Weights use per-tensor power-of-two scales.

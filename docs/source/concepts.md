# How qlearn works

```text
sklearn estimator / Pipeline
   │  lower()        exact float semantics, one rule per estimator
   ▼
float op chain       FAffine · FPoly2 · FDistance · FLut · FBinarize · heads
   │  fold()         merge affine chains; absorb scalers into quadratic forms
   ▼
   │  quantize()     calibrated ranges, per-tensor power-of-two scales,
   │                 exact accumulators, explicit rounding / overflow modes
   ▼
QGraph (int64 emulator = reference)  ── qat_finetune() ──►  QGraph
   │
   ├─► C99      (int64 arithmetic, needs only <stdint.h>)
   ├─► HLS C++  (exact-width ap_int, PIPELINE II=1, fully partitioned)
   └─► VHDL     (numeric_std, fully pipelined II=1, registered adder / argmax trees)
```

## Lowering

Almost every scikit-learn model that is neither a tree nor a neural network computes *feature map →
affine layer → head*:

- Scalers, PCA and linear models are affine and fold into a single matrix.
- GaussianNB and QDA are quadratic forms: an affine layer on `[x, x²]` (or on all products `xᵢxⱼ`).
- NearestCentroid and KMeans become affine as well, since `argmin ‖x − c‖²` equals
  `argmax (2c·x − ‖c‖²)`.
- Kernel SVMs are distances to the support vectors, an `exp` lookup table, an affine layer and a
  one-vs-one vote.

{func}`qlearn.lower` produces a chain of float ops whose prediction equals the scikit-learn model's;
{func}`qlearn.fold` then removes everything that the hardware does not need.

## Heads

Heads never compute a sigmoid or softmax: decisions are taken directly on the accumulator (`argmax`,
`> 0`, one-vs-one votes, top-k votes), and regression heads return the accumulator scaled by a constant.

## Bit-exactness

Every tensor is an integer code with a known {class}`~qlearn.FixedType`, and every operation is defined on
those codes. The widths of accumulators follow from interval analysis, including the partial sums of the
adder trees, so nothing overflows. The emulator (`QGraph.forward_codes`) is the reference; the test suite
checks the generated C, HLS and VHDL against it for every model family under three rounding and overflow
configurations.

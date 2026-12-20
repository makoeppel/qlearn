# Quantized neural networks

{mod}`qlearn.nn` builds one architecture as a **qkeras-v3** network or as an **HGQ2** network, trains it with
quantization-aware training and costs both with the same resource model. That makes the two frameworks
model families of {func}`qlearn.search`, next to qlearn's native models and conifer trees, and it gives
qlearn the job that AutoQKeras did for QKeras: searching the quantization and the layer widths of a given
network.

## AutoQKeras-style search of your own network

```python
import keras
import qlearn

model = keras.Sequential(
    [
        keras.Input((16, 16, 1)),
        keras.layers.Conv2D(8, 3),
        keras.layers.BatchNormalization(),
        keras.layers.ReLU(),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ]
)

res = qlearn.autoquantize(
    model,
    X_train,
    y_train,
    input_type="ap_fixed<10,3>",
    n_trials=60,
    nn_epochs=40,
    budget={"luts": 50000, "dsps": 0},
)
print(res.table())  # Pareto front over both frameworks
best = res.best(luts=20000).model  # a fitted QNetClassifier
best.verify(X_test)  # hls4ml C++ == Keras, bit for bit
best.export("hls4ml", "prj/")
```

The model's weights and quantizers are ignored: only its layers are read ({func}`qlearn.nn.from_keras`),
then every candidate is rebuilt, retrained and costed. The output layer is always resized to the data and
produces logits, so a final softmax or sigmoid is dropped. `autoquantize` searches the frameworks that are
installed; qkeras-v3 and HGQ2 cannot share an environment (see {doc}`installation`).

What is searched in each framework:

| | qkeras-v3 (`qkeras_net`) | HGQ2 (`hgq2_net`) |
|---|---|---|
| Bit widths | weight bits, activation bits and activation integer bits **per layer** (`wbits0`, `abits0`, `aint0`, ...) | learned per weight and per activation during training; the search sets the starting widths (`wbits0`, `afrac0`) |
| Resource pressure | through the searched bit widths | EBOPs regularization strength `beta0`, optionally ramped up 10x or 100x during training (`beta_ramp`) |
| Layer widths | a factor per hidden layer (`width0`, `width1`, ...) | the same |

{class}`qlearn.nn.NetSpace` sets the ranges. `granularity="model"` searches one bit width and one width factor
for the whole network, which needs fewer trials:

```python
space = qlearn.nn.NetSpace(granularity="model", weight_bits=(3, 8), width_factors=(0.5, 1.0, 2.0))
res = qlearn.search(X, y, model=model, nn_space=space, families=["qkeras_net", "hgq2_net"])
```

## Without a model: templates

Without `model=`, the network families search templates: an MLP of 1 to 3 hidden layers for feature
vectors, and a small CNN (1 or 2 conv-ReLU-maxpool blocks, then a dense layer) for inputs of shape
`(n, length, channels)` or `(n, height, width, channels)`. {func}`qlearn.search` accepts such inputs and
then searches only the families that handle them:

```python
res = qlearn.search(X_images, y, n_trials=40)  # only qkeras_net / hgq2_net
```

## The estimators

{class}`qlearn.nn.QNetClassifier` and {class}`~qlearn.nn.QNetRegressor` are scikit-learn estimators.

```python
from qlearn.nn import QNetClassifier, mlp

net = QNetClassifier(
    "qkeras",
    spec=mlp((32, 16)),  # or a Keras model, or a NetSpec
    input_type="ap_fixed<12,4>",
    quant=[  # one dict per weighted layer, or one dict for all
        dict(weight_bits=4, act_bits=6, act_integer=2),
        dict(weight_bits=6, act_bits=8, act_integer=3),
        dict(weight_bits=8),
    ],
    epochs=60,
).fit(X, y)
net.cost()  # EBOPs-based estimate, see below
```

- **Bit-exact predictions.** Inputs are quantized to `input_type` before entering the network. A dense
  qkeras-v3 network is also lowered to qlearn's integer graph (`graph_`), which then gives the predictions and
  exports through qlearn's C, HLS and VHDL generators. Other networks predict with the Keras model, which
  hls4ml reproduces exactly; `verify(X)` compiles the hls4ml model and checks it.
- **Firmware.** `export("hls4ml", dir)` writes an hls4ml project with `io_parallel`, the only I/O type for
  HGQ2's heterogeneous activations. qkeras-v3 needs hls4ml's Keras-3 QKeras converter (hls4ml main).
- **Batch normalization.** In qkeras-v3, a Conv2D followed by batch normalization becomes a folded
  `QConv2DBatchnorm`, which hls4ml converts exactly. Other batch normalizations stay float Keras layers
  followed by an activation quantizer, which hls4ml does not guarantee to reproduce bit-exactly; check with
  `verify`. HGQ2 has its own quantized batch normalization.

Supported layers: Dense, Conv1D, Conv2D, max and average pooling (also global), Flatten,
BatchNormalization, and ReLU or linear activations. Dropout and GaussianNoise are skipped.

## One cost model for both frameworks

{mod}`qlearn.nn.cost` counts EBOPs, the resource proxy of the HGQ papers: for every multiplication, the bits
of the weight times the bits of the input it multiplies, summed over the network, with zero weights free.
Multiplications by weights of 9 bits or more are counted as DSPs instead, the rule of hls4ml's DSP
estimator. Conv layers are fully parallel, so they are counted once per output position. qkeras-v3 networks
are counted from their quantizers and HGQ2 networks from their trained bit widths; for HGQ2 the result is
close to HGQ2's own EBOPs count, which also charges zero weights.

The search ranks networks by `luts` (the EBOPs of the LUT multiplications) and `dsps`, like every other
family. EBOPs are an estimate of LUT usage, not a synthesis result, and they are a different estimate from
the one qlearn uses for its native models (see {doc}`cost`), so compare the two kinds of family with that in
mind, and synthesize the finalists.

## Writing a spec by hand

```python
from qlearn.nn import LayerSpec, NetSpec

spec = NetSpec(
    [
        LayerSpec("conv1d", filters=8, kernel_size=5, activation="relu"),
        LayerSpec("maxpool1d", pool_size=2),
        LayerSpec("flatten"),
        LayerSpec("dense", units=16, activation="relu"),
        LayerSpec("dense", units=1),  # output: resized to the data
    ]
)
```

"""AutoQKeras-style search: per-layer quantization and layer widths of your own Keras network, in qkeras-v3
and / or HGQ2 (whichever is installed; they need separate environments)."""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import qlearn

# toy task: is the centre of an 8x8 image brighter than average?
rng = np.random.default_rng(0)
X = rng.normal(size=(4000, 8, 8, 1))
y = (X[:, 2:6, 2:6, 0].mean(axis=(1, 2)) > 0).astype(int)

model = keras.Sequential(
    [
        keras.Input((8, 8, 1)),
        keras.layers.Conv2D(8, 3),
        keras.layers.BatchNormalization(),
        keras.layers.ReLU(),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(2, activation="softmax"),
    ]
)

res = qlearn.autoquantize(
    model, X, y, input_type="ap_fixed<10,3>", n_trials=20, nn_epochs=20, budget={"luts": 200000, "dsps": 0}
)
print(res.table())
best = res.best()
print("best:", best.family, best.model.summary(), best.score, best.model.cost())

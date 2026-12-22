# One hand-designed quantized MLP (the hls4ml jet-tagging tutorial architecture) with qkeras-v3 and hls4ml.
# No search: bit widths, layer sizes and the hls4ml precisions are fixed by hand.
import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")  # hls4ml calls .numpy() on quantizer outputs
import hls4ml
import keras
import numpy as np
from common import load
from qkeras import QActivation, QDense, quantized_bits, quantized_relu

X_train, X_test, y_train, y_test = load()
n_classes = int(y_train.max()) + 1
bits = 6
model = keras.Sequential([keras.Input(shape=(X_train.shape[1],))])
for width in (64, 32, 32):
    model.add(QDense(width, kernel_quantizer=quantized_bits(bits, 0, alpha=1),
                     bias_quantizer=quantized_bits(bits, 0, alpha=1)))
    model.add(QActivation(quantized_relu(bits)))
model.add(QDense(n_classes, kernel_quantizer=quantized_bits(bits, 0, alpha=1),
                 bias_quantizer=quantized_bits(bits, 0, alpha=1)))
model.add(keras.layers.Activation("softmax"))
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, batch_size=1024, epochs=int(os.environ.get("EPOCHS", 30)), validation_split=0.2,
          callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)], verbose=0)
print("test accuracy (Keras):", model.evaluate(X_test, y_test, verbose=0)[1])

config = hls4ml.utils.config_from_keras_model(model, granularity="name", backend="Vitis")
config["Model"]["Strategy"] = "Latency"
for layer in config["LayerName"]:
    config["LayerName"][layer]["ReuseFactor"] = 1
config["LayerName"][model.layers[-1].name]["Precision"]["result"] = "ap_fixed<16,6>"
hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir="fw_hls4ml/",
                                                       backend="Vitis", part="xcvu9p-flgb2104-2-e", clock_period=5)
hls_model.compile()
y_hls = np.argmax(hls_model.predict(np.ascontiguousarray(X_test)), axis=1)
print("test accuracy (firmware arithmetic):", np.mean(y_hls == y_test))
if os.environ.get("BUILD"):
    hls_model.build(csim=False, synth=True, vsynth=True)  # resources: Vitis HLS / Vivado reports

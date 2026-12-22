from common import load
from qlearn import search

X_train, X_test, y_train, y_test = load()
res = search(X_train, y_train, input_type="ap_fixed<16,6>", n_trials=300)  # all families, bit widths, sizes
print(res.table())  # Pareto front: validation accuracy vs LUT + 50 DSP
best = res.best(luts=10000).model  # most accurate model under 10k LUT-eq
print("test accuracy (firmware arithmetic):", best.score(X_test, y_test))
best.export("hls", "fw_qlearn/")  # Vitis HLS project; "vhdl" for plain VHDL

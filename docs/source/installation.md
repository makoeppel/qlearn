# Installation

qlearn needs Python 3.11 or newer.

```bash
pip install qlearn
```

The core package depends only on NumPy, SciPy and scikit-learn. Optional extras add the search sampler
and the adapters to external tools:

| Extra | Adds | For |
|---|---|---|
| `qlearn[automl]` | optuna | NSGA-II multi-objective search (random search without it) |
| `qlearn[trees]` | conifer, pybind11 | boosted decision trees and forests ({doc}`adapters`) |
| `qlearn[hgq2]` | hgq2, hls4ml, Keras 3.15, JAX | HGQ2 neural networks with hls4ml firmware |
| `qlearn[qkeras]` | qkeras-v3 (JAX), JAX, keras-tuner | qkeras-v3 neural networks |
| `qlearn[docs]` | Sphinx and theme | building this documentation |
| `qlearn[dev]` | pytest, ruff, pre-commit, build, twine | development |

:::{important}
`hgq2` and `qkeras-v3` cannot be installed in the same environment: hgq2 ships its own `qkeras`
compatibility package, which replaces qkeras-v3's files. Use two environments if you need both.
`qlearn.ext.available()` reports which one owns `qkeras`.
:::

The hls4ml path for qkeras-v3 models (conversion, verification and hls4ml's resource estimates) needs an
hls4ml version with the Keras-3 QKeras converter. Until it is released, install hls4ml from its main branch:

```bash
pip install "hls4ml @ git+https://github.com/fastmachinelearning/hls4ml.git"
```

## Tools for verification

qlearn generates code without any vendor tools. To compile or simulate it against the emulator
({meth}`qlearn.QModel.verify`), install:

- `gcc` for the C99 backend,
- `g++` and the Xilinx `ap_int.h` headers for the HLS backend. qlearn finds the headers in hls4ml, in
  `$XILINX_HLS/include`, or in the folder named by `QLEARN_AP_INCLUDE`,
- [GHDL](https://github.com/ghdl/ghdl) for the VHDL backend (`apt install ghdl`, `brew install ghdl`).

## conifer headers

conifer's pip wheel lacks the C++ headers that its bit-accurate emulation compiles against.
{func}`qlearn.ext.conifer.env_check` reports what is missing and how to link the headers.

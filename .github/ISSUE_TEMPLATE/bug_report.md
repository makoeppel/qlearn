---
name: Bug report
about: Something does not work, or the emulator and the generated firmware disagree
labels: bug
---

**What happened**

A short description, and what you expected instead.

**Minimal example**

```python
# The smallest script that reproduces the problem
```

**Versions**

- qlearn:
- Python:
- scikit-learn:
- Adapter packages (conifer / hgq2 / qkeras-v3 / hls4ml / Keras, `KERAS_BACKEND`), if involved:
- Toolchain (gcc / GHDL / Vivado or Vitis), if involved:

**For a mismatch between the emulator and firmware**

The `QConfig` and the output of `QModel.summary()`.

# Backends

{meth}`qlearn.QModel.export` writes one of three code generators' output, plus a `.json` description
(labels, input type, output scale). All three are bit-exact with the emulator.

## C99

`qmodel.h` / `qmodel.c` need only `<stdint.h>` (and `<math.h>` for the input-quantization helper):

```c
int  qmodel_predict(const int32_t x_in[N]);                    /* classification: class index */
void qmodel_predict(const int32_t x_in[N], int64_t y_out[M]);  /* regression: y = code * QMODEL_OUTPUT_SCALE */
void qmodel_quantize_input(const double x[N], int32_t codes[N]);
```

## HLS C++

A Vitis / Vivado HLS top function with exact-width `ap_int` types, `PIPELINE II=1` and fully partitioned
arrays, plus `build.tcl`:

```cpp
void qmodel(const ap_int<W> x_in[N], ap_uint<C> *y_out);
```

## VHDL

A fully pipelined design (II = 1) in plain VHDL with `numeric_std`; adder and comparator trees are
registered at every level:

```vhdl
entity qmodel is
  generic (LATENCY : natural);
  port (clk       : in  std_logic;
        in_valid  : in  std_logic;
        in_data   : in  std_logic_vector(N*W-1 downto 0);  -- element i at bits (i+1)*W-1 downto i*W
        out_valid : out std_logic;
        out_class : out std_logic_vector(C-1 downto 0));   -- out_data for regression
end entity;
```

`qlearn_pkg.vhd` holds the requantization function, and `qmodel_tb.vhd` is a file-driven testbench
(`tb_in.txt` → `tb_out.txt`).

## Verification

```python
qm.verify(X_test, backends=("c", "hls", "vhdl"), n=200)
```

compiles the C (gcc) and HLS C++ (g++ with `ap_int.h`), simulates the VHDL (GHDL), and compares every
output with the emulator. The generated code has not yet been run through Vivado or Vitis synthesis.

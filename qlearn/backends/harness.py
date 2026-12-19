"""Build and run generated C / HLS-C++ code on test vectors (used by tests and QModel.verify)."""

from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np

from ..ir import QGraph


def _main_c(g: QGraph, name: str, lang: str) -> str:
    n = g.n_in
    reg = g.task == "regress"
    nout = None
    if reg:
        h = g.head
        nout = h.n if hasattr(h, "n") else h.targets.shape[1]
    lines = ["#include <stdio.h>", "#include <stdint.h>", f'#include "{name}.h"', "int main(void) {"]
    if lang == "c":
        lines += [f"  int32_t x[{n}];", "  long long v;"]
    else:
        lines += [f"  {name}_in_t x[{n}];", "  long long v;"]
    lines += [
        "  for (;;) {",
        f'    for (int i = 0; i < {n}; i++) {{ if (scanf("%lld", &v) != 1) return 0; x[i] = v; }}',
    ]
    if not reg:
        if lang == "c":
            lines += [f'    printf("%d\\n", {name}_predict(x));']
        else:
            lines += [f'    {name}_out_t y; {name}(x, &y); printf("%lld\\n", (long long)y.to_int64());']
    else:
        if lang == "c":
            lines += [
                f"    int64_t y[{nout}]; {name}_predict(x, y);",
                f'    for (int o = 0; o < {nout}; o++) printf("%lld ", (long long)y[o]); printf("\\n");',
            ]
        else:
            lines += [
                f"    {name}_out_t y[{nout}]; {name}(x, y);",
                f'    for (int o = 0; o < {nout}; o++) printf("%lld ", (long long)y[o].to_int64()); printf("\\n");',
            ]
    lines += ["  }", "}"]
    return "\n".join(lines)


def find_ap_include():
    for var in ("QLEARN_AP_INCLUDE", "XILINX_AP_INCLUDE"):
        p = os.environ.get(var)
        if p and os.path.exists(os.path.join(p, "ap_int.h")):
            return p
    for var in ("XILINX_HLS", "XILINX_VIVADO"):
        p = os.environ.get(var)
        if p and os.path.exists(os.path.join(p, "include", "ap_int.h")):
            return os.path.join(p, "include")
    try:
        import hls4ml

        p = os.path.join(os.path.dirname(hls4ml.__file__), "templates", "vivado", "ap_types")
        if os.path.exists(os.path.join(p, "ap_int.h")):
            return p
    except Exception:
        pass
    return None


def run_generated(g: QGraph, codes: np.ndarray, lang: str = "c", name: str = "qmodel", workdir: str | None = None):
    """Compile the generated code for ``g`` and run it on input ``codes``. Returns raw outputs
    (class indices, or output codes for regression)."""
    from .cgen import write_c, write_hls

    d = workdir or tempfile.mkdtemp(prefix="qlearn_")
    if lang == "c":
        write_c(g, d, name)
        open(os.path.join(d, "main.c"), "w").write(_main_c(g, name, "c"))
        cmd = ["gcc", "-O2", "-std=c99", "-o", "run", "main.c", f"{name}.c", "-lm"]
    else:
        inc = find_ap_include()
        if inc is None:
            raise RuntimeError("ap_int.h not found: set QLEARN_AP_INCLUDE or install hls4ml")
        write_hls(g, d, name)
        open(os.path.join(d, "main.cpp"), "w").write(_main_c(g, name, "hls"))
        cmd = ["g++", "-O1", "-std=c++14", "-w", f"-I{inc}", "-I.", "-o", "run", "main.cpp", f"{name}.cpp"]
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"compile failed in {d}:\n{r.stderr[-3000:]}")
    inp = "\n".join(" ".join(str(int(v)) for v in row) for row in np.asarray(codes)) + "\n"
    r = subprocess.run([os.path.join(d, "run")], input=inp, capture_output=True, text=True, cwd=d)
    if r.returncode:
        raise RuntimeError(r.stderr)
    rows = [l.split() for l in r.stdout.strip().splitlines()]
    out = np.array([[int(v) for v in row] for row in rows], dtype=np.int64)
    return out[:, 0] if g.task == "classify" else out

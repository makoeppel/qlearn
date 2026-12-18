"""Optional adapters to external quantization / firmware tools.

* ``qlearn.ext.conifer``   - boosted decision trees / forests  (pip install conifer)
* ``qlearn.ext.hgq2``      - HGQ2 quantization-aware NNs, firmware via hls4ml (pip install hgq2 hls4ml)
* ``qlearn.ext.qkeras_v3`` - QKeras for Keras 3 NNs, lowered into qlearn's own IR (pip install qkeras-v3)

NOTE: ``hgq2`` ships a QKeras-compatibility package that is *also* imported as
``qkeras`` and overwrites qkeras-v3's files.  Install hgq2 and qkeras-v3 in separate
environments; ``available()`` reports which one owns ``qkeras``.
"""
from __future__ import annotations

import importlib.util


def _has(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def qkeras_flavor():
    """'qkeras-v3', 'hgq2-shim' or None."""
    spec = importlib.util.find_spec("qkeras") if _has("qkeras") else None
    if spec is None:
        return None
    import os
    pkg = os.path.dirname(spec.origin)
    if os.path.isdir(os.path.join(pkg, "qlayers")) and not os.path.exists(os.path.join(pkg, "qconvolutional.py")):
        return "hgq2-shim"
    if os.path.isdir(os.path.join(pkg, "qlayers")):
        return "broken (qkeras-v3 files overwritten by hgq2's qkeras shim)"
    return "qkeras-v3"


def available() -> dict:
    return {"conifer": _has("conifer"), "hgq2": _has("hgq"), "hls4ml": _has("hls4ml"),
            "qkeras": qkeras_flavor()}

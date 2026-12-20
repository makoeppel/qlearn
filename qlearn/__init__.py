"""qlearn - quantization-aware sklearn models for FPGAs and edge devices.

from qlearn import QModel, QConfig, QATConfig
qm = QModel(make_pipeline(StandardScaler(), LogisticRegression()),
            QConfig(input_type="ap_fixed<16,6>", weight_bits=6), qat=True).fit(X, y)
qm.predict(X)                      # bit-exact with the firmware
qm.export("vhdl", "fw/")           # or "hls", "c"

from qlearn import search
res = search(X, y, input_type="ap_fixed<16,6>", budget={"luts": 5000})
print(res.table())

res = autoquantize(keras_model, X, y)   # per-layer quantization of your network, qkeras-v3 / HGQ2
"""

from .api import QModel
from .automl import FAMILIES, family, list_families, search
from .cost import CostParams, estimate
from .fixed import FixedType
from .ir import QGraph
from .lower import NotSupported, fold, lower, supported_estimators
from .qat import QATConfig, qat_finetune
from .quantize import QConfig, quantize


def autoquantize(model, X, y, X_val=None, y_val=None, **kw):
    """Search quantization and layer widths for a Keras model with qkeras-v3 and / or HGQ2 (an AutoQKeras
    replacement); see :func:`qlearn.nn.autoquantize`."""
    from .nn import autoquantize as _aq

    return _aq(model, X, y, X_val, y_val, **kw)


__version__ = "0.1.0"
__all__ = [
    "FixedType",
    "QConfig",
    "quantize",
    "QATConfig",
    "qat_finetune",
    "lower",
    "fold",
    "supported_estimators",
    "NotSupported",
    "QModel",
    "estimate",
    "CostParams",
    "QGraph",
    "search",
    "autoquantize",
    "list_families",
    "FAMILIES",
    "family",
    "__version__",
]

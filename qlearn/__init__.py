"""qlearn - quantization-aware sklearn models for FPGAs and edge devices.

from qlearn import QModel, QConfig, QATConfig
qm = QModel(make_pipeline(StandardScaler(), LogisticRegression()),
            QConfig(input_type="ap_fixed<16,6>", weight_bits=6), qat=True).fit(X, y)
qm.predict(X)                      # bit-exact with the firmware
qm.export("vhdl", "fw/")           # or "hls", "c"

from qlearn import search
res = search(X, y, input_type="ap_fixed<16,6>", budget={"luts": 5000})
print(res.table())
"""

from .api import QModel
from .automl import FAMILIES, family, list_families, search
from .cost import CostParams, estimate
from .fixed import FixedType
from .ir import QGraph
from .lower import NotSupported, fold, lower, supported_estimators
from .qat import QATConfig, qat_finetune
from .quantize import QConfig, quantize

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
    "list_families",
    "FAMILIES",
    "family",
    "__version__",
]

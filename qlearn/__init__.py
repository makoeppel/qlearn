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
from .fixed import FixedType
from .quantize import QConfig, quantize
from .qat import QATConfig, qat_finetune
from .lower import lower, fold, supported_estimators, NotSupported
from .api import QModel
from .cost import estimate, CostParams
from .ir import QGraph
from .automl import search, list_families, FAMILIES, family

__version__ = "0.1.0"
__all__ = ["FixedType", "QConfig", "quantize", "QATConfig", "qat_finetune", "lower", "fold", "supported_estimators",
           "NotSupported", "QModel", "estimate", "CostParams", "QGraph", "search", "list_families", "FAMILIES",
           "family", "__version__"]

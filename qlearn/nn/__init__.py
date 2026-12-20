"""Quantized neural networks with qkeras-v3 or HGQ2, one architecture for both.

* :class:`NetSpec` / :class:`LayerSpec` - framework-neutral architecture; :func:`from_keras` reads a user's
  Keras model, :func:`mlp` and :func:`cnn` are templates.
* :class:`QNetClassifier` / :class:`QNetRegressor` - scikit-learn estimators that build the spec with
  qkeras-v3 (per-layer bit widths) or HGQ2 (learned per-weight bit widths), train it, report an EBOPs-based
  cost and export through hls4ml.
* :func:`autoquantize` - search per-layer quantization and layer widths for a given Keras model (the job
  AutoQKeras did for QKeras), across qkeras-v3 and HGQ2.

The search itself lives in :func:`qlearn.search`, which treats these networks as model families next to
qlearn's native models, conifer trees and the fixed MLP adapters.
"""

from .estimator import QNetClassifier, QNetRegressor, resolve_spec
from .space import NetSpace
from .spec import LayerSpec, NetSpec, NotSupportedLayer, cnn, from_keras, mlp


def autoquantize(model, X, y, X_val=None, y_val=None, *, flavors=("qkeras", "hgq2"), **search_kw):
    """Search quantization and layer widths for ``model`` (an AutoQKeras replacement).

    The model's architecture is rebuilt with qkeras-v3 (per-layer weight and activation bit widths) and/or
    HGQ2 (learned bit widths; the regularization strength is searched), with every hidden layer's width
    scaled, and each candidate is trained and costed. Only the flavors installed are searched (qkeras-v3 and
    HGQ2 cannot share an environment).

    Args:
        model: A Keras model (float, qkeras-v3 or HGQ2); its layers define the architecture.
        X: Training inputs, shape ``(n, *model.input_shape[1:])``.
        y: Training targets.
        X_val: Validation inputs (default: a 25 % split of ``X``).
        y_val: Validation targets.
        flavors: Which frameworks to search: ``"qkeras"``, ``"hgq2"`` or both.
        **search_kw: Passed to :func:`qlearn.search` (``n_trials``, ``budget``, ``cost_metric``, ``nn_space``,
            ``nn_epochs``, ``input_type``, ...).

    Returns:
        :class:`qlearn.automl.SearchResult`; ``result.best(**budget).model`` is a fitted
        :class:`QNetClassifier` / :class:`QNetRegressor`.
    """
    from ..automl import _requirement_ok, search

    want = {"qkeras": "qkeras", "hgq2": "hgq2"}
    usable = [f for f in flavors if _requirement_ok(want[f])]
    if not usable:
        raise ImportError(f"none of {flavors} is installed (pip install 'qlearn[qkeras]' or 'qlearn[hgq2]')")
    fams = [f"{f}_net" for f in usable]
    return search(X, y, X_val, y_val, model=model, families=fams, **search_kw)


__all__ = [
    "LayerSpec",
    "NetSpace",
    "NetSpec",
    "NotSupportedLayer",
    "QNetClassifier",
    "QNetRegressor",
    "autoquantize",
    "cnn",
    "from_keras",
    "mlp",
    "resolve_spec",
]

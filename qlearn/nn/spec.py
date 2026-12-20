"""Framework-neutral description of a feed-forward network.

A :class:`NetSpec` is the architecture without any quantization: the same spec is
built as a qkeras-v3 network or as an HGQ2 network (``qlearn.nn.build``), which is
what lets one search compare both quantization frameworks on the same task.

Specs come from :func:`from_keras` (a user's float, QKeras or HGQ2 model), from the
templates :func:`mlp` and :func:`cnn`, or are written by hand::

    NetSpec([LayerSpec("conv2d", filters=8, kernel_size=(3, 3), activation="relu"),
             LayerSpec("maxpool2d", pool_size=(2, 2)),
             LayerSpec("flatten"),
             LayerSpec("dense", units=32, activation="relu"),
             LayerSpec("dense", units=10)])

The last weighted layer is the output layer: its width is set from the data when
the network is built, and it always produces raw logits (classification) or values
(regression), so a final softmax / sigmoid of a user model is dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

WEIGHTED = ("dense", "conv1d", "conv2d")
POOLS = ("maxpool1d", "maxpool2d", "avgpool1d", "avgpool2d", "gavgpool1d", "gavgpool2d", "gmaxpool1d", "gmaxpool2d")
KINDS = WEIGHTED + POOLS + ("flatten", "activation", "batchnorm")
ACTIVATIONS = ("relu", "linear")


class NotSupportedLayer(ValueError):
    """A layer or activation that qlearn's network search cannot build in both frameworks."""


@dataclass
class LayerSpec:
    """One layer of a :class:`NetSpec`.

    Args:
        kind: One of ``dense``, ``conv1d``, ``conv2d``, ``maxpool1d``, ``maxpool2d``, ``avgpool1d``,
            ``avgpool2d``, ``gavgpool1d``, ``gavgpool2d``, ``gmaxpool1d``, ``gmaxpool2d``, ``flatten``,
            ``activation``, ``batchnorm``.
        **cfg: The layer's settings: ``units`` (dense); ``filters``, ``kernel_size``, ``strides``,
            ``padding`` (conv); ``pool_size``, ``strides``, ``padding`` (pooling); ``activation``
            (``"relu"`` or ``"linear"``; dense, conv, batchnorm, activation).
    """

    kind: str
    cfg: dict = field(default_factory=dict)

    def __init__(self, kind: str, **cfg):
        if kind not in KINDS:
            raise NotSupportedLayer(f"unknown layer kind {kind!r}; known: {', '.join(KINDS)}")
        act = cfg.get("activation", "linear") or "linear"
        if act not in ACTIVATIONS:
            raise NotSupportedLayer(f"activation {act!r} is not supported; use one of {ACTIVATIONS}")
        if kind in WEIGHTED + ("batchnorm", "activation"):
            cfg["activation"] = act
        if kind in ("conv1d", "conv2d"):
            nd = 1 if kind == "conv1d" else 2
            cfg["kernel_size"] = _tuple(cfg.get("kernel_size", 3), nd)
            cfg["strides"] = _tuple(cfg.get("strides", 1), nd)
            cfg.setdefault("padding", "valid")
        if kind in ("maxpool1d", "maxpool2d", "avgpool1d", "avgpool2d"):
            nd = 1 if kind.endswith("1d") else 2
            cfg["pool_size"] = _tuple(cfg.get("pool_size", 2), nd)
            cfg["strides"] = _tuple(cfg.get("strides") or cfg["pool_size"], nd)
            cfg.setdefault("padding", "valid")
        self.kind = kind
        self.cfg = cfg

    @property
    def weighted(self) -> bool:
        return self.kind in WEIGHTED

    @property
    def width(self) -> int | None:
        """Number of units (dense) or filters (conv), else None."""
        return self.cfg.get("units", self.cfg.get("filters"))

    def with_width(self, n: int) -> LayerSpec:
        key = "units" if self.kind == "dense" else "filters"
        return LayerSpec(self.kind, **{**self.cfg, key: int(n)})

    def __repr__(self):
        a = ", ".join(f"{k}={v!r}" for k, v in self.cfg.items() if not (k == "activation" and v == "linear"))
        return f"LayerSpec({self.kind!r}{', ' if a else ''}{a})"

    def __eq__(self, other):
        return isinstance(other, LayerSpec) and self.kind == other.kind and self.cfg == other.cfg


def _tuple(v, n):
    return tuple(int(x) for x in v) if isinstance(v, (tuple, list)) else (int(v),) * n


@dataclass
class NetSpec:
    """A feed-forward network as a list of :class:`LayerSpec`.

    Args:
        layers: The layers in order; must contain at least one weighted layer (dense or conv).
        input_shape: Shape of one sample (without the batch axis); ``None`` means "set from the data".
    """

    layers: list
    input_shape: tuple | None = None

    def __post_init__(self):
        self.layers = _merge_activations(list(self.layers))
        if not any(l.weighted for l in self.layers):
            raise NotSupportedLayer("a network needs at least one dense or conv layer")
        if self.layers[-1].kind not in WEIGHTED:
            # trailing activation / batchnorm after the output layer is meaningless for logits
            while self.layers and not self.layers[-1].weighted:
                self.layers.pop()
        self.layers[-1] = LayerSpec(self.layers[-1].kind, **{**self.layers[-1].cfg, "activation": "linear"})

    @property
    def weighted(self) -> list[int]:
        """Indices of the weighted layers (the last one is the output layer)."""
        return [i for i, l in enumerate(self.layers) if l.weighted]

    @property
    def hidden(self) -> list[int]:
        """Indices of the weighted layers whose width may be changed (all but the output layer)."""
        return self.weighted[:-1]

    def with_output(self, n_out: int) -> NetSpec:
        layers = list(self.layers)
        layers[-1] = layers[-1].with_width(n_out)
        return NetSpec(layers, self.input_shape)

    def scaled(self, factors) -> NetSpec:
        """Copy with the hidden layers' widths multiplied by ``factors`` (one per hidden layer, or a scalar)."""
        hid = self.hidden
        if not isinstance(factors, (list, tuple)):
            factors = [factors] * len(hid)
        if len(factors) != len(hid):
            raise ValueError(f"{len(factors)} width factors for {len(hid)} hidden layers")
        layers = list(self.layers)
        for i, f in zip(hid, factors, strict=True):
            layers[i] = layers[i].with_width(max(1, int(round(layers[i].width * f))))
        return NetSpec(layers, self.input_shape)

    def describe(self) -> str:
        parts = []
        for l in self.layers:
            c = l.cfg
            if l.kind == "dense":
                s = f"D{c['units']}"
            elif l.kind.startswith("conv"):
                s = f"C{c['filters']}x{'x'.join(map(str, c['kernel_size']))}"
            elif l.kind == "flatten":
                s = "F"
            elif l.kind == "batchnorm":
                s = "BN"
            elif l.kind == "activation":
                s = c["activation"]
            else:
                s = l.kind[:4].upper()
            if c.get("activation") == "relu" and l.kind != "activation":
                s += "r"
            parts.append(s)
        return "-".join(parts)

    def __repr__(self):
        return f"NetSpec({self.describe()}, input_shape={self.input_shape})"

    def copy(self):
        return replace(self, layers=list(self.layers))


def _merge_activations(layers):
    """Fold a standalone activation into the weighted / batchnorm layer right before it."""
    out = []
    for l in layers:
        if l.kind == "activation" and out and out[-1].kind in WEIGHTED + ("batchnorm",):
            prev = out[-1]
            if prev.cfg["activation"] == "linear":
                out[-1] = LayerSpec(prev.kind, **{**prev.cfg, "activation": l.cfg["activation"]})
                continue
        out.append(l)
    return out


# =====================================================================================
# templates
# =====================================================================================
def mlp(hidden=(32,), n_out: int = 1, input_shape=None) -> NetSpec:
    """Multilayer perceptron with ReLU hidden layers."""
    layers = [LayerSpec("dense", units=h, activation="relu") for h in hidden]
    return NetSpec(layers + [LayerSpec("dense", units=n_out)], input_shape)


def cnn(input_shape, filters=(8, 16), kernel_size=3, pool=2, dense=(32,), n_out: int = 1) -> NetSpec:
    """Small convolutional network for 1D (``input_shape=(length, channels)``) or 2D inputs
    (``(height, width, channels)``): conv-ReLU-maxpool blocks, flatten, ReLU dense layers, output."""
    nd = len(input_shape) - 1
    if nd not in (1, 2):
        raise ValueError(f"cnn() needs a 1D or 2D input with channels, got shape {input_shape}")
    layers = []
    size = list(input_shape[:-1])
    for f in filters:
        k = min(kernel_size, *size)
        layers.append(LayerSpec(f"conv{nd}d", filters=f, kernel_size=k, activation="relu"))
        size = [s - k + 1 for s in size]
        if pool and min(size) >= 2 * pool:
            layers.append(LayerSpec(f"maxpool{nd}d", pool_size=pool))
            size = [s // pool for s in size]
    layers.append(LayerSpec("flatten"))
    layers += [LayerSpec("dense", units=h, activation="relu") for h in dense]
    return NetSpec(layers + [LayerSpec("dense", units=n_out)], tuple(input_shape))


# =====================================================================================
# reading Keras models
# =====================================================================================
_SKIP = ("InputLayer", "Dropout", "SpatialDropout1D", "SpatialDropout2D", "GaussianNoise", "Reshape")


def _act_name(a) -> str:
    """Name of a Keras activation (function, string or QKeras quantizer)."""
    if a is None:
        return "linear"
    if isinstance(a, str):
        n = a
    else:
        n = getattr(a, "__name__", None) or type(a).__name__
    n = n.lower()
    if n in ("relu", "quantized_relu"):
        return "relu"
    if n in ("linear", "quantized_bits", "none", "identity"):
        return "linear"
    return n


def from_keras(model) -> NetSpec:
    """Read the architecture of a Keras model (float Keras, qkeras-v3 or HGQ2).

    Quantizers, weights and the final softmax / sigmoid are ignored: the search re-quantizes and retrains.
    Supported layers: Dense, Conv1D, Conv2D, (Global)MaxPooling1D/2D, (Global)AveragePooling1D/2D, Flatten,
    Activation / ReLU / QActivation (``relu`` or ``linear``), BatchNormalization; Dropout, GaussianNoise and
    InputLayer are skipped. The model must be a single chain of layers (no branches).

    Args:
        model: A built Keras model.

    Returns:
        The :class:`NetSpec`, with ``input_shape`` taken from the model.

    Raises:
        NotSupportedLayer: For any other layer, a hidden activation other than ReLU / linear, or a branching
            model.
    """
    layers = []
    ks = list(model.layers)
    for i, L in enumerate(ks):
        cls = type(L).__name__
        base = cls[1:] if cls.startswith("Q") and cls[1:2].isupper() else cls
        inbound = getattr(L, "_inbound_nodes", None) or []
        if len(inbound) > 1 or any(len(getattr(n, "input_tensors", []) or []) > 1 for n in inbound):
            raise NotSupportedLayer(f"layer {L.name} has several inputs; only single-chain models are supported")
        if base in _SKIP:
            continue
        cfg = L.get_config()
        last_weighted = not any((type(m).__name__.lstrip("Q") in ("Dense", "Conv1D", "Conv2D")) for m in ks[i + 1 :])
        act = _act_name(cfg.get("activation"))
        if act in ("softmax", "sigmoid") and last_weighted:
            act = "linear"
        if base in ("Dense", "Conv1D", "Conv2D", "DenseBatchnorm", "Conv2DBatchnorm"):
            if act not in ACTIVATIONS:
                raise NotSupportedLayer(f"{L.name}: activation {act!r} (supported: relu, linear)")
            if base.startswith("Dense"):
                layers.append(LayerSpec("dense", units=cfg["units"], activation=act))
            else:
                kind = "conv1d" if base == "Conv1D" else "conv2d"
                if cfg.get("dilation_rate") not in (None, 1, (1,), (1, 1), [1], [1, 1]):
                    raise NotSupportedLayer(f"{L.name}: dilated convolutions are not supported")
                if cfg.get("data_format", "channels_last") not in (None, "channels_last"):
                    raise NotSupportedLayer(f"{L.name}: only channels_last is supported")
                layers.append(
                    LayerSpec(
                        kind,
                        filters=cfg["filters"],
                        kernel_size=cfg["kernel_size"],
                        strides=cfg.get("strides", 1),
                        padding=cfg.get("padding", "valid"),
                        activation=act,
                    )
                )
                if base.endswith("Batchnorm"):
                    layers.append(LayerSpec("batchnorm"))
        elif base in ("MaxPooling1D", "MaxPooling2D", "AveragePooling1D", "AveragePooling2D", "MaxPool1D",
                      "MaxPool2D", "AvgPool1D", "AvgPool2D"):  # fmt: skip
            kind = ("max" if base.startswith("Max") else "avg") + "pool" + base[-2:].lower()
            layers.append(
                LayerSpec(
                    kind, pool_size=cfg["pool_size"], strides=cfg.get("strides"), padding=cfg.get("padding", "valid")
                )
            )
        elif base.startswith("Global"):
            kind = ("gmax" if "Max" in base else "gavg") + "pool" + base[-2:].lower()
            if kind not in POOLS:
                raise NotSupportedLayer(f"{L.name}: {cls} is not supported")
            layers.append(LayerSpec(kind))
        elif base == "Flatten":
            layers.append(LayerSpec("flatten"))
        elif base in ("Activation", "ReLU"):
            a = "relu" if base == "ReLU" else _act_name(cfg.get("activation"))
            if base == "Activation" and cls == "QActivation":
                a = _act_name(getattr(L, "activation", cfg.get("activation")))
            if a in ("softmax", "sigmoid") and i == len(ks) - 1:
                continue
            if a not in ACTIVATIONS:
                raise NotSupportedLayer(f"{L.name}: activation {a!r} (supported: relu, linear)")
            layers.append(LayerSpec("activation", activation=a))
        elif base in ("BatchNormalization",):
            layers.append(LayerSpec("batchnorm"))
        elif base == "Softmax" and i == len(ks) - 1:
            continue
        else:
            raise NotSupportedLayer(f"{L.name}: layer type {cls} is not supported by qlearn's network search")
    shape = tuple(int(s) for s in model.input_shape[1:]) if getattr(model, "input_shape", None) else None
    return NetSpec(layers, shape)


def output_size(spec: NetSpec, input_shape) -> list[tuple]:
    """Shape of each layer's output for one sample (no framework needed)."""
    shape = tuple(input_shape)
    out = []
    for l in spec.layers:
        c = l.cfg
        if l.kind == "dense":
            shape = shape[:-1] + (c["units"],)
        elif l.kind in ("conv1d", "conv2d") or l.kind in ("maxpool1d", "maxpool2d", "avgpool1d", "avgpool2d"):
            k = c["kernel_size"] if l.kind.startswith("conv") else c["pool_size"]
            s = c["strides"]
            sp = []
            for n, kk, ss in zip(shape[:-1], k, s, strict=True):
                sp.append(math.ceil(n / ss) if c["padding"] == "same" else (n - kk) // ss + 1)
            shape = tuple(sp) + ((c["filters"],) if l.kind.startswith("conv") else (shape[-1],))
        elif l.kind.startswith("g"):
            shape = (shape[-1],)
        elif l.kind == "flatten":
            shape = (int(math.prod(shape)),)
        out.append(shape)
    return out

"""Search space of the network families (``qkeras_net``, ``hgq2_net``) of :func:`qlearn.search`."""

from __future__ import annotations

from dataclasses import dataclass

from .spec import NetSpec, cnn, mlp


@dataclass
class NetSpace:
    """What the search varies for quantized networks.

    Args:
        granularity: ``"layer"``: bit widths and width factors per layer (as AutoQKeras); ``"model"``: one value
            for the whole network (fewer trials needed).
        weight_bits: Range of qkeras-v3 kernel bit widths.
        act_bits: Range of qkeras-v3 activation bit widths.
        act_integer: Range of qkeras-v3 activation integer bits.
        width_factors: Multipliers tried for the width of each hidden layer of a given model; ``None`` keeps the
            model's widths.
        beta0: Range of HGQ2's EBOPs regularization strength (log scale).
        weight_bits0: Range of HGQ2's starting weight bit width.
        act_frac0: Range of HGQ2's starting fractional activation bits.
        mlp_depth: Hidden layers of the MLP template (used when no model is given and inputs are feature vectors).
        mlp_units: Units per hidden layer of the MLP template (log scale).
        cnn_blocks: Conv blocks of the CNN template (inputs with a spatial axis and channels).
        cnn_filters: Filters per conv block of the CNN template (log scale).
        cnn_dense: Units of the CNN template's dense layer (log scale).
    """

    granularity: str = "layer"
    weight_bits: tuple = (2, 8)
    act_bits: tuple = (3, 10)
    act_integer: tuple = (1, 4)
    width_factors: tuple | None = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    beta0: tuple = (1e-7, 1e-4)
    weight_bits0: tuple = (3, 8)
    act_frac0: tuple = (2, 6)
    mlp_depth: tuple = (1, 3)
    mlp_units: tuple = (4, 64)
    cnn_blocks: tuple = (1, 2)
    cnn_filters: tuple = (2, 16)
    cnn_dense: tuple = (8, 64)

    def __post_init__(self):
        if self.granularity not in ("layer", "model"):
            raise ValueError("granularity must be 'layer' or 'model'")


def sample_spec(trial, base: NetSpec | None, input_shape, space: NetSpace) -> tuple[NetSpec, object]:
    """(spec, width factors) for one trial: the given model with searched widths, or a searched template."""
    if base is not None:
        hid = base.hidden
        if not space.width_factors or not hid:
            return base, 1.0
        choices = list(space.width_factors)
        if space.granularity == "model":
            return base, trial.suggest_categorical("width", choices)
        return base, [trial.suggest_categorical(f"width{k}", choices) for k in range(len(hid))]
    if len(input_shape) == 1:
        d = trial.suggest_int("depth", *space.mlp_depth)
        if space.granularity == "model":
            u = trial.suggest_int("units", *space.mlp_units, log=True)
            hidden = [u] * d
        else:
            hidden = [trial.suggest_int(f"units{k}", *space.mlp_units, log=True) for k in range(d)]
        return mlp(hidden, 1, tuple(input_shape)), 1.0
    nb = trial.suggest_int("blocks", *space.cnn_blocks)
    filters = [trial.suggest_int(f"filters{k}", *space.cnn_filters, log=True) for k in range(nb)]
    dense = trial.suggest_int("dense", *space.cnn_dense, log=True)
    return cnn(tuple(input_shape), filters=filters, dense=(dense,)), 1.0


def sample_qkeras_quant(trial, n_weighted: int, space: NetSpace) -> list[dict]:
    """Per-layer (or whole-model) qkeras-v3 quantizer settings."""

    def one(tag):
        return dict(
            weight_bits=trial.suggest_int(f"wbits{tag}", *space.weight_bits),
            weight_integer=0,
            act_bits=trial.suggest_int(f"abits{tag}", *space.act_bits),
            act_integer=trial.suggest_int(f"aint{tag}", *space.act_integer),
        )

    if space.granularity == "model":
        q = one("")
        return [dict(q) for _ in range(n_weighted)]
    qs = [one(k) for k in range(n_weighted - 1)]
    # the output layer has no activation quantizer: only its weights are searched
    qs.append(dict(weight_bits=trial.suggest_int(f"wbits{n_weighted - 1}", *space.weight_bits), weight_integer=0))
    return qs


def sample_hgq2(trial, space: NetSpace) -> dict:
    """HGQ2 settings: regularization strength (optionally ramped up during training) and starting bit widths."""
    beta0 = trial.suggest_float("beta0", *space.beta0, log=True)
    ramp = trial.suggest_categorical("beta_ramp", [1.0, 10.0, 100.0])
    return dict(
        beta0=beta0,
        beta_final=beta0 * ramp if ramp > 1 else None,
        weight_bits0=trial.suggest_int("wbits0", *space.weight_bits0),
        act_frac0=trial.suggest_int("afrac0", *space.act_frac0),
    )

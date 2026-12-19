"""Quantization-aware fine-tuning of the final affine layer of a QGraph.

Every non-NN, non-tree sklearn model lowers to ``fixed feature map -> affine -> head``
(the feature map is the identity for linear models, [x, x^2] for GaussianNB, kernel
LUTs for SVMs, ...).  QAT therefore trains the affine weights against the *exact
integer features* produced by the quantized graph, with fake-quantized weights and a
straight-through estimator, optionally followed by a greedy integer refinement pass
that flips individual weights by +-1 LSB when that lowers the loss.

The losses mirror the heads: logistic (Threshold), softmax cross-entropy (ArgMax),
squared error (Output).  Because the head only looks at the accumulator, the forward
pass used here equals the bit-exact emulator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ir import FOvoVote, QAffine, QArgMax, QGraph, QOutput, QOvoVote, QThreshold


@dataclass
class QATConfig:
    """Settings of quantization-aware fine-tuning (:func:`~qlearn.qat_finetune`).

    Args:
        epochs: Training epochs (Adam, straight-through estimator for the fake-quantized weights).
        lr: Learning rate.
        batch_size: Mini-batch size.
        l2: L2 penalty on the weights.
        greedy_passes: Passes of greedy +-1 LSB integer refinement after training; 0 disables it.
        greedy_max_weights: Skip the refinement for layers with more weights than this.
        seed: Random seed.
        verbose: Print the score every 10 epochs.
    """

    epochs: int = 200
    lr: float = 0.01
    batch_size: int = 256
    l2: float = 1e-4
    greedy_passes: int = 1  # 0 disables integer refinement
    greedy_max_weights: int = 1024  # skip refinement for larger layers
    seed: int = 0
    verbose: bool = False


def _target_affine(g: QGraph):
    head = g.ops[-1]
    if not isinstance(head, (QArgMax, QThreshold, QOutput, QOvoVote)):
        raise NotImplementedError(
            f"QAT not available for head {type(head).__name__} (supported: ArgMax, Threshold, OvoVote, Output)"
        )
    k = len(g.ops) - 2
    if k < 0 or not isinstance(g.ops[k], QAffine) or g.ops[k].requantizes:
        raise NotImplementedError("QAT needs an affine layer directly in front of the head")
    return k, g.ops[k], head


def _loss_grad(Z, Y, head, w_classes=None):
    """Return loss and dL/dZ (mean over samples)."""
    N = Z.shape[0]
    if isinstance(head, QThreshold):
        z = Z[:, 0]
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
        loss = -np.mean(Y * np.log(p + 1e-12) + (1 - Y) * np.log(1 - p + 1e-12))
        return loss, ((p - Y) / N)[:, None]
    if isinstance(head, QOvoVote):
        # pairwise logistic loss: pair (i, j) sees only samples of class i or j, target 'i wins'
        G = np.zeros_like(Z)
        loss = 0.0
        for p, (i, j) in enumerate(FOvoVote(head.n_classes).pairs()):
            m = (Y == i) | (Y == j)
            if not m.any():
                continue
            t = (Y[m] == i).astype(np.float64)
            pr = 1.0 / (1.0 + np.exp(-np.clip(Z[m, p], -60, 60)))
            loss -= np.sum(t * np.log(pr + 1e-12) + (1 - t) * np.log(1 - pr + 1e-12)) / N
            G[m, p] = (pr - t) / N
        return loss, G
    if isinstance(head, QArgMax):
        Zs = Z - Z.max(1, keepdims=True)
        E = np.exp(Zs)
        P = E / E.sum(1, keepdims=True)
        loss = -np.mean(np.log(P[np.arange(N), Y] + 1e-12))
        P[np.arange(N), Y] -= 1
        return loss, P / N
    D = Z - Y
    return 0.5 * np.mean((D**2).sum(1)), D / N


def _metric(Z, Y, head):
    if isinstance(head, QThreshold):
        return np.mean((Z[:, 0] > 0) == (Y > 0.5))
    if isinstance(head, QArgMax):
        return np.mean(np.argmax(Z, 1) == Y)
    if isinstance(head, QOvoVote):
        return np.mean(FOvoVote(head.n_classes).forward(Z) == Y)
    return -np.mean((Z - Y) ** 2)


def qat_finetune(g: QGraph, X, y, cfg: QATConfig = None, X_val=None, y_val=None) -> dict:
    """Fine-tune the final affine layer of ``g`` in place.

    Args:
        g: Quantized graph with an affine layer directly in front of an ArgMax, Threshold, OvoVote or
            Output head.
        X: Training inputs.
        y: Training targets.
        cfg: Fine-tuning settings.
        X_val: Inputs used to pick the best epoch (default: the training data).
        y_val: Targets for ``X_val``.

    Returns:
        ``{"score_before", "score_after", "layer", "metric"}``; the score is accuracy for classifiers and
        negative MSE for regressors, measured with the exact integer forward pass.
    """
    cfg = cfg or QATConfig()
    rng = np.random.default_rng(cfg.seed)
    k, aff, head = _target_affine(g)

    def features(Xs):
        c = g.forward_codes(g.quantize_input(Xs), upto=k)
        return c.astype(np.float64) * aff.in_type.lsb

    def targets(ys):
        if g.task == "classify":
            idx = {v: i for i, v in enumerate(g.labels.tolist())}
            t = np.array([idx[v] for v in np.asarray(ys).tolist()])
            return t.astype(np.float64) if isinstance(head, QThreshold) else t
        return np.asarray(ys, dtype=np.float64).reshape(len(ys), -1)

    F, Y = features(X), targets(y)
    if X_val is not None:
        Fv, Yv = features(X_val), targets(y_val)
    else:
        Fv, Yv = F, Y

    wt = aff.w_type
    acc_lsb = aff.in_type.lsb * wt.lsb

    def fq(W):  # fake quantization of weights
        return np.clip(np.floor(W / wt.lsb + 0.5), wt.lo, wt.hi) * wt.lsb

    W = aff.W.astype(np.float64) * wt.lsb  # start from the PTQ point (= sklearn solution)
    b = aff.b.astype(np.float64) * acc_lsb

    def exact_Z(Wc, bc, Fs):  # what the hardware computes (integer codes -> float)
        return Fs @ (Wc * wt.lsb).T + bc * acc_lsb

    def score_int(Wc, bc):
        return _metric(exact_Z(Wc, bc, Fv), Yv, head)

    best = (score_int(aff.W, aff.b), aff.W.copy(), aff.b.copy())
    start_score = best[0]

    # Adam
    mW, vW, mb, vb = (np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b))
    t = 0
    N = F.shape[0]
    for ep in range(cfg.epochs):
        perm = rng.permutation(N)
        for s in range(0, N, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            Z = F[idx] @ fq(W).T + b
            _, dZ = _loss_grad(Z, Y[idx], head)
            gW = dZ.T @ F[idx] + cfg.l2 * W  # STE: d fq(W)/dW = 1
            gb = dZ.sum(0)
            t += 1
            for p, gp, m_, v_ in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m_ *= 0.9
                m_ += 0.1 * gp
                v_ *= 0.999
                v_ += 0.001 * gp * gp
                p -= cfg.lr * (m_ / (1 - 0.9**t)) / (np.sqrt(v_ / (1 - 0.999**t)) + 1e-8)
        if ep % 10 == 9 or ep == cfg.epochs - 1:
            Wc = np.clip(np.floor(W / wt.lsb + 0.5), wt.lo, wt.hi).astype(np.int64)
            bc = np.round(b / acc_lsb).astype(np.int64)
            sc = score_int(Wc, bc)
            if sc > best[0]:
                best = (sc, Wc, bc)
            if cfg.verbose:
                print(f"epoch {ep + 1}: score {sc:.4f} (best {best[0]:.4f})")

    sc, Wc, bc = best
    # greedy integer refinement on the training loss
    if cfg.greedy_passes and Wc.size <= cfg.greedy_max_weights:

        def tl(Wi, bi):
            return _loss_grad(exact_Z(Wi, bi, F), Y, head)[0]

        cur = tl(Wc, bc)
        for _ in range(cfg.greedy_passes):
            improved = False
            for o in range(Wc.shape[0]):
                for i in range(Wc.shape[1]):
                    for d in (1, -1):
                        v = Wc[o, i] + d
                        if v < wt.lo or v > wt.hi:
                            continue
                        Wc[o, i] = v
                        l2 = tl(Wc, bc)
                        if l2 < cur - 1e-12:
                            cur, improved = l2, True
                            break
                        Wc[o, i] = v - d
            if not improved:
                break
        sc2 = score_int(Wc, bc)
        if sc2 >= sc:
            sc = sc2
        else:
            sc, Wc, bc = best

    new = QAffine(Wc, wt, bc, aff.in_type, rounding=aff.rounding, overflow=aff.overflow)
    g.ops[k] = new
    return {
        "score_before": float(start_score),
        "score_after": float(sc),
        "layer": k,
        "metric": "accuracy" if g.task == "classify" else "-mse",
    }

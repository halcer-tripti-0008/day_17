"""Adam, gradient clipping and the training loop for :class:`TinyTransformer`."""

from __future__ import annotations

import numpy as np


def clip_gradients(grads: dict[str, np.ndarray], max_norm: float) -> tuple[float, float]:
    """In-place global-norm clipping. Returns ``(raw_norm, applied_scale)``."""
    if max_norm <= 0:
        raise ValueError("max_norm must be > 0")
    norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
    if norm > max_norm:
        scale = float(max_norm / (norm + 1e-12))
        for g in grads.values():
            g *= scale
        return norm, scale
    return norm, 1.0


def init_adam(params: dict[str, np.ndarray]) -> dict:
    """Allocate first/second moments matching ``params``."""
    return {
        "t": 0,
        "m": {k: np.zeros_like(v) for k, v in params.items()},
        "v": {k: np.zeros_like(v) for k, v in params.items()},
    }


def adam_update(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    state: dict,
    *,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    """One in-place Adam step. ``params`` and ``grads`` must have identical keys."""
    if lr <= 0:
        raise ValueError("lr must be > 0")
    if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
        raise ValueError("beta1 and beta2 must be in [0, 1)")
    if eps <= 0:
        raise ValueError("eps must be > 0")
    if set(params) != set(grads):
        raise ValueError("params and grads have different keys")
    state["t"] += 1
    t = state["t"]
    for key in params:
        p = params[key]
        g = np.asarray(grads[key], dtype=np.float64)
        if g.shape != p.shape:
            raise ValueError(f"gradient {key} shape {g.shape} != parameter {p.shape}")
        m = beta1 * state["m"][key] + (1.0 - beta1) * g
        v = beta2 * state["v"][key] + (1.0 - beta2) * (g * g)
        state["m"][key] = m
        state["v"][key] = v
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def train_transformer(
    model,
    X,
    Y,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.01,
    clip_norm: float | None = 5.0,
    seed: int = 0,
    val: tuple[np.ndarray, np.ndarray] | None = None,
    verbose: bool = False,
    logger=print,
) -> list[dict]:
    """Train ``model`` with Adam and return one history record per epoch.

    Batch gradients are combined as a token-weighted average, so a short final
    batch does not get the same weight as a full one.  Shuffling uses a local
    ``np.random.default_rng(seed)`` and does not disturb global NumPy state.
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    if X.ndim != 2 or Y.shape != X.shape:
        raise ValueError("X and Y must be 2-D arrays with the same shape")
    if X.shape[0] < 1:
        raise ValueError("training set is empty")
    if (
        not isinstance(epochs, (int, np.integer))
        or isinstance(epochs, bool)
        or int(epochs) < 1
    ):
        raise ValueError("epochs must be >= 1")
    if (
        not isinstance(batch_size, (int, np.integer))
        or isinstance(batch_size, bool)
        or int(batch_size) < 1
    ):
        raise ValueError("batch_size must be >= 1")
    if lr <= 0:
        raise ValueError("lr must be > 0")
    if clip_norm is not None and clip_norm <= 0:
        raise ValueError("clip_norm must be > 0 or None")

    params = model.params
    state = init_adam(params)
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    history: list[dict] = []

    for epoch in range(1, int(epochs) + 1):
        order = rng.permutation(n)
        total_tokens = 0
        total_loss = 0.0
        correct = 0.0
        accum = {k: np.zeros_like(v) for k, v in params.items()}

        for start in range(0, n, int(batch_size)):
            idx = order[start:start + int(batch_size)]
            result = model.loss_and_grads(X[idx], Y[idx])
            nt = result.n_tokens
            total_tokens += nt
            total_loss += result.loss * nt
            correct += result.accuracy * nt
            for key in accum:
                accum[key] += result.grads[key] * nt

        for key in accum:
            accum[key] /= total_tokens

        raw_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in accum.values())))
        if clip_norm is not None:
            clip_gradients(accum, float(clip_norm))
        adam_update(params, accum, state, lr=lr)

        record: dict = {
            "epoch": epoch,
            "train_loss": float(total_loss / total_tokens),
            "train_accuracy": float(correct / total_tokens),
            "grad_norm": raw_norm,
        }
        if val is not None:
            metrics = model.evaluate(val[0], val[1])
            record["val_loss"] = metrics["loss"]
            record["val_perplexity"] = metrics["perplexity"]
            record["val_token_accuracy"] = metrics["token_accuracy"]
        history.append(record)
        if verbose and (epoch == 1 or epoch == epochs or epoch % 10 == 0):
            msg = (
                f"epoch {epoch:3d} | train loss {record['train_loss']:.4f} "
                f"| train acc {record['train_accuracy']:.3f}"
            )
            if "val_loss" in record:
                msg += f" | val loss {record['val_loss']:.4f} | val acc {record['val_token_accuracy']:.3f}"
            logger(msg)

    return history

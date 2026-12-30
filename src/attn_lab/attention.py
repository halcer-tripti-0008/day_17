"""Scaled dot-product attention and multi-head attention, with backward passes.

Conventions used throughout the project
---------------------------------------
* ``Q`` has shape ``(..., Tq, d_k)``, ``K`` has ``(..., Tk, d_k)`` and ``V``
  has ``(..., Tk, d_v)``.  Leading dimensions are batch/head axes.
* A mask is a **boolean allow-mask**: ``True`` means "this key may be attended
  to", ``False`` means "set the score to -inf before softmax".  This is the
  opposite convention from additive ``-inf`` masks, and is chosen because it is
  harder to get wrong silently.
* ``causal_mask(T)`` is lower-triangular with ones on the diagonal, so query
  ``i`` may read keys ``0..i`` only.  ``None`` means every query reads every key
  (bidirectional attention).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along ``axis``."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        raise ValueError("softmax needs a non-empty array")
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(seq_len: int) -> np.ndarray:
    """Boolean ``(seq_len, seq_len)`` allow-mask: key ``j`` visible if ``j <= i``."""
    if (
        not isinstance(seq_len, (int, np.integer))
        or isinstance(seq_len, bool)
        or int(seq_len) < 1
    ):
        raise ValueError("seq_len must be a positive integer")
    seq_len = int(seq_len)
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def _check_qkv(Q, K, V) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if Q.ndim < 2 or K.ndim < 2 or V.ndim < 2:
        raise ValueError("Q, K and V must have at least two dimensions")
    if not (Q.ndim == K.ndim == V.ndim):
        raise ValueError("Q, K and V must have the same number of dimensions")
    if Q.shape[:-2] != K.shape[:-2] or Q.shape[:-2] != V.shape[:-2]:
        raise ValueError(
            f"batch dimensions differ: Q {Q.shape[:-2]}, K {K.shape[:-2]}, V {V.shape[:-2]}"
        )
    if Q.shape[-1] < 1 or K.shape[-1] < 1 or V.shape[-1] < 1:
        raise ValueError("feature dimensions must be non-empty")
    if Q.shape[-2] < 1 or K.shape[-2] < 1:
        raise ValueError("sequence lengths must be non-empty")
    if Q.shape[-1] != K.shape[-1]:
        raise ValueError(
            f"Q and K must have the same feature size, got {Q.shape[-1]} and {K.shape[-1]}"
        )
    if K.shape[-2] != V.shape[-2]:
        raise ValueError(
            f"K and V must have the same number of keys, got {K.shape[-2]} and {V.shape[-2]}"
        )
    if not (np.all(np.isfinite(Q)) and np.all(np.isfinite(K)) and np.all(np.isfinite(V))):
        raise ValueError("Q, K and V must contain only finite values")
    return Q, K, V


def _prepare_mask(mask, scores_shape: tuple[int, ...]) -> np.ndarray:
    if mask is None:
        return np.ones(scores_shape, dtype=bool)
    arr = np.asarray(mask)
    if arr.dtype != np.bool_:
        raise ValueError("mask must be a boolean allow-mask (True = allowed)")
    try:
        full = np.broadcast_to(arr, scores_shape)
    except ValueError as exc:
        raise ValueError(
            f"mask shape {arr.shape} is not broadcastable to scores {scores_shape}"
        ) from exc
    if not np.all(full.any(axis=-1)):
        raise ValueError("every query row must allow at least one key")
    return full


def scaled_dot_product_attention(
    Q, K, V, mask=None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(output, weights)`` for scaled dot-product attention.

    ``scores = Q K^T / sqrt(d_k)``
    ``weights = softmax(masked scores, axis=-1)``
    ``output = weights V``
    """
    Q, K, V = _check_qkv(Q, K, V)
    scale = 1.0 / np.sqrt(Q.shape[-1])
    scores = (Q @ np.swapaxes(K, -1, -2)) * scale
    allow = _prepare_mask(mask, scores.shape)
    masked = np.where(allow, scores, -np.inf)
    weights = softmax(masked, axis=-1)
    output = weights @ V
    return output, weights


@dataclass(frozen=True)
class AttentionCache:
    Q: np.ndarray
    K: np.ndarray
    V: np.ndarray
    weights: np.ndarray
    mask: np.ndarray
    scale: float

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (*self.weights.shape[:-1], self.V.shape[-1])


def attention_forward(Q, K, V, mask=None) -> tuple[np.ndarray, AttentionCache]:
    """Forward pass that also returns the cache needed by :func:`attention_backward`."""
    Q, K, V = _check_qkv(Q, K, V)
    scale = 1.0 / np.sqrt(Q.shape[-1])
    scores = (Q @ np.swapaxes(K, -1, -2)) * scale
    allow = _prepare_mask(mask, scores.shape)
    weights = softmax(np.where(allow, scores, -np.inf), axis=-1)
    output = weights @ V
    cache = AttentionCache(Q=Q, K=K, V=V, weights=weights, mask=allow, scale=scale)
    return output, cache


def attention_backward(dO, cache: AttentionCache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backpropagate through attention. Returns ``(dQ, dK, dV)``."""
    dO = np.asarray(dO, dtype=np.float64)
    if dO.shape != cache.output_shape:
        raise ValueError(f"dO shape {dO.shape} != expected {cache.output_shape}")
    P = cache.weights
    V = cache.V
    dP = dO @ np.swapaxes(V, -1, -2)                 # (..., Tq, Tk)

    # Softmax Jacobian-vector product: dS = P * (dP - sum(dP * P)).
    dS = P * (dP - np.sum(dP * P, axis=-1, keepdims=True))
    # Masked positions already have P = 0, so dS is exactly zero there.
    dS = dS * cache.scale
    dQ = dS @ cache.K
    dK = np.swapaxes(dS, -1, -2) @ cache.Q
    dV = np.swapaxes(P, -1, -2) @ dO
    return dQ, dK, dV


class MultiHeadAttention:
    """Multi-head self-attention with an output projection.

    Shapes for input ``X`` ``(B, T, d_model)``::

        Q, K, V   (B, T, d_model)  ->  (B, H, T, d_head)  where d_head = d_model / H
        scores    (B, H, T, T)
        context   (B, H, T, d_head) -> concat (B, T, d_model)
        output    (B, T, d_model)
    """

    PARAM_NAMES: tuple[str, ...] = (
        "Wq", "bq", "Wk", "bk", "Wv", "bv", "Wo", "bo",
    )

    def __init__(self, d_model: int, n_heads: int, *, rng=None, seed: int = 0) -> None:
        if int(d_model) < 1:
            raise ValueError("d_model must be >= 1")
        if int(n_heads) < 1:
            raise ValueError("n_heads must be >= 1")
        if int(d_model) % int(n_heads) != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        rng = np.random.default_rng(seed) if rng is None else rng
        # Xavier-scaled dense projections. Biases start at zero.
        std = 1.0 / np.sqrt(self.d_model)
        self.Wq = rng.normal(0.0, std, (self.d_model, self.d_model))
        self.bq = np.zeros(self.d_model)
        self.Wk = rng.normal(0.0, std, (self.d_model, self.d_model))
        self.bk = np.zeros(self.d_model)
        self.Wv = rng.normal(0.0, std, (self.d_model, self.d_model))
        self.bv = np.zeros(self.d_model)
        self.Wo = rng.normal(0.0, std, (self.d_model, self.d_model))
        self.bo = np.zeros(self.d_model)

    @property
    def params(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in self.PARAM_NAMES}

    @property
    def param_count(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    # ------------------------------------------------------------------ #
    def _split_heads(self, X: np.ndarray) -> np.ndarray:
        """(B, T, d_model) -> (B, H, T, d_head)."""
        B, T, _ = X.shape
        return X.reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

    def _merge_heads(self, X: np.ndarray) -> np.ndarray:
        """(B, H, T, d_head) -> (B, T, d_model)."""
        B, H, T, dh = X.shape
        return X.transpose(0, 2, 1, 3).reshape(B, T, H * dh)

    # ------------------------------------------------------------------ #
    def forward(self, X, mask=None) -> tuple[np.ndarray, dict]:
        """Self-attention over ``X`` ``(B, T, d_model)``; returns output and cache."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3:
            raise ValueError(f"X must be (batch, time, d_model), got {X.shape}")
        B, T, D = X.shape
        if T < 1:
            raise ValueError("sequence length must be >= 1")
        if D != self.d_model:
            raise ValueError(f"expected d_model={self.d_model}, got {D}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")

        Q = X @ self.Wq + self.bq
        K = X @ self.Wk + self.bk
        V = X @ self.Wv + self.bv
        Qh, Kh, Vh = self._split_heads(Q), self._split_heads(K), self._split_heads(V)

        ctx_h, attn_cache = attention_forward(Qh, Kh, Vh, mask=mask)
        concat = self._merge_heads(ctx_h)          # (B, T, D)
        output = concat @ self.Wo + self.bo

        cache = {
            "X": X,
            "Q": Q, "K": K, "V": V,
            "Qh": Qh, "Kh": Kh, "Vh": Vh,
            "concat": concat,
            "ctx_h": ctx_h,
            "attn": attn_cache,
            "output": output,
        }
        return output, cache

    def backward(self, dout, cache: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return ``(dX, grads)`` for all eight parameters."""
        dout = np.asarray(dout, dtype=np.float64)
        if dout.shape != cache["output"].shape:
            raise ValueError(f"dout shape {dout.shape} != output {cache['output'].shape}")
        B, T, D = cache["X"].shape

        dout2 = dout.reshape(B * T, D)
        concat2 = cache["concat"].reshape(B * T, D)
        grads: dict[str, np.ndarray] = {}
        grads["Wo"] = concat2.T @ dout2
        grads["bo"] = dout2.sum(axis=0)

        dconcat = (dout2 @ self.Wo.T).reshape(B, T, self.n_heads, self.d_head)
        dctx_h = dconcat.transpose(0, 2, 1, 3)
        dQh, dKh, dVh = attention_backward(dctx_h, cache["attn"])

        # Merge heads and flatten the batch/time axes for the projection gradients.
        dQ = self._merge_heads(dQh).reshape(B * T, D)
        dK = self._merge_heads(dKh).reshape(B * T, D)
        dV = self._merge_heads(dVh).reshape(B * T, D)
        X2 = cache["X"].reshape(B * T, D)

        grads["Wq"] = X2.T @ dQ
        grads["bq"] = dQ.sum(axis=0)
        grads["Wk"] = X2.T @ dK
        grads["bk"] = dK.sum(axis=0)
        grads["Wv"] = X2.T @ dV
        grads["bv"] = dV.sum(axis=0)

        dX = (dQ @ self.Wq.T + dK @ self.Wk.T + dV @ self.Wv.T).reshape(B, T, D)
        return dX, grads

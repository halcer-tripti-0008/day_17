"""Building blocks around attention: LayerNorm, GELU FFN and a pre-norm block.

A block is::

    a  = LayerNorm(x)
    m  = MultiHeadAttention(a, mask)
    h  = x + m                       # residual 1
    b  = LayerNorm(h)
    f  = FeedForward(b)              # Linear -> GELU -> Linear
    y  = h + f                       # residual 2

This is the GPT-style **pre-norm** arrangement: normalization sits inside the
residual branch, so the residual path from input to output is an identity.
"""

from __future__ import annotations

import math

import numpy as np

from .attention import MultiHeadAttention

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def gelu(x: np.ndarray) -> np.ndarray:
    """Tanh approximation of GELU (the variant used by GPT-2)."""
    x = np.asarray(x, dtype=np.float64)
    u = SQRT_2_OVER_PI * (x + 0.044715 * x**3)
    return 0.5 * x * (1.0 + np.tanh(u))


def gelu_backward(x: np.ndarray, dout: np.ndarray) -> np.ndarray:
    """Analytic derivative of :func:`gelu`, multiplied by upstream ``dout``."""
    x = np.asarray(x, dtype=np.float64)
    dout = np.asarray(dout, dtype=np.float64)
    u = SQRT_2_OVER_PI * (x + 0.044715 * x**3)
    t = np.tanh(u)
    du_dx = SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x**2)
    dy_dx = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du_dx
    return dout * dy_dx


class LayerNorm:
    """Layer normalization over the last axis with learnable scale and shift."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        if int(d_model) < 1:
            raise ValueError("d_model must be >= 1")
        if eps <= 0:
            raise ValueError("eps must be > 0")
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.gamma = np.ones(self.d_model)
        self.beta = np.zeros(self.d_model)

    @property
    def params(self) -> dict[str, np.ndarray]:
        return {"gamma": self.gamma, "beta": self.beta}

    def forward(self, X) -> tuple[np.ndarray, dict]:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim < 2 or X.shape[-1] != self.d_model:
            raise ValueError(f"expected (..., {self.d_model}), got {X.shape}")
        mean = X.mean(axis=-1, keepdims=True)
        var = ((X - mean) ** 2).mean(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        xhat = (X - mean) * inv_std
        out = xhat * self.gamma + self.beta
        return out, {"xhat": xhat, "inv_std": inv_std}

    def backward(self, dout, cache: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        dout = np.asarray(dout, dtype=np.float64)
        xhat = cache["xhat"]
        inv_std = cache["inv_std"]
        if dout.shape != xhat.shape:
            raise ValueError(f"dout shape {dout.shape} != input {xhat.shape}")
        axes = tuple(range(dout.ndim - 1))
        dgamma = np.sum(dout * xhat, axis=axes)
        dbeta = np.sum(dout, axis=axes)

        dxhat = dout * self.gamma
        D = self.d_model
        # dx = inv_std / D * (D*dxhat - sum(dxhat) - xhat * sum(dxhat*xhat))
        dx = (inv_std / D) * (
            D * dxhat
            - np.sum(dxhat, axis=-1, keepdims=True)
            - xhat * np.sum(dxhat * xhat, axis=-1, keepdims=True)
        )
        return dx, {"gamma": dgamma, "beta": dbeta}


class FeedForward:
    """Position-wise MLP: ``Linear(d_model -> d_ff) -> GELU -> Linear(d_ff -> d_model)``."""

    PARAM_NAMES: tuple[str, ...] = ("W1", "b1", "W2", "b2")

    def __init__(self, d_model: int, d_ff: int, *, rng=None, seed: int = 0) -> None:
        if int(d_model) < 1 or int(d_ff) < 1:
            raise ValueError("d_model and d_ff must be >= 1")
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        rng = np.random.default_rng(seed) if rng is None else rng
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(self.d_model), (self.d_model, self.d_ff))
        self.b1 = np.zeros(self.d_ff)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(self.d_ff), (self.d_ff, self.d_model))
        self.b2 = np.zeros(self.d_model)

    @property
    def params(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in self.PARAM_NAMES}

    def forward(self, X) -> tuple[np.ndarray, dict]:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim < 2 or X.shape[-1] != self.d_model:
            raise ValueError(f"expected (..., {self.d_model}), got {X.shape}")
        hidden_pre = X @ self.W1 + self.b1
        hidden = gelu(hidden_pre)
        out = hidden @ self.W2 + self.b2
        return out, {"X": X, "hidden_pre": hidden_pre, "hidden": hidden}

    def backward(self, dout, cache: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        dout = np.asarray(dout, dtype=np.float64)
        X = cache["X"]
        hidden = cache["hidden"]
        if dout.shape != X.shape:
            raise ValueError(f"dout shape {dout.shape} != input {X.shape}")
        dout2 = dout.reshape(-1, self.d_model)
        hidden2 = hidden.reshape(-1, self.d_ff)
        X2 = X.reshape(-1, self.d_model)

        grads = {
            "W2": hidden2.T @ dout2,
            "b2": dout2.sum(axis=0),
        }
        dhidden = dout2 @ self.W2.T
        dpre = gelu_backward(cache["hidden_pre"].reshape(-1, self.d_ff), dhidden)
        grads["W1"] = X2.T @ dpre
        grads["b1"] = dpre.sum(axis=0)
        dX = (dpre @ self.W1.T).reshape(X.shape)
        return dX, grads


class TransformerBlock:
    """Pre-norm Transformer block: attention residual followed by FFN residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        eps: float = 1e-5,
        rng=None,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed) if rng is None else rng
        self.ln1 = LayerNorm(d_model, eps=eps)
        self.attn = MultiHeadAttention(d_model, n_heads, rng=rng)
        self.ln2 = LayerNorm(d_model, eps=eps)
        self.ffn = FeedForward(d_model, d_ff, rng=rng)
        self.d_model = int(d_model)

    @property
    def params(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for prefix, module in (("ln1", self.ln1), ("attn", self.attn),
                               ("ln2", self.ln2), ("ffn", self.ffn)):
            for name, value in module.params.items():
                out[f"{prefix}.{name}"] = value
        return out

    @property
    def param_count(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def forward(self, X, mask=None) -> tuple[np.ndarray, dict]:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3 or X.shape[-1] != self.d_model:
            raise ValueError(f"X must be (batch, time, {self.d_model}), got {X.shape}")

        a, ln1_cache = self.ln1.forward(X)
        m, attn_cache = self.attn.forward(a, mask=mask)
        h = X + m

        b, ln2_cache = self.ln2.forward(h)
        f, ffn_cache = self.ffn.forward(b)
        out = h + f

        cache = {
            "ln1": ln1_cache,
            "attn": attn_cache,
            "ln2": ln2_cache,
            "ffn": ffn_cache,
            "h": h,
            "out": out,
        }
        return out, cache

    def backward(self, dout, cache: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        dout = np.asarray(dout, dtype=np.float64)
        if dout.shape != cache["out"].shape:
            raise ValueError(f"dout shape {dout.shape} != output {cache['out'].shape}")
        grads: dict[str, np.ndarray] = {}

        # y = h + f  -> both branches receive dout.
        db, ffn_grads = self.ffn.backward(dout, cache["ffn"])
        for name, value in ffn_grads.items():
            grads[f"ffn.{name}"] = value
        dh_from_ffn, ln2_grads = self.ln2.backward(db, cache["ln2"])
        for name, value in ln2_grads.items():
            grads[f"ln2.{name}"] = value
        dh = dout + dh_from_ffn

        # h = x + m  -> both branches receive dh.
        da, attn_grads = self.attn.backward(dh, cache["attn"])
        for name, value in attn_grads.items():
            grads[f"attn.{name}"] = value
        dx_from_attn, ln1_grads = self.ln1.backward(da, cache["ln1"])
        for name, value in ln1_grads.items():
            grads[f"ln1.{name}"] = value
        dx = dh + dx_from_attn
        return dx, grads

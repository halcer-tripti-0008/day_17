"""A small decoder-only (or bidirectional) Transformer, written in NumPy.

The model is intentionally compact enough to train on a CPU in seconds while
still containing every operation named in the Day 17 brief: token and
positional embeddings, pre-norm Transformer blocks, causal masks, a language
modelling head, and a full hand-derived backward pass.

Setting ``causal=False`` removes the causal mask.  That is valid for offline
per-position tasks (for example sequence tagging) but leaks the future when the
target is the next token; the experiment measures exactly that gap.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .attention import causal_mask
from .layers import LayerNorm, TransformerBlock

PARAM_KEYS = ("tok_emb", "pos_emb", "ln_f.gamma", "ln_f.beta", "b_out")


@dataclass(frozen=True)
class TransformerConfig:
    """Architecture hyper-parameters (everything needed to rebuild the model)."""

    vocab_size: int
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 64
    max_seq_len: int = 32
    causal: bool = True
    tie_weights: bool = True
    eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if self.d_model < 1:
            raise ValueError("d_model must be >= 1")
        if self.n_heads < 1:
            raise ValueError("n_heads must be >= 1")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.d_ff < 1:
            raise ValueError("d_ff must be >= 1")
        if self.max_seq_len < 1:
            raise ValueError("max_seq_len must be >= 1")
        if self.eps <= 0:
            raise ValueError("eps must be > 0")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> "TransformerConfig":
        allowed = {f for f in cls.__dataclass_fields__ if f != "d_head"}
        data = {k: v for k, v in data.items() if k != "d_head"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown config fields: {sorted(unknown)}")
        return cls(**data)


@dataclass
class LossResult:
    loss: float
    grads: dict[str, np.ndarray]
    accuracy: float
    n_tokens: int
    grad_norm: float


def _validate_tokens(X, vocab_size: int, *, name: str = "X", max_len: int | None = None):
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"{name} must be (batch, time), got {X.shape}")
    if X.shape[0] < 1 or X.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty")
    if max_len is not None and X.shape[1] > max_len:
        raise ValueError(f"{name} length {X.shape[1]} exceeds max_seq_len {max_len}")
    if not np.issubdtype(X.dtype, np.integer):
        raise ValueError(f"{name} must be an integer token array")
    if int(X.min()) < 0 or int(X.max()) >= vocab_size:
        raise ValueError(f"{name} contains ids outside [0, {vocab_size})")
    return X.astype(np.int64, copy=False)


def _prepare_targets(X: np.ndarray, Y, mask, vocab_size: int):
    Y = np.asarray(Y)
    if Y.shape != X.shape:
        raise ValueError(f"Y shape {Y.shape} != X shape {X.shape}")
    if not np.issubdtype(Y.dtype, np.integer):
        raise ValueError("Y must be an integer token array")
    if mask is None:
        mask_arr = np.ones(Y.shape, dtype=np.float64)
    else:
        mask_arr = np.asarray(mask, dtype=np.float64)
        if mask_arr.shape != Y.shape:
            raise ValueError("mask must have the same shape as Y")
        if not np.all(np.isfinite(mask_arr)) or np.any(mask_arr < 0):
            raise ValueError("mask weights must be finite and non-negative")
    n = float(mask_arr.sum())
    if n <= 0:
        raise ValueError("mask selects no tokens")
    valid = mask_arr > 0
    labels = Y[valid]
    if labels.size and (int(labels.min()) < 0 or int(labels.max()) >= vocab_size):
        raise ValueError(f"Y contains ids outside [0, {vocab_size})")
    safe = np.where(valid, Y, 0).astype(np.int64)
    return Y.astype(np.int64, copy=False), safe, mask_arr, int(n)


def _clip(grads: dict[str, np.ndarray], clip_norm: float | None):
    norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
    if clip_norm is None:
        return norm, norm
    if clip_norm <= 0:
        raise ValueError("clip_norm must be > 0")
    if norm > clip_norm:
        scale = clip_norm / (norm + 1e-12)
        for g in grads.values():
            g *= scale
        return norm, float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
    return norm, norm


class TinyTransformer:
    """Token-in, per-position-logits-out Transformer.

    ``forward(X)`` maps integer tokens ``(B, T)`` to logits ``(B, T, vocab)``.
    With ``causal=True`` logits at position ``t`` depend only on ``X[:, :t+1]``.
    With ``causal=False`` every position attends to every other position.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 64,
        max_seq_len: int = 32,
        *,
        causal: bool = True,
        tie_weights: bool = True,
        eps: float = 1e-5,
        seed: int = 0,
        embedding_std: float = 0.02,
    ) -> None:
        self.config = TransformerConfig(
            vocab_size=int(vocab_size),
            d_model=int(d_model),
            n_heads=int(n_heads),
            n_layers=int(n_layers),
            d_ff=int(d_ff),
            max_seq_len=int(max_seq_len),
            causal=bool(causal),
            tie_weights=bool(tie_weights),
            eps=float(eps),
        )
        self.dtype = np.float64
        rng = np.random.default_rng(seed)

        V, D = self.config.vocab_size, self.config.d_model
        self.tok_emb = rng.normal(0.0, embedding_std, (V, D))
        self.pos_emb = rng.normal(0.0, embedding_std, (self.config.max_seq_len, D))
        self.blocks = [
            TransformerBlock(
                self.config.d_model,
                self.config.n_heads,
                self.config.d_ff,
                eps=self.config.eps,
                rng=rng,
            )
            for _ in range(self.config.n_layers)
        ]
        self.ln_f = LayerNorm(D, eps=self.config.eps)
        self.b_out = np.zeros(V)
        if self.config.tie_weights:
            self.W_out = None
        else:
            self.W_out = rng.normal(0.0, embedding_std, (D, V))

    # ------------------------------------------------------------------ #
    # Configuration and parameters
    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    @property
    def d_model(self) -> int:
        return self.config.d_model

    @property
    def n_heads(self) -> int:
        return self.config.n_heads

    @property
    def n_layers(self) -> int:
        return self.config.n_layers

    @property
    def d_ff(self) -> int:
        return self.config.d_ff

    @property
    def max_seq_len(self) -> int:
        return self.config.max_seq_len

    @property
    def causal(self) -> bool:
        return self.config.causal

    @property
    def tie_weights(self) -> bool:
        return self.config.tie_weights

    @property
    def params(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "tok_emb": self.tok_emb,
            "pos_emb": self.pos_emb,
        }
        for i, block in enumerate(self.blocks):
            for name, value in block.params.items():
                out[f"blocks.{i}.{name}"] = value
        out["ln_f.gamma"] = self.ln_f.gamma
        out["ln_f.beta"] = self.ln_f.beta
        if self.tie_weights:
            out["b_out"] = self.b_out
        else:
            out["W_out"] = self.W_out
            out["b_out"] = self.b_out
        return out

    @property
    def param_count(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    @property
    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        return {k: tuple(v.shape) for k, v in self.params.items()}

    # ------------------------------------------------------------------ #
    # Forward / backward
    # ------------------------------------------------------------------ #
    def forward(self, X) -> tuple[np.ndarray, dict]:
        """Return ``logits (B, T, V)`` and a cache for :meth:`loss_and_grads`."""
        X = _validate_tokens(X, self.vocab_size, max_len=self.max_seq_len)
        B, T = X.shape
        mask = causal_mask(T) if self.causal else None

        emb = self.tok_emb[X] + self.pos_emb[:T]
        h = emb
        block_caches: list[dict] = []
        for block in self.blocks:
            h, cache_i = block.forward(h, mask=mask)
            block_caches.append(cache_i)

        h_ln, ln_cache = self.ln_f.forward(h)
        if self.tie_weights:
            logits = h_ln @ self.tok_emb.T + self.b_out
        else:
            logits = h_ln @ self.W_out + self.b_out

        cache = {
            "X": X,
            "T": T,
            "emb": emb,
            "block_caches": block_caches,
            "h_final": h,
            "h_ln": h_ln,
            "ln_f": ln_cache,
            "logits": logits,
            "mask": mask,
        }
        return logits, cache

    def loss(self, X, Y, mask=None) -> float:
        logits, _ = self.forward(X)
        X = _validate_tokens(X, self.vocab_size, max_len=self.max_seq_len)
        _, safe, mask_arr, n = _prepare_targets(X, Y, mask, self.vocab_size)
        probs = _softmax(logits)
        picked = np.take_along_axis(probs, safe[..., None], axis=-1)[..., 0]
        return float(-np.sum(np.log(np.clip(picked, 1e-12, None)) * mask_arr) / n)

    def loss_and_grads(self, X, Y, *, mask=None, clip_norm: float | None = None) -> LossResult:
        logits, cache = self.forward(X)
        X = cache["X"]
        _, safe, mask_arr, n = _prepare_targets(X, Y, mask, self.vocab_size)
        B, T = X.shape
        D, V = self.d_model, self.vocab_size
        h_ln = cache["h_ln"]

        probs = _softmax(logits)
        picked = np.take_along_axis(probs, safe[..., None], axis=-1)[..., 0]
        loss = float(-np.sum(np.log(np.clip(picked, 1e-12, None)) * mask_arr) / n)
        accuracy = float(np.sum((np.argmax(probs, axis=-1) == safe) * mask_arr) / n)

        dlogits = probs
        np.put_along_axis(
            dlogits,
            safe[..., None],
            np.take_along_axis(dlogits, safe[..., None], axis=-1) - 1.0,
            axis=-1,
        )
        dlogits *= (mask_arr / n)[..., None]
        dlogits2 = dlogits.reshape(B * T, V)

        grads: dict[str, np.ndarray] = {}
        if self.tie_weights:
            hln2 = h_ln.reshape(B * T, D)
            grads["tok_emb"] = (hln2.T @ dlogits2).T       # (V, D), head path
            grads["b_out"] = dlogits2.sum(axis=0)
            dh_ln = (dlogits2 @ self.tok_emb).reshape(B, T, D)
        else:
            hln2 = h_ln.reshape(B * T, D)
            grads["W_out"] = hln2.T @ dlogits2
            grads["b_out"] = dlogits2.sum(axis=0)
            dh_ln = (dlogits2 @ self.W_out.T).reshape(B, T, D)

        dh, ln_grads = self.ln_f.backward(dh_ln, cache["ln_f"])
        grads["ln_f.gamma"] = ln_grads["gamma"]
        grads["ln_f.beta"] = ln_grads["beta"]

        for i in range(self.n_layers - 1, -1, -1):
            dh, block_grads = self.blocks[i].backward(dh, cache["block_caches"][i])
            for name, value in block_grads.items():
                grads[f"blocks.{i}.{name}"] = value

        # dh is now the gradient with respect to the summed token+position embedding.
        dpos = np.zeros_like(self.pos_emb)
        dpos[:T] = dh.sum(axis=0)
        grads["pos_emb"] = dpos

        dtok = np.zeros_like(self.tok_emb)
        np.add.at(dtok, X.reshape(-1), dh.reshape(B * T, D))
        if self.tie_weights:
            grads["tok_emb"] += dtok
        else:
            grads["tok_emb"] = dtok

        raw_norm, _ = _clip(grads, clip_norm)
        return LossResult(
            loss=loss,
            grads=grads,
            accuracy=accuracy,
            n_tokens=int(n),
            grad_norm=raw_norm,
        )

    # ------------------------------------------------------------------ #
    # Evaluation and persistence
    # ------------------------------------------------------------------ #
    def predict_proba(self, X) -> np.ndarray:
        logits, _ = self.forward(X)
        return _softmax(logits)

    def evaluate(self, X, Y, mask=None) -> dict:
        logits, cache = self.forward(X)
        X = cache["X"]
        _, safe, mask_arr, n = _prepare_targets(X, Y, mask, self.vocab_size)
        probs = _softmax(logits)
        picked = np.take_along_axis(probs, safe[..., None], axis=-1)[..., 0]
        loss = float(-np.sum(np.log(np.clip(picked, 1e-12, None)) * mask_arr) / n)
        accuracy = float(np.sum((np.argmax(probs, axis=-1) == safe) * mask_arr) / n)
        return {
            "loss": loss,
            "perplexity": float(np.exp(min(loss, 50.0))),
            "token_accuracy": accuracy,
            "n_tokens": int(n),
        }

    def save(self, path: str | Path, meta: Mapping | None = None) -> None:
        meta = dict(meta or {})
        meta["model_type"] = "tiny_transformer"
        meta["config"] = self.config.to_dict()
        np.savez_compressed(
            str(path),
            **self.params,
            meta=np.array(json.dumps(meta, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> tuple["TinyTransformer", dict]:
        with np.load(str(path), allow_pickle=False) as data:
            if "meta" not in data:
                raise ValueError("artifact has no metadata")
            meta = json.loads(str(data["meta"]))
            if meta.get("model_type") != "tiny_transformer":
                raise ValueError("artifact is not a tiny transformer")
            cfg = dict(meta["config"])
            cfg.pop("d_head", None)
            model = cls(seed=0, **cfg)
            expected = set(model.params)
            stored = set(data.files) - {"meta"}
            missing = expected - stored
            extra = stored - expected
            if missing or extra:
                raise ValueError(
                    f"artifact parameters do not match config; missing={sorted(missing)}, extra={sorted(extra)}"
                )
            for name in expected:
                value = np.array(data[name], dtype=np.float64)
                if value.shape != model.params[name].shape:
                    raise ValueError(
                        f"parameter {name} has shape {value.shape}, expected {model.params[name].shape}"
                    )
                _set_param(model, name, value)
        return model, meta


def _set_param(model: TinyTransformer, name: str, value: np.ndarray) -> None:
    if name == "tok_emb":
        model.tok_emb = value
    elif name == "pos_emb":
        model.pos_emb = value
    elif name == "b_out":
        model.b_out = value
    elif name == "W_out":
        model.W_out = value
    elif name == "ln_f.gamma":
        model.ln_f.gamma = value
    elif name == "ln_f.beta":
        model.ln_f.beta = value
    elif name.startswith("blocks."):
        _, index, *rest = name.split(".")
        block = model.blocks[int(index)]
        sub = ".".join(rest)
        prefix, attr = sub.split(".", 1)
        setattr(getattr(block, prefix), attr, value)
    else:  # pragma: no cover - guarded by expected-key comparison
        raise KeyError(name)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)

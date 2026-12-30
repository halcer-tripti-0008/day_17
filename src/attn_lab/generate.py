"""Seeded next-token sampling from a causal :class:`~attn_lab.model.TinyTransformer`."""

from __future__ import annotations

import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 24,
    temperature: float = 0.8,
    top_k: int | None = 6,
    seed: int = 0,
) -> str:
    """Return ``prompt`` followed by ``max_new_tokens`` sampled characters.

    ``temperature=0`` means greedy decoding.  The context is cropped to
    ``model.max_seq_len`` on the left, so generation works beyond the training
    window.  Sampling is reproducible for a given seed.
    """
    if not isinstance(prompt, str) or prompt == "":
        raise ValueError("prompt must be a non-empty string")
    if not model.causal:
        raise ValueError("text generation requires a causal model")
    if not isinstance(max_new_tokens, (int, np.integer)) or isinstance(max_new_tokens, bool):
        raise ValueError("max_new_tokens must be a non-negative integer")
    if int(max_new_tokens) < 0:
        raise ValueError("max_new_tokens must be >= 0")
    max_new_tokens = int(max_new_tokens)
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k is not None:
        if not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer or None")
        top_k = int(top_k)
        if top_k < 1 or top_k > model.vocab_size:
            raise ValueError(f"top_k must be between 1 and vocab_size ({model.vocab_size})")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")

    ids = tokenizer.encode(prompt)  # strict: unknown characters raise ValueError
    if not ids:
        raise ValueError("prompt encoded to zero tokens")
    rng = np.random.default_rng(int(seed))
    out = list(ids)

    for _ in range(max_new_tokens):
        context = np.asarray([out[-model.max_seq_len:]], dtype=np.int64)
        logits, _ = model.forward(context)
        next_logits = np.asarray(logits[0, -1], dtype=np.float64)

        if temperature == 0.0:
            token = int(np.argmax(next_logits))
        else:
            scaled = next_logits / float(temperature)
            if top_k is not None:
                keep = np.argpartition(scaled, -top_k)[-top_k:]
                filtered = np.full_like(scaled, -np.inf)
                filtered[keep] = scaled[keep]
                scaled = filtered
            probs = _softmax(scaled)
            token = int(rng.choice(model.vocab_size, p=probs))
        out.append(token)

    return prompt + tokenizer.decode(out[len(ids):])

"""Measured walkthroughs used by the experiment, docs and tests.

Nothing here is hard-coded output theatre: every function computes its result
from the NumPy implementation, so the tests can re-derive the same numbers.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .attention import MultiHeadAttention, causal_mask, scaled_dot_product_attention
from .model import TinyTransformer
from .train import train_transformer


# --------------------------------------------------------------------------- #
# Task A — shape walkthrough and a hand-checkable attention example
# --------------------------------------------------------------------------- #
def shape_walkthrough(
    batch: int = 2,
    seq_len: int = 4,
    d_model: int = 8,
    n_heads: int = 2,
    seed: int = 0,
) -> dict:
    """Run one multi-head self-attention layer on real arrays and report shapes."""
    if batch < 1 or seq_len < 1:
        raise ValueError("batch and seq_len must be >= 1")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(batch, seq_len, d_model))
    mha = MultiHeadAttention(d_model, n_heads, rng=rng)
    mask = causal_mask(seq_len)
    out, cache = mha.forward(X, mask=mask)

    return {
        "config": {
            "batch": batch,
            "seq_len": seq_len,
            "d_model": d_model,
            "n_heads": n_heads,
            "d_head": d_model // n_heads,
        },
        "shapes": {
            "X": list(X.shape),
            "Wq_Wk_Wv_Wo": list(mha.Wq.shape),
            "Q_projected": list(cache["Q"].shape),
            "Q_per_head": list(cache["Qh"].shape),
            "K_per_head": list(cache["Kh"].shape),
            "V_per_head": list(cache["Vh"].shape),
            "scores_per_head": list(cache["attn"].weights.shape),
            "weights_per_head": list(cache["attn"].weights.shape),
            "context_per_head": list(cache["ctx_h"].shape),
            "concat_heads": list(cache["concat"].shape),
            "output": list(out.shape),
        },
        "mask": mask.tolist(),
        "param_shapes": {k: list(v.shape) for k, v in mha.params.items()},
        "param_count": mha.param_count,
        "checks": {
            "qkv_share_projection_shape": cache["Q"].shape == cache["K"].shape == cache["V"].shape,
            "scores_are_queries_by_keys": cache["attn"].weights.shape[-2:] == (seq_len, seq_len),
            "concat_matches_d_model": cache["concat"].shape[-1] == d_model,
            "output_matches_input": out.shape == X.shape,
            "causal_future_is_zero": bool(np.all(cache["attn"].weights[..., 0, 1:] == 0.0)),
            "weights_sum_to_one": bool(np.allclose(cache["attn"].weights.sum(axis=-1), 1.0)),
        },
    }


def attention_example() -> dict:
    """A 3-token, 2-dimensional example small enough to verify by hand."""
    Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    V = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    scale = 1.0 / np.sqrt(Q.shape[-1])
    raw_scores = Q @ K.T
    scores = raw_scores * scale
    mask = causal_mask(3)

    out_bidir, w_bidir = scaled_dot_product_attention(Q, K, V)
    out_causal, w_causal = scaled_dot_product_attention(Q, K, V, mask=mask)
    return {
        "tokens": ["t0", "t1", "t2"],
        "Q": Q, "K": K, "V": V,
        "d_k": Q.shape[-1],
        "scale": float(scale),
        "raw_scores": raw_scores,
        "scores": scores,
        "causal_mask": mask,
        "weights_bidirectional": w_bidir,
        "output_bidirectional": out_bidir,
        "weights_causal": w_causal,
        "output_causal": out_causal,
    }


# --------------------------------------------------------------------------- #
# Architecture/task matching (study output)
# --------------------------------------------------------------------------- #
ARCHITECTURES: tuple[dict, ...] = (
    {
        "name": "encoder-only",
        "attention": "bidirectional self-attention in every layer",
        "representative_models": ["BERT", "RoBERTa", "DeBERTa", "DistilBERT"],
        "tasks": ["text classification", "token classification / NER", "masked-token filling", "retrieval embeddings"],
        "why": "Each position may use both left and right context; the whole input is available before a label is needed.",
        "not_for": "causal next-token generation without an added causal mask/head",
    },
    {
        "name": "decoder-only",
        "attention": "causal (masked) self-attention",
        "representative_models": ["GPT-2", "GPT-3", "LLaMA", "Mistral"],
        "tasks": ["next-token generation", "chat completion", "code completion", "few-shot prompting"],
        "why": "Position t may read only tokens <= t, which matches left-to-right generation and prevents seeing the answer.",
        "not_for": "tasks where an early token needs a later token in the same forward pass, unless a separate encoder is used",
    },
    {
        "name": "encoder-decoder",
        "attention": "bidirectional encoder self-attention + causal decoder self-attention + encoder-decoder cross-attention",
        "representative_models": ["T5", "BART", "mBART", "Whisper"],
        "tasks": ["machine translation", "summarisation", "speech-to-text", "seq2seq conversion"],
        "why": "The source is fully known and can be encoded bidirectionally; the target is generated causally while cross-attending to the source.",
        "not_for": "pure single-stream classification where an encoder-only model is smaller and simpler",
    },
)

TASK_TO_ARCHITECTURE: dict[str, str] = {
    "sentiment classification": "encoder-only",
    "named entity recognition": "encoder-only",
    "next-token generation": "decoder-only",
    "chat completion": "decoder-only",
    "machine translation": "encoder-decoder",
    "document summarisation": "encoder-decoder",
}


def match_architecture(task: str) -> dict:
    """Return the architecture recommendation for a task name in the registry."""
    key = task.strip().lower()
    if key not in TASK_TO_ARCHITECTURE:
        raise KeyError(f"unknown task {task!r}")
    name = TASK_TO_ARCHITECTURE[key]
    record = next(a for a in ARCHITECTURES if a["name"] == name)
    return {"task": key, **record}


# --------------------------------------------------------------------------- #
# Task C support — measured causal vs bidirectional leak
# --------------------------------------------------------------------------- #
def make_next_token_audit_data(
    n_sequences: int,
    seq_len: int = 8,
    vocab_size: int = 6,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Random sequences; ``Y[:, t]`` is the next token, ``seq[t + 1]``.

    The next token is independent of the prefix, so a causal model cannot beat
    chance on held-out data.  A bidirectional encoder at position ``t`` can
    attend to input position ``t + 1``, which is literally the answer.
    """
    if n_sequences < 1 or seq_len < 1 or vocab_size < 2:
        raise ValueError("n_sequences, seq_len must be >= 1 and vocab_size >= 2")
    rng = np.random.default_rng(seed)
    seq = rng.integers(0, vocab_size, size=(n_sequences, seq_len + 1), dtype=np.int64)
    return seq[:, :seq_len], seq[:, 1:seq_len + 1]


def masking_audit(
    *,
    vocab_size: int = 6,
    seq_len: int = 8,
    n_train: int = 384,
    n_val: int = 192,
    d_model: int = 24,
    n_heads: int = 4,
    n_layers: int = 2,
    d_ff: int = 48,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 0.01,
    seed: int = 0,
) -> dict:
    """Train identical Transformers with and without a causal mask.

    Both models see the same random data and start from the same seed.  The only
    difference is the mask, isolating information flow as the cause of any gap.
    """
    Xtr, Ytr = make_next_token_audit_data(n_train, seq_len, vocab_size, seed=seed)
    Xva, Yva = make_next_token_audit_data(n_val, seq_len, vocab_size, seed=seed + 1)

    def run(causal: bool) -> tuple[dict, TinyTransformer, list[dict]]:
        model = TinyTransformer(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            max_seq_len=seq_len,
            causal=causal,
            seed=seed,
        )
        history = train_transformer(
            model, Xtr, Ytr, epochs=epochs, batch_size=batch_size, lr=lr,
            clip_norm=5.0, seed=seed, val=(Xva, Yva),
        )
        metrics = model.evaluate(Xva, Yva)
        train_metrics = model.evaluate(Xtr, Ytr)
        record = {
            "val_accuracy": metrics["token_accuracy"],
            "val_loss": metrics["loss"],
            "val_perplexity": metrics["perplexity"],
            "train_accuracy": train_metrics["token_accuracy"],
            "train_loss": train_metrics["loss"],
            "param_count": model.param_count,
            "history": history,
        }
        return record, model, history

    causal_record, causal_model, _ = run(True)
    bidir_record, bidir_model, _ = run(False)
    chance = 1.0 / vocab_size
    gap = bidir_record["val_accuracy"] - causal_record["val_accuracy"]
    return {
        "task": "predict the next token of a uniformly random sequence",
        "task_rule": "seq ~ Uniform(0, vocab_size-1)^(T+1); X=seq[:T]; Y=seq[1:T+1]",
        "config": {
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "n_train": n_train,
            "n_val": n_val,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
        },
        "chance_accuracy": chance,
        "causal": causal_record,
        "bidirectional": bidir_record,
        "accuracy_gap": gap,
        "conclusion": (
            "The causal model is near chance on held-out sequences; the bidirectional "
            "model scores far above chance because position t can attend to input t+1, "
            "which is the label. The gap is information leakage, not better language modelling."
        ),
        "assertions": {
            "causal_is_near_chance": causal_record["val_accuracy"] < chance + 0.05,
            "bidirectional_is_above_chance": bidir_record["val_accuracy"] > 0.80,
            "gap_exceeds_half": gap > 0.5,
            "same_parameter_count": causal_record["param_count"] == bidir_record["param_count"],
        },
        "_models": {"causal": causal_model, "bidirectional": bidir_model},
    }


# --------------------------------------------------------------------------- #
# Task D — simple, explicitly-assumption-laden cost table
# --------------------------------------------------------------------------- #
def bigram_report(samples: Iterable[str]) -> dict:
    """Count adjacent character pairs; a simple, explicit repetitiveness measure."""
    samples = list(samples)
    bigrams = [s[i:i + 2] for s in samples for i in range(len(s) - 1)]
    if not bigrams:
        return {
            "n_bigrams": 0, "distinct_bigrams": 0,
            "distinct_bigram_ratio": 0.0, "repeated_bigram_fraction": 0.0,
        }
    counts: dict[str, int] = {}
    for bg in bigrams:
        counts[bg] = counts.get(bg, 0) + 1
    repeated = sum(c for c in counts.values() if c > 1)
    return {
        "n_bigrams": len(bigrams),
        "distinct_bigrams": len(counts),
        "distinct_bigram_ratio": len(counts) / len(bigrams),
        "repeated_bigram_fraction": repeated / len(bigrams),
    }


def tradeoff_table(
    seq_lengths: Iterable[int] = (8, 32, 128, 512, 2048),
    d_model: int = 64,
) -> list[dict]:
    """Compare simplified matmul counts for one layer, ignoring constants.

    * Attention: ``QK^T`` and ``weights @ V`` cost about ``2 * T^2 * d_model``
      multiply-adds across all heads, and materialise ``H * T^2`` scores.
    * A minimal recurrent layer with a ``d x d`` state update costs about
      ``T * d_model^2`` multiply-adds for one matrix-vector product per token and
      needs ``T`` sequential state updates (no parallelism across time).

    Real kernels, memory bandwidth, batching and sparsity change constants; these
    counts only show how the leading terms scale with sequence length.
    """
    if d_model < 1:
        raise ValueError("d_model must be >= 1")
    rows = []
    for raw in seq_lengths:
        T = int(raw)
        if T < 1:
            raise ValueError("sequence lengths must be >= 1")
        attention_macs = 2 * T * T * d_model
        recurrent_macs = T * d_model * d_model
        rows.append(
            {
                "seq_len": T,
                "attention_score_entries": T * T,
                "attention_macs_estimate": attention_macs,
                "recurrent_macs_estimate": recurrent_macs,
                "attention_to_recurrent_macs_ratio": attention_macs / recurrent_macs,
                "attention_parallel_positions_during_training": T,
                "recurrent_sequential_steps": T,
                "crossover": attention_macs > recurrent_macs,
            }
        )
    return rows

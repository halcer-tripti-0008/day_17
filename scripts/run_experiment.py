"""Run the full Day 17 experiment and save reproducible artifacts.

Outputs
-------
``results/metrics.json``          training curves, attention trace, audit, trade-offs, samples
``results/model_transformer.npz`` trained tiny causal Transformer + tokenizer metadata
``results/run.log``               human-readable transcript of this run

Run from the project root::

    python scripts/run_experiment.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attn_lab.data import (  # noqa: E402
    CORPUS_DOCS,
    CharTokenizer,
    split_by_document,
    split_corpus_documents,
    window_documents,
)
from attn_lab.experiments import (  # noqa: E402
    ARCHITECTURES,
    TASK_TO_ARCHITECTURE,
    attention_example,
    bigram_report,
    masking_audit,
    match_architecture,
    shape_walkthrough,
    tradeoff_table,
)
from attn_lab.generate import generate  # noqa: E402
from attn_lab.model import TinyTransformer  # noqa: E402
from attn_lab.train import train_transformer  # noqa: E402

RESULTS = ROOT / "results"

CONFIG = {
    "vocab_size": None,  # filled after tokenizer construction
    "d_model": 32,
    "n_heads": 4,
    "n_layers": 2,
    "d_ff": 64,
    "max_seq_len": 24,
    "causal": True,
    "tie_weights": True,
    "epochs": 30,
    "batch_size": 32,
    "lr": 0.01,
    "clip_norm": 5.0,
    "seed": 0,
}
PROMPTS = ("the cat ", "the dog ", "a cat ")
SAMPLE_SEEDS = (0, 1)


def _to_serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    return value


def main() -> dict:
    t0 = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(message: str = "") -> None:
        print(message)
        lines.append(message)

    np.random.seed(CONFIG["seed"])
    log("Day 17 - Transformers & Attention experiment")
    log("=" * 62)

    # ------------------------------------------------------------------ #
    # Corpus and vocabulary
    # ------------------------------------------------------------------ #
    train_docs, val_docs = split_corpus_documents(CORPUS_DOCS, val_fraction=0.2)
    tokenizer = CharTokenizer.from_text("".join(train_docs))  # training docs only
    encoded_docs = [tokenizer.encode(doc) for doc in CORPUS_DOCS]
    windows = window_documents(encoded_docs, CONFIG["max_seq_len"])
    windows.validate(encoded_docs)
    train_win, val_win = split_by_document(windows, 0.2, seed=CONFIG["seed"])
    train_win.validate(encoded_docs)
    val_win.validate(encoded_docs)
    shared_docs = sorted(set(int(d) for d in train_win.doc_ids) & set(int(d) for d in val_win.doc_ids))
    overlap_check = bool(np.all(train_win.Y[:, :-1] == train_win.X[:, 1:])) and bool(
        np.all(val_win.Y[:, :-1] == val_win.X[:, 1:])
    )
    CONFIG["vocab_size"] = len(tokenizer)

    log(f"[corpus] documents={len(CORPUS_DOCS)} train_docs={len(train_docs)} val_docs={len(val_docs)}")
    log(f"[corpus] vocabulary ({len(tokenizer)}): {list(tokenizer.itos)}")
    log(f"[corpus] block_size={CONFIG['max_seq_len']} train_windows={len(train_win)} val_windows={len(val_win)}")
    log(f"[corpus] alignment Y[i,t]=doc[start+t+1] checked={overlap_check}; shared train/val docs={len(shared_docs)}")

    # ------------------------------------------------------------------ #
    # Tiny causal Transformer
    # ------------------------------------------------------------------ #
    model = TinyTransformer(
        vocab_size=CONFIG["vocab_size"],
        d_model=CONFIG["d_model"],
        n_heads=CONFIG["n_heads"],
        n_layers=CONFIG["n_layers"],
        d_ff=CONFIG["d_ff"],
        max_seq_len=CONFIG["max_seq_len"],
        causal=True,
        tie_weights=CONFIG["tie_weights"],
        seed=CONFIG["seed"],
    )
    log(f"[model] params={model.param_count} config={model.config.to_dict()}")
    log("[model] training (seed=0, Adam, teacher forcing at every position)")
    history = train_transformer(
        model, train_win.X, train_win.Y,
        epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
        lr=CONFIG["lr"], clip_norm=CONFIG["clip_norm"], seed=CONFIG["seed"],
        val=(val_win.X, val_win.Y), verbose=True, logger=log,
    )
    train_metrics = model.evaluate(train_win.X, train_win.Y)
    val_metrics = model.evaluate(val_win.X, val_win.Y)
    uniform_perplexity = float(len(tokenizer))
    uniform_loss = float(np.log(uniform_perplexity))
    log(
        f"[model] final train loss={train_metrics['loss']:.4f} acc={train_metrics['token_accuracy']:.3f} "
        f"| val loss={val_metrics['loss']:.4f} ppl={val_metrics['perplexity']:.2f} "
        f"acc={val_metrics['token_accuracy']:.3f} | uniform ppl={uniform_perplexity:.1f}"
    )

    # ------------------------------------------------------------------ #
    # Task A — shapes and a hand-checkable trace
    # ------------------------------------------------------------------ #
    shapes = shape_walkthrough(batch=2, seq_len=4, d_model=8, n_heads=2, seed=0)
    log("[shapes] " + ", ".join(f"{k}={v}" for k, v in shapes["shapes"].items()))
    log(f"[shapes] all checks passed={all(shapes['checks'].values())}")

    trace = attention_example()
    log("[attention trace] tokens t0..t2, d_k=2, scale=1/sqrt(2)")
    log(f"  scaled scores=\n{np.array2string(trace['scores'], precision=4)}")
    log(f"  causal weights=\n{np.array2string(trace['weights_causal'], precision=4)}")
    log(f"  causal output=\n{np.array2string(trace['output_causal'], precision=4)}")
    log(f"  bidirectional weights=\n{np.array2string(trace['weights_bidirectional'], precision=4)}")
    log(f"  bidirectional output=\n{np.array2string(trace['output_bidirectional'], precision=4)}")

    # ------------------------------------------------------------------ #
    # Task C — recorded inference samples
    # ------------------------------------------------------------------ #
    samples = []
    for prompt in PROMPTS:
        for seed in SAMPLE_SEEDS:
            text = generate(
                model, tokenizer, prompt,
                max_new_tokens=40, temperature=0.8, top_k=6, seed=seed,
            )
            samples.append({"prompt": prompt, "seed": seed, "text": text})
    greedy = generate(model, tokenizer, "the cat ", max_new_tokens=40, temperature=0.0, seed=0)
    report = bigram_report([s["text"] for s in samples])
    log(f"[samples] {len(samples)} sampled + 1 greedy continuation, temperature=0.8 top_k=6")
    for sample in samples:
        log(f"  prompt={sample['prompt']!r} seed={sample['seed']} -> {sample['text']!r}")
    log(f"  greedy -> {greedy!r}")
    log(
        f"  diversity: distinct bigram ratio={report['distinct_bigram_ratio']:.3f}, "
        f"repeated bigram fraction={report['repeated_bigram_fraction']:.3f}"
    )

    # ------------------------------------------------------------------ #
    # Task C / causal vs bidirectional leak audit
    # ------------------------------------------------------------------ #
    log("[masking audit] same Transformer trained with causal mask vs no mask on random next-token sequences")
    audit = masking_audit(seed=CONFIG["seed"])
    log(
        f"  chance={audit['chance_accuracy']:.3f} | causal val acc={audit['causal']['val_accuracy']:.3f} "
        f"(train {audit['causal']['train_accuracy']:.3f}) | bidirectional val acc={audit['bidirectional']['val_accuracy']:.3f} "
        f"(train {audit['bidirectional']['train_accuracy']:.3f}) | gap={audit['accuracy_gap']:.3f}"
    )
    log(f"  conclusions hold: {audit['assertions']}")

    # ------------------------------------------------------------------ #
    # Task D — trade-offs and architecture matching
    # ------------------------------------------------------------------ #
    tradeoffs = tradeoff_table(seq_lengths=(8, 32, 128, 512, 2048), d_model=64)
    log("[trade-offs] per one layer, d_model=64, ignoring constants")
    for row in tradeoffs:
        log(
            f"  T={row['seq_len']:4d} | attention score entries={row['attention_score_entries']:>8d} "
            f"| attention MACs~{row['attention_macs_estimate']:>10d} | recurrent MACs~{row['recurrent_macs_estimate']:>9d} "
            f"| attn/rec={row['attention_to_recurrent_macs_ratio']:.2f}x"
        )
    architecture_matches = {task: match_architecture(task) for task in TASK_TO_ARCHITECTURE}
    log("[architectures] " + ", ".join(f"{a['name']} ({', '.join(a['representative_models'][:2])})" for a in ARCHITECTURES))
    log("[architectures] matches: " + "; ".join(f"{task} -> {m['name']}" for task, m in architecture_matches.items()))

    # ------------------------------------------------------------------ #
    # Save artifact and metrics
    # ------------------------------------------------------------------ #
    meta = {
        "itos": list(tokenizer.itos),
        "val_loss": val_metrics["loss"],
        "val_perplexity": val_metrics["perplexity"],
        "val_token_accuracy": val_metrics["token_accuracy"],
        "train_loss": train_metrics["loss"],
        "train_token_accuracy": train_metrics["token_accuracy"],
        "training_config": CONFIG,
    }
    artifact_path = RESULTS / "model_transformer.npz"
    model.save(artifact_path, meta=meta)
    reloaded, reloaded_meta = TinyTransformer.load(artifact_path)
    probe = np.asarray([tokenizer.encode("the cat ")], dtype=np.int64)
    reload_ok = bool(np.allclose(model.predict_proba(probe), reloaded.predict_proba(probe), atol=1e-12)) and reloaded_meta["itos"] == meta["itos"]
    log(f"[artifact] saved {artifact_path.name} ({artifact_path.stat().st_size} bytes); reload matches={reload_ok}")

    wall_time = time.perf_counter() - t0
    metrics = {
        "day": 17,
        "corpus": {
            "documents": len(CORPUS_DOCS),
            "train_documents": len(train_docs),
            "val_documents": len(val_docs),
            "vocabulary": list(tokenizer.itos),
            "vocabulary_size": len(tokenizer),
            "alignment_rule": "Y[i, t] = doc[start + t + 1]",
            "block_size": CONFIG["max_seq_len"],
            "train_windows": len(train_win),
            "val_windows": len(val_win),
            "train_doc_ids": [int(d) for d in np.unique(train_win.doc_ids)],
            "val_doc_ids": [int(d) for d in np.unique(val_win.doc_ids)],
            "shared_train_val_documents": len(shared_docs),
            "window_invariant_checked": overlap_check,
            "documents_text": list(CORPUS_DOCS),
        },
        "config": CONFIG,
        "compute": {"wall_time_s": round(wall_time, 4), "device": "cpu", "dtype": "float64"},
        "model": {
            "class": "TinyTransformer",
            "architecture": "decoder-only, pre-norm, tied input/output embeddings, GELU FFN",
            "param_count": model.param_count,
            "param_shapes": {k: list(v) for k, v in model.weight_shapes.items()},
            "train": train_metrics,
            "val": val_metrics,
            "history": history,
        },
        "baseline": {
            "uniform_loss": uniform_loss,
            "uniform_perplexity": uniform_perplexity,
        },
        "shapes": shapes,
        "attention_trace": _to_serializable(trace),
        "samples": samples,
        "greedy_sample": greedy,
        "sample_report": report,
        "masking_audit": _to_serializable({k: v for k, v in audit.items() if k != "_models"}),
        "architectures": _to_serializable(ARCHITECTURES),
        "architecture_matches": _to_serializable(architecture_matches),
        "tradeoffs": tradeoffs,
        "artifact": {
            "path": "results/model_transformer.npz",
            "bytes": artifact_path.stat().st_size,
            "reload_matches": reload_ok,
        },
        "acceptance": {
            "shape_checks_passed": bool(all(shapes["checks"].values())),
            "causal_mask_blocks_future": audit["assertions"]["causal_is_near_chance"],
            "bidirectional_leak_measured": audit["assertions"]["gap_exceeds_half"],
            "model_beats_uniform_baseline": val_metrics["perplexity"] < uniform_perplexity,
            "document_split_has_no_shared_docs": len(shared_docs) == 0,
            "artifact_reload_verified": reload_ok,
        },
    }
    assert all(metrics["acceptance"].values()), metrics["acceptance"]
    metrics_path = RESULTS / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    log(f"[saved] {metrics_path.relative_to(ROOT)} and {artifact_path.relative_to(ROOT)} in {wall_time:.2f}s")
    (RESULTS / "run.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    main()

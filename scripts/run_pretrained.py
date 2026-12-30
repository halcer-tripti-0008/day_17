"""Task C — run a real pretrained Transformer and record model/tokenizer details.

This script is the *only* part of the project that needs optional heavy
dependencies (``torch`` and ``transformers``)::

    pip install -r requirements-pretrained.txt
    python scripts/run_pretrained.py

It downloads ``distilbert-base-uncased-finetuned-sst-2-english`` from the
Hugging Face Hub, runs sentence-level binary sentiment classification on five
short inputs, and writes:

* ``results/pretrained.json`` — architecture, full model config, tokenizer
  config, token strings/ids/masks, predictions, probabilities and provenance.
* ``results/pretrained.log`` — a readable transcript.

The saved JSON is what the test suite reads; the tests themselves do **not**
need torch, transformers or network access.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"
TASK = "binary sentiment classification (SST-2: POSITIVE vs NEGATIVE)"
MAX_LENGTH = 512

# expected=None marks a deliberately neutral/ambiguous sentence: the model is
# forced to choose one of two labels, which is useful to show its limitation.
EXAMPLES: tuple[tuple[str, str | None, str], ...] = (
    ("I love this product, it works perfectly.", "POSITIVE", "clearly positive"),
    ("This was a terrible experience and I want a refund.", "NEGATIVE", "clearly negative"),
    ("The hotel room was spotless and the staff were very helpful.", "POSITIVE", "clearly positive"),
    ("I would not recommend this restaurant to anyone.", "NEGATIVE", "negation"),
    ("The package arrived on Tuesday.", None, "neutral fact; two-way model is forced to choose"),
)


def _clean_json(value):
    """Round-trip through JSON so enums/tuples become plain JSON values."""
    return json.loads(json.dumps(value, default=str))


def main() -> dict:
    try:
        import torch
        import tokenizers
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on optional environment
        print(
            "Optional pretrained dependencies are missing. Run:\n"
            "  pip install -r requirements-pretrained.txt\n"
            f"Original error: {exc}"
        )
        raise SystemExit(2) from exc

    RESULTS.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(message: str = "") -> None:
        print(message)
        lines.append(message)

    log("Day 17 - Task C: pretrained Transformer inference")
    log("=" * 62)
    log(f"[task] {TASK}")
    log(f"[model] {MODEL_ID}")

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    load_seconds = time.perf_counter() - started

    # Resolve the exact Hub commit and available weight files for provenance.
    revision = None
    revision_source = "unavailable"
    weight_files: list[str] = []
    try:
        from huggingface_hub import model_info

        info = model_info(MODEL_ID)
        revision = info.sha
        revision_source = "huggingface_hub.model_info().sha"
        weight_files = sorted(
            s.rfilename for s in info.siblings
            if s.rfilename.endswith((".safetensors", ".bin"))
        )
    except Exception as exc:  # pragma: no cover - network failure should not hide predictions
        revision_source = f"unavailable: {type(exc).__name__}"

    config = model.config
    raw_config = _clean_json(config.to_dict())

    def first_attr(*names, default=None):
        for name in names:
            if hasattr(config, name):
                return getattr(config, name)
        return default

    architecture = {
        "pattern": "encoder-only",
        "family": "DistilBERT",
        "attention": "bidirectional self-attention (no causal mask)",
        "model_type": config.model_type,
        "hidden_size": int(first_attr("dim", "hidden_size")),
        "n_layers": int(first_attr("n_layers", "num_hidden_layers")),
        "n_heads": int(first_attr("n_heads", "num_attention_heads")),
        "intermediate_size": int(first_attr("hidden_dim", "intermediate_size")),
        "max_position_embeddings": int(config.max_position_embeddings),
        "vocab_size": int(config.vocab_size),
        "num_labels": int(config.num_labels),
        "id2label": {str(k): v for k, v in config.id2label.items()},
        "label2id": dict(config.label2id),
        "activation": first_attr("activation"),
        "dropout": first_attr("dropout", "hidden_dropout_prob"),
        "attention_dropout": first_attr("attention_dropout"),
        "layer_norm_eps": first_attr("layer_norm_eps"),
        "positional_encoding": "fixed sinusoidal positional embeddings"
        if getattr(config, "sinusoidal_pos_embds", False)
        else "learned positional embeddings",
    }
    param_count = int(sum(p.numel() for p in model.parameters()))
    log(f"[architecture] {architecture['pattern']} {architecture['family']} | layers={architecture['n_layers']} "
        f"heads={architecture['n_heads']} hidden={architecture['hidden_size']} "
        f"ffn={architecture['intermediate_size']} vocab={architecture['vocab_size']} "
        f"max_positions={architecture['max_position_embeddings']} labels={architecture['id2label']}")
    log(f"[parameters] total={param_count:,}")

    tokenizer_fields = {
        "class": type(tokenizer).__name__,
        "is_fast": bool(tokenizer.is_fast),
        "vocab_size": int(tokenizer.vocab_size),
        "model_max_length": int(tokenizer.model_max_length),
        "do_lower_case": getattr(tokenizer, "do_lower_case", None),
        "do_basic_tokenize": getattr(tokenizer, "do_basic_tokenize", None),
        "tokenize_chinese_chars": getattr(tokenizer, "tokenize_chinese_chars", None),
        "strip_accents": getattr(tokenizer, "strip_accents", None),
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
        "special_tokens_map": _clean_json(tokenizer.special_tokens_map),
        "all_special_tokens": list(tokenizer.all_special_tokens),
        "all_special_ids": [int(i) for i in tokenizer.all_special_ids],
        "unk_token": tokenizer.unk_token,
        "unk_token_id": int(tokenizer.unk_token_id),
        "pad_token": tokenizer.pad_token,
        "pad_token_id": int(tokenizer.pad_token_id),
        "cls_token": tokenizer.cls_token,
        "cls_token_id": int(tokenizer.cls_token_id),
        "sep_token": tokenizer.sep_token,
        "sep_token_id": int(tokenizer.sep_token_id),
        "mask_token": tokenizer.mask_token,
        "mask_token_id": int(tokenizer.mask_token_id),
        "backend": type(getattr(tokenizer, "backend_tokenizer", None)).__name__,
        "preprocessing": {
            "text": "WordPiece subword tokenization; lower-cased uncased model; punctuation split",
            "special_format": "[CLS] tokens [SEP]",
            "max_length": MAX_LENGTH,
            "truncation": True,
            "padding": False,
        },
    }
    log(f"[tokenizer] {tokenizer_fields['class']} fast={tokenizer_fields['is_fast']} "
        f"vocab={tokenizer_fields['vocab_size']} max_length={tokenizer_fields['model_max_length']} "
        f"lowercase={tokenizer_fields['do_lower_case']}")
    log(f"[tokenizer] special tokens={tokenizer_fields['special_tokens_map']}")

    predictions = []
    for text, expected, note in EXAMPLES:
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH, padding=False)
        token_strings = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].tolist())
        with torch.no_grad():
            logits = model(**encoded).logits[0]
            probs = torch.softmax(logits, dim=-1)
        best = int(torch.argmax(probs).item())
        predicted = config.id2label[best]
        probabilities = {str(config.id2label[i]): float(probs[i].item()) for i in range(len(probs))}
        record = {
            "text": text,
            "note": note,
            "expected_label": expected,
            "matches_expected": None if expected is None else predicted == expected,
            "predicted_label": predicted,
            "score": float(probs[best].item()),
            "probabilities": probabilities,
            "logits": [float(v) for v in logits.tolist()],
            "tokenization": {
                "tokens": token_strings,
                "input_ids": [int(v) for v in encoded["input_ids"][0].tolist()],
                "attention_mask": [int(v) for v in encoded["attention_mask"][0].tolist()],
                "n_tokens": len(token_strings),
                "truncated": len(token_strings) > MAX_LENGTH,
                "unknown_token_count": int(sum(1 for t in token_strings if t == tokenizer.unk_token)),
            },
        }
        predictions.append(record)
        mark = "" if expected is None else (" OK" if predicted == expected else " MISMATCH")
        log(f"[inference] {text!r}")
        log(
            f"  -> {predicted} score={record['score']:.4f} probs={ {k: round(v, 4) for k, v in probabilities.items()} } "
            f"expected={expected}{mark} note={note}"
        )
        log(f"  tokens ({len(token_strings)}): {token_strings}")
        log(f"  input_ids ({len(token_strings)}): {record['tokenization']['input_ids']}")
    total_seconds = time.perf_counter() - started

    cleared = [p for p in predictions if p["matches_expected"] is not None]
    version = getattr(transformers, "__version__", None)
    payload = {
        "day": 17,
        "task": TASK,
        "model_id": MODEL_ID,
        "model_revision": revision,
        "model_revision_source": revision_source,
        "model": {
            "id": MODEL_ID,
            "architecture": architecture,
            "param_count": param_count,
            "raw_config": raw_config,
            "weight_files_in_repo": weight_files,
            "loaded_weight_format": "safetensors (transformers default when model.safetensors exists)",
        },
        "tokenizer": tokenizer_fields,
        "inference": {
            "device": "cpu",
            "eval_mode": True,
            "no_grad": True,
            "preprocessing": "tokenizer(text, return_tensors='pt', truncation=True, max_length=512, padding=False)",
            "postprocessing": "softmax over two logits; argmax label",
            "predictions": predictions,
        },
        "summary": {
            "n_examples": len(predictions),
            "n_clear_examples": len(cleared),
            "n_clear_correct": int(sum(bool(p["matches_expected"]) for p in cleared)),
            "neutral_example_still_forced_to_binary": next(p["text"] for p in predictions if p["expected_label"] is None),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": __import__("numpy").__version__,
            "torch": torch.__version__,
            "transformers": version,
            "tokenizers": tokenizers.__version__,
        },
        "compute": {"load_seconds": round(load_seconds, 3), "total_seconds": round(total_seconds, 3)},
        "notes": [
            "DistilBERT is encoder-only: every token attends bidirectionally to every other token.",
            "SST-2 fine-tuning has two labels, so a neutral sentence is still forced to POSITIVE or NEGATIVE.",
            "Scores are model confidence on this example set, not calibrated probabilities of correctness.",
        ],
    }
    (RESULTS / "pretrained.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"[summary] clear examples correct: {payload['summary']['n_clear_correct']}/{payload['summary']['n_clear_examples']}")
    log(f"[saved] results/pretrained.json | load={load_seconds:.2f}s total={total_seconds:.2f}s")
    (RESULTS / "pretrained.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    main()

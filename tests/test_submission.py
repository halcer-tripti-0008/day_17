"""Submission checklist: docs, saved artifacts and the measured claims they make."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _metrics() -> dict:
    return json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))


def _pretrained() -> dict:
    return json.loads((RESULTS / "pretrained.json").read_text(encoding="utf-8"))


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Repository, README and docs
# --------------------------------------------------------------------------- #
def test_readme_exists_and_covers_the_whole_brief():
    readme = _read("README.md")
    for phrase in (
        "Q/K/V roles", "Tensor dimensions", "Causal masking", "bidirectional attention",
        "Pretrained model details", "Trade-offs", "FastAPI track", "TicketIn", "TicketOut",
        "response_model", "422", "Acceptance criteria", "Daily report", "Limitations",
        "perplexity", "18,547", "0.163", "0.893", "0.730", "66,955,010", "not evidence",
    ):
        assert phrase.lower() in readme.lower(), phrase


def test_every_acceptance_and_submission_box_is_ticked():
    readme = _read("README.md")
    assert "- [ ]" not in readme
    assert readme.count("- [x]") >= 12
    assert "TEST_COUNT" not in readme


def test_supporting_docs_exist_and_are_substantial():
    for name, minimum in (
        ("shapes.md", 4000), ("architecture.md", 4000), ("viva.md", 5000),
        ("limitations.md", 6000), ("fastapi.md", 5000), ("pretrained.md", 4000),
        ("daily_report.md", 3000),
    ):
        path = ROOT / "docs" / name
        assert path.exists(), name
        assert path.stat().st_size >= minimum, name


def test_shapes_doc_contains_shapes_trace_equations_and_roles():
    text = _read("docs/shapes.md")
    for phrase in (
        "Q = X W_q + b_q", "K = X W_k + b_k", "V = X W_v + b_v",
        "sqrt(d_k)", "softmax", "(2, 4, 8)", "(2, 2, 4, 4)", "(81, 24)",
        "0.3302", "0.6698", "0.2483", "0.4011", "0.1978", "1/sqrt(2)",
        "lower-triangular", "causal", "bidirectional", "18,547",
    ):
        assert phrase in text, phrase
    # The parameter arithmetic shown in the doc must actually add up to 18,547.
    assert 19 * 32 + 24 * 32 + 2 * 8544 + 2 * 32 + 19 == 18547


def test_architecture_doc_has_labelled_diagram_and_task_matching():
    text = _read("docs/architecture.md")
    for phrase in (
        "Pre-norm", "LayerNorm", "Multi-Head Self-Attention", "Q Kᵀ / √d_head",
        "softmax(last axis)", "weights · V", "residual 1", "Feed-Forward",
        "GELU", "residual 2", "tok_emb", "pos_emb", "logits", "permutation-equivariant",
        "Encoder-only", "Decoder-only", "Encoder-decoder", "cross-attention",
        "sentiment/text classification", "next-token generation", "machine translation",
        "BERT", "GPT-2", "T5", "causal", "bidirectional", "Why attention helps",
    ):
        assert phrase.lower() in text.lower(), phrase


def test_viva_answers_the_five_questions_and_the_fastapi_question():
    text = _read("docs/viva.md").lower()
    for phrase in (
        "what are queries, keys and values?", "why scale attention scores?",
        "what is causal masking?", "why do transformers need positional information?",
        "why can attention cost grow quickly", "separate response model",
        "query", "key", "value", "sqrt(d_k)", "lower-triangular", "permutation-equivariant",
        "t²", "kv caching", "ticketin", "ticketout", "response_model", "internal_notes",
        "422", "extra_forbidden", "enum", "404", "pre-norm", "2.70",
    ):
        assert phrase in text, phrase


def test_fastapi_doc_explains_request_bodies_response_models_and_422s():
    text = _read("docs/fastapi.md")
    lower = text.lower()
    for phrase in (
        "TicketIn", "TicketOut", "ConfigDict", 'extra="forbid"', "field_validator",
        "Field(..., min_length=1, max_length=2000)", "response_model", "internal_notes",
        "extra_forbidden", "value_error", "enum", "missing", "loc", "201", "404", "422",
        "Location: /tickets/108", "OpenAPI", "TicketIn", "TicketOut",
        "Check question: why not return the input model?", "server-managed",
        "no body", "blank", "priority",
    ):
        assert phrase.lower() in lower, phrase
    assert '/tickets?' in text and "/model-info" in text and "/generate" in text


def test_limitations_doc_covers_tradeoffs_audit_and_limitations_with_measured_numbers():
    text = _read("docs/limitations.md")
    lower = text.lower()
    for phrase in (
        "recurrence versus attention", "backward", "leak", "0.893", "0.163", "0.730",
        "offline", "streaming", "2.702", "19.0", "kv caching", "quadratic",
        "overgenerali", "not a universal", "0.158", "0.983", "66,955,010", "not a benchmark",
        "o(t²)", "0.453", "0.938", "2.182", "0.354",
    ):
        assert phrase.lower() in lower, phrase


def test_daily_report_has_every_required_field_and_the_bug_root_cause():
    text = _read("docs/daily_report.md").lower()
    for phrase in (
        "topics learned:", "what i can explain without notes:", "implementation completed:",
        "tests/experiment results:", "one bug or challenge and its root cause:",
        "one design decision and why:", "blocker and what i tried:", "tomorrow's plan:",
        "responsevalidationerror", 'extra="forbid"', "ticketout", "ticketin", "internal_notes",
        "root cause", "wsl", "cuda", "cpu-only torch", "0.163", "0.893", "0.730", "2.702",
    ):
        assert phrase in text, phrase


def test_core_requirements_stay_lightweight_and_pretrained_ones_are_optional():
    core = _read("requirements.txt").lower()
    for package in ("numpy", "fastapi", "uvicorn", "httpx", "pytest"):
        assert package in core
    for heavy in ("torch", "tensorflow", "transformers"):
        assert heavy not in core
    optional = _read("requirements-pretrained.txt").lower()
    assert "transformers" in optional and "torch" in optional
    assert "optional" in optional


def test_pytest_configuration_puts_src_on_the_path_and_script_entrypoints_exist():
    config = _read("pytest.ini")
    assert "pythonpath = src" in config and "testpaths = tests" in config
    for name in ("run_experiment.py", "run_pretrained.py", "smoke_api.py", "run.ps1"):
        assert (ROOT / "scripts" / name).exists(), name


def test_pretrained_doc_matches_the_saved_record():
    text = _read("docs/pretrained.md")
    record = _pretrained()
    assert record["model_id"] in text
    assert record["model_revision"] in text
    assert f"{record['model']['param_count']:,}" in text
    arch = record["model"]["architecture"]
    for value in (f"{arch['hidden_size']:,}", f"{arch['vocab_size']:,}", str(arch["max_position_embeddings"]), str(arch["n_layers"]), str(arch["n_heads"])):
        assert value in text, value
    for phrase in ("WordPiece", "##und", "##less", "[CLS]", "[SEP]", "4 / 4", "0.983",
                   "The package arrived on Tuesday.", "two labels", "bidirectional", "encoder-only"):
        assert phrase.lower() in text.lower(), phrase
    for p in record["inference"]["predictions"]:
        assert p["text"] in text, p["text"]
        assert f"{p['score']:.6f}" in text, p["text"]


# --------------------------------------------------------------------------- #
# Saved experiment results
# --------------------------------------------------------------------------- #
def test_metrics_are_present_and_structured():
    metrics = _metrics()
    assert metrics["day"] == 17
    assert metrics["corpus"]["train_windows"] == 334
    assert metrics["corpus"]["val_windows"] == 81
    assert metrics["corpus"]["shared_train_val_documents"] == 0
    assert metrics["corpus"]["train_doc_ids"] == [0, 1, 2, 3, 5, 7, 8, 9]
    assert metrics["corpus"]["val_doc_ids"] == [4, 6]
    assert metrics["config"]["seed"] == 0
    assert metrics["compute"]["wall_time_s"] > 0
    assert metrics["acceptance"] and all(metrics["acceptance"].values())
    assert metrics["artifact"]["reload_matches"] is True


def test_vocabulary_and_config_match_the_saved_artifact():
    from attn_lab.data import CharTokenizer, CORPUS_DOCS, split_corpus_documents
    from attn_lab.model import TinyTransformer

    metrics = _metrics()
    model, meta = TinyTransformer.load(RESULTS / "model_transformer.npz")
    tokenizer = CharTokenizer.from_itos(meta["itos"])
    train_docs, _ = split_corpus_documents(CORPUS_DOCS)
    assert meta["itos"] == metrics["corpus"]["vocabulary"] == list(tokenizer.itos)
    assert list(tokenizer.itos) == list(CharTokenizer.from_text("".join(train_docs)).itos)
    assert len(tokenizer) == metrics["corpus"]["vocabulary_size"] == model.vocab_size == 19
    for key in ("vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "max_seq_len", "causal", "tie_weights"):
        assert model.config.to_dict()[key] == metrics["config"][key], key
    assert model.param_count == metrics["model"]["param_count"] == 18547
    assert meta["training_config"] == metrics["config"]
    assert meta["val_loss"] == pytest.approx(metrics["model"]["val"]["loss"])
    assert meta["val_perplexity"] == pytest.approx(metrics["model"]["val"]["perplexity"])
    assert tokenizer.encode("the cat sat on the mat.\n") is not None


def test_documented_model_and_leak_numbers_are_derived_from_metrics():
    metrics = _metrics()
    val = metrics["model"]["val"]
    train = metrics["model"]["train"]
    audit = metrics["masking_audit"]
    assert train["loss"] == pytest.approx(0.5611840576, abs=1e-6)
    assert val["loss"] == pytest.approx(0.9940397186, abs=1e-6)
    assert val["perplexity"] == pytest.approx(2.7021282915, abs=1e-6)
    assert val["token_accuracy"] == pytest.approx(0.7330246914, abs=1e-6)
    assert metrics["baseline"]["uniform_perplexity"] == 19.0
    assert metrics["baseline"]["uniform_loss"] == pytest.approx(np.log(19.0))
    assert val["perplexity"] < metrics["baseline"]["uniform_perplexity"]

    assert audit["chance_accuracy"] == pytest.approx(1 / 6)
    assert audit["causal"]["val_accuracy"] == pytest.approx(0.1627604167, abs=1e-6)
    assert audit["bidirectional"]["val_accuracy"] == pytest.approx(0.8932291667, abs=1e-6)
    assert audit["accuracy_gap"] == pytest.approx(0.73046875, abs=1e-9)
    assert all(audit["assertions"].values())
    assert audit["causal"]["param_count"] == audit["bidirectional"]["param_count"] == 10134

    shown = (
        _read("README.md") + _read("docs/limitations.md")
        + _read("docs/daily_report.md") + _read("docs/viva.md")
    )
    for formatted in (
        f"{train['loss']:.3f}", f"{val['loss']:.3f}", f"{val['perplexity']:.3f}",
        f"{val['token_accuracy']:.3f}", f"{audit['causal']['val_accuracy']:.3f}",
        f"{audit['bidirectional']['val_accuracy']:.3f}", f"{audit['accuracy_gap']:.3f}",
    ):
        assert formatted in shown, formatted


def test_saved_artifact_reproduces_reported_validation_metrics():
    from attn_lab.data import (
        CORPUS_DOCS, CharTokenizer, split_by_document, split_corpus_documents, window_documents,
    )
    from attn_lab.model import TinyTransformer

    metrics = _metrics()
    train_docs, val_docs = split_corpus_documents(CORPUS_DOCS, 0.2)
    tokenizer = CharTokenizer.from_text("".join(train_docs))
    docs = [tokenizer.encode(d) for d in CORPUS_DOCS]
    windows = window_documents(docs, block_size=metrics["corpus"]["block_size"])
    train_win, val_win = split_by_document(windows, 0.2, seed=0)
    assert train_win.X.shape == (334, 24) and val_win.X.shape == (81, 24)
    assert train_win.doc_ids.tolist().count(4) == 0 and val_win.doc_ids.tolist().count(4) > 0
    assert np.array_equal(windows.Y[:, :-1], windows.X[:, 1:])

    model, _ = TinyTransformer.load(RESULTS / "model_transformer.npz")
    report = model.evaluate(val_win.X, val_win.Y)
    assert report["loss"] == pytest.approx(metrics["model"]["val"]["loss"], abs=1e-12)
    assert report["perplexity"] == pytest.approx(metrics["model"]["val"]["perplexity"], abs=1e-12)
    assert report["token_accuracy"] == pytest.approx(metrics["model"]["val"]["token_accuracy"], abs=1e-12)
    assert report["n_tokens"] == metrics["model"]["val"]["n_tokens"] == 81 * 24


def test_metric_shapes_and_trace_match_the_recomputable_example():
    from attn_lab.experiments import attention_example, shape_walkthrough

    metrics = _metrics()
    shapes = shape_walkthrough(batch=2, seq_len=4, d_model=8, n_heads=2, seed=0)
    assert metrics["shapes"]["shapes"] == shapes["shapes"]
    assert all(shapes["checks"].values())

    ex = attention_example()
    trace = metrics["attention_trace"]
    for key in ("scores", "weights_causal", "weights_bidirectional", "output_causal", "output_bidirectional"):
        assert np.allclose(np.asarray(trace[key]), ex[key]), key
    assert np.array_equal(np.asarray(trace["causal_mask"]), ex["causal_mask"])
    assert np.allclose(np.asarray(trace["weights_causal"]), ex["weights_causal"])
    assert np.asarray(trace["weights_causal"])[0, 0] == 1.0
    assert np.all(np.asarray(trace["weights_causal"])[0, 1:] == 0.0)


def test_samples_are_complete_not_cherry_picked_and_cautiously_interpreted():
    from attn_lab.experiments import bigram_report

    metrics = _metrics()
    samples = metrics["samples"]
    assert len(samples) == 6
    assert {s["seed"] for s in samples} == {0, 1}
    assert {s["prompt"] for s in samples} == {"the cat ", "the dog ", "a cat "}
    for sample in samples:
        assert sample["text"].startswith(sample["prompt"])
        assert len(sample["text"]) == len(sample["prompt"]) + 40
    assert metrics["greedy_sample"].startswith("the cat sat on the log.")
    report = bigram_report([s["text"] for s in samples])
    assert metrics["sample_report"] == report
    assert report["distinct_bigram_ratio"] == pytest.approx(0.1582733813, abs=1e-6)
    assert report["distinct_bigram_ratio"] < 0.25
    assert "cautiously" in _read("README.md").lower() and "not evidence" in _read("README.md").lower()
    assert "not evidence of" in _read("docs/limitations.md").lower()


def test_architectures_and_tradeoffs_in_metrics_match_the_code():
    from attn_lab.experiments import ARCHITECTURES, TASK_TO_ARCHITECTURE, tradeoff_table

    metrics = _metrics()
    assert metrics["architectures"] == json.loads(json.dumps(ARCHITECTURES))
    assert set(metrics["architecture_matches"]) == set(TASK_TO_ARCHITECTURE)
    for task, architecture in TASK_TO_ARCHITECTURE.items():
        assert metrics["architecture_matches"][task]["name"] == architecture
    assert metrics["tradeoffs"] == tradeoff_table(seq_lengths=(8, 32, 128, 512, 2048), d_model=64)
    assert metrics["tradeoffs"][0]["attention_macs_estimate"] == 8192
    assert metrics["tradeoffs"][-1]["attention_macs_estimate"] == 536870912


# --------------------------------------------------------------------------- #
# Logs and live routes against the saved artifact
# --------------------------------------------------------------------------- #
def test_run_log_contains_measured_sections_and_artifact_summary():
    log = _read("results/run.log")
    for phrase in (
        "[corpus] documents=10", "vocabulary (19)", "train_windows=334 val_windows=81",
        "shared train/val docs=0", "[model] params=18547", "epoch  30",
        "[model] final train loss=0.5612", "val loss=0.9940 ppl=2.70",
        "[shapes] all checks passed=True", "[attention trace]", "causal weights=",
        "bidirectional weights=", "[samples] 6 sampled + 1 greedy",
        "distinct bigram ratio=0.158", "[masking audit]", "chance=0.167",
        "causal val acc=0.163", "bidirectional val acc=0.893", "gap=0.730",
        "[trade-offs]", "attn/rec=64.00x", "[architectures]", "[artifact]",
        "reload matches=True", "[saved] results/metrics.json",
    ):
        assert phrase in log, phrase


def test_api_smoke_log_shows_success_validation_and_filtering():
    log = _read("results/api_smoke.log")
    for phrase in (
        "GET /health -> 200", "GET /tickets -> 200", "GET /tickets?priority=High&limit=2 -> 200",
        "POST /tickets -> 201  [valid TicketIn]", "GET /tickets/108 -> 200",
        "Location: /tickets/108", "POST /tickets -> 422  [invalid priority]",
        "POST /tickets -> 422  [whitespace-only description]",
        "POST /tickets -> 422  [missing description]",
        "POST /tickets -> 422  [client tries to set status]",
        "GET /tickets/9999 -> 404", "POST /generate -> 200",
    ):
        assert phrase in log, phrase
    keys_line = next(line for line in log.splitlines() if "response keys:" in line)
    assert "internal_notes" not in keys_line
    for key in ("assignee", "created_at", "description", "id", "priority", "status", "title"):
        assert key in keys_line


def test_saved_pytest_log_matches_the_readme_test_count_and_has_no_failures():
    log_path = RESULTS / "pytest.log"
    if not log_path.exists() or log_path.stat().st_size < 100:
        pytest.skip("results/pytest.log is written after a full run; rerun to validate it")
    log = log_path.read_text(encoding="utf-8", errors="replace")
    summary = [line.strip() for line in log.splitlines() if line.strip()][-1]
    assert "failed" not in summary.lower(), summary
    assert "error" not in summary.lower(), summary
    passed_match = re.search(r"(\d+) passed", summary)
    assert passed_match, summary
    skipped_match = re.search(r"(\d+) skipped", summary)
    total = int(passed_match.group(1)) + (int(skipped_match.group(1)) if skipped_match else 0)
    readme = _read("README.md")
    assert f"{total} tests" in readme
    assert f"{total} passed" in readme
    assert total >= 300


def test_saved_artifact_serves_model_info_and_generation_without_injection():
    from fastapi.testclient import TestClient

    import attn_lab.api as api

    api.reset_state()
    try:
        with TestClient(api.app) as client:
            info = client.get("/model-info")
            assert info.status_code == 200
            body = info.json()
            assert body["available"] is True
            assert body["source"] == "artifact:model_transformer.npz"
            assert body["vocabulary"] == _metrics()["corpus"]["vocabulary"]
            assert body["config"]["vocab_size"] == 19 and body["config"]["causal"] is True
            assert body["param_count"] == 18547
            assert body["training"]["val_perplexity"] == pytest.approx(2.7021282915, abs=1e-6)

            payload = {"prompt": "the cat ", "max_new_tokens": 10, "temperature": 0.0, "top_k": None, "seed": 0}
            first = client.post("/generate", json=payload)
            second = client.post("/generate", json=payload)
            assert first.status_code == 200 and second.status_code == 200
            assert first.json()["text"] == second.json()["text"]
            assert first.json()["text"].startswith("the cat ")
            assert len(first.json()["text"]) == len(payload["prompt"]) + payload["max_new_tokens"]
            assert first.json()["model_source"] == "artifact:model_transformer.npz"
    finally:
        api.reset_state()


def test_pretrained_record_is_complete_and_matches_its_log():
    record = _pretrained()
    log = _read("results/pretrained.log")
    assert record["day"] == 17
    assert record["model"]["param_count"] == 66_955_010
    assert record["summary"]["n_clear_correct"] == record["summary"]["n_clear_examples"] == 4
    assert len(record["inference"]["predictions"]) == 5
    assert record["model_revision"] == "714eb0fa89d2f80546fda750413ed43d93601a13"
    for phrase in (
        "Day 17 - Task C: pretrained Transformer inference",
        "distilbert-base-uncased-finetuned-sst-2-english", "parameters] total=66,955,010",
        "tokens (11): ['[CLS]', 'i', 'love'", "-> NEGATIVE score=0.9990",
        "-> POSITIVE score=0.9830", "clear examples correct: 4/4",
        "[saved] results/pretrained.json",
    ):
        assert phrase in log, phrase

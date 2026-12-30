"""Task C — validate the saved DistilBERT model card and inference record.

These tests are offline: they read ``results/pretrained.json`` produced by
``scripts/run_pretrained.py`` and do not import torch or transformers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def pretrained() -> dict:
    path = RESULTS / "pretrained.json"
    assert path.exists(), "run `python scripts/run_pretrained.py` first"
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Provenance and model card
# --------------------------------------------------------------------------- #
def test_pretrained_record_and_log_are_saved():
    record = RESULTS / "pretrained.json"
    log = RESULTS / "pretrained.log"
    assert record.stat().st_size > 1000
    assert log.stat().st_size > 500
    text = log.read_text(encoding="utf-8")
    assert "distilbert-base-uncased-finetuned-sst-2-english" in text
    assert "tokens (" in text and "expected=" in text
    assert "[saved] results/pretrained.json" in text


def test_model_identity_task_and_pinned_revision(pretrained):
    assert pretrained["day"] == 17
    assert pretrained["model_id"] == "distilbert-base-uncased-finetuned-sst-2-english"
    assert "sentiment" in pretrained["task"].lower() and "sst-2" in pretrained["task"].lower()
    assert pretrained["model"]["id"] == pretrained["model_id"]
    revision = pretrained["model_revision"]
    assert isinstance(revision, str) and len(revision) == 40
    assert all(ch in "0123456789abcdef" for ch in revision)
    assert "huggingface_hub" in pretrained["model_revision_source"]


def test_model_weights_are_recorded(pretrained):
    model = pretrained["model"]
    assert "model.safetensors" in model["weight_files_in_repo"]
    assert any(f.endswith(".bin") for f in model["weight_files_in_repo"])
    assert "safetensors" in model["loaded_weight_format"]
    assert model["param_count"] == 66_955_010
    assert model["param_count"] > 60_000_000


def test_architecture_summary_is_encoder_only_distilbert(pretrained):
    arch = pretrained["model"]["architecture"]
    assert arch["pattern"] == "encoder-only"
    assert arch["family"] == "DistilBERT"
    assert "bidirectional" in arch["attention"].lower()
    assert "causal" in arch["attention"].lower() and "no causal mask" in arch["attention"].lower()
    assert arch["model_type"] == "distilbert"
    assert arch["hidden_size"] == 768
    assert arch["n_layers"] == 6
    assert arch["n_heads"] == 12
    assert arch["intermediate_size"] == 3072
    assert arch["max_position_embeddings"] == 512
    assert arch["vocab_size"] == 30_522
    assert arch["num_labels"] == 2
    assert arch["id2label"] == {"0": "NEGATIVE", "1": "POSITIVE"}
    assert arch["label2id"] == {"NEGATIVE": 0, "POSITIVE": 1}
    assert arch["activation"] == "gelu"


def test_summary_agrees_with_raw_model_config(pretrained):
    arch = pretrained["model"]["architecture"]
    raw = pretrained["model"]["raw_config"]
    assert raw["model_type"] == "distilbert"
    assert raw["architectures"] == ["DistilBertForSequenceClassification"]
    assert raw["dim"] == arch["hidden_size"] == 768
    assert raw["n_layers"] == arch["n_layers"] == 6
    assert raw["n_heads"] == arch["n_heads"] == 12
    assert raw["hidden_dim"] == arch["intermediate_size"] == 3072
    assert raw["vocab_size"] == arch["vocab_size"] == 30_522
    assert raw["max_position_embeddings"] == arch["max_position_embeddings"] == 512
    assert len(raw["id2label"]) == 2 and raw["id2label"] == {"0": "NEGATIVE", "1": "POSITIVE"}
    assert raw["sinusoidal_pos_embds"] is False
    assert arch["positional_encoding"] == "learned positional embeddings"
    assert raw["dropout"] == arch["dropout"] == 0.1
    assert raw["attention_dropout"] == arch["attention_dropout"] == 0.1
    assert raw["tie_weights_"] is True
    assert raw["is_encoder_decoder"] is False


# --------------------------------------------------------------------------- #
# Tokenizer card
# --------------------------------------------------------------------------- #
def test_tokenizer_configuration_is_recorded(pretrained):
    tok = pretrained["tokenizer"]
    assert tok["class"] == "BertTokenizer"
    assert tok["is_fast"] is True
    assert tok["vocab_size"] == 30_522
    assert tok["model_max_length"] == 512
    assert tok["do_lower_case"] is True
    assert tok["tokenize_chinese_chars"] is True
    assert tok["padding_side"] == "right" and tok["truncation_side"] == "right"
    assert tok["preprocessing"]["truncation"] is True
    assert tok["preprocessing"]["padding"] is False
    assert tok["preprocessing"]["max_length"] == 512
    assert "wordpiece" in tok["preprocessing"]["text"].lower()


def test_special_tokens_and_ids(pretrained):
    tok = pretrained["tokenizer"]
    assert tok["cls_token"] == "[CLS]" and tok["cls_token_id"] == 101
    assert tok["sep_token"] == "[SEP]" and tok["sep_token_id"] == 102
    assert tok["pad_token"] == "[PAD]" and tok["pad_token_id"] == 0
    assert tok["unk_token"] == "[UNK]" and tok["unk_token_id"] == 100
    assert tok["mask_token"] == "[MASK]" and tok["mask_token_id"] == 103
    assert tok["special_tokens_map"] == {
        "unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]",
        "cls_token": "[CLS]", "mask_token": "[MASK]",
    }
    assert sorted(tok["all_special_ids"]) == [0, 100, 101, 102, 103]


# --------------------------------------------------------------------------- #
# Inference records
# --------------------------------------------------------------------------- #
def test_five_examples_were_run_and_all_unambiguous_ones_are_correct(pretrained):
    inference = pretrained["inference"]
    predictions = inference["predictions"]
    assert len(predictions) == 5
    clear = [p for p in predictions if p["expected_label"] is not None]
    assert len(clear) == 4
    assert all(p["matches_expected"] is True for p in clear)
    assert pretrained["summary"] == {
        "n_examples": 5,
        "n_clear_examples": 4,
        "n_clear_correct": 4,
        "neutral_example_still_forced_to_binary": "The package arrived on Tuesday.",
    }
    assert inference["device"] == "cpu"
    assert inference["eval_mode"] is True and inference["no_grad"] is True
    assert "softmax" in inference["postprocessing"]


def test_predictions_have_consistent_labels_probabilities_and_logits(pretrained):
    arch = pretrained["model"]["architecture"]
    id2label = arch["id2label"]
    for p in pretrained["inference"]["predictions"]:
        assert p["predicted_label"] in {"POSITIVE", "NEGATIVE"}
        assert p["expected_label"] in {"POSITIVE", "NEGATIVE", None}
        assert set(p["probabilities"]) == {"POSITIVE", "NEGATIVE"}
        assert sum(p["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
        assert all(0.0 <= v <= 1.0 for v in p["probabilities"].values())
        assert p["score"] == pytest.approx(p["probabilities"][p["predicted_label"]], abs=1e-9)
        assert p["score"] == pytest.approx(max(p["probabilities"].values()), abs=1e-9)
        assert len(p["logits"]) == 2
        best = max(range(2), key=lambda i: p["logits"][i])
        assert p["predicted_label"] == id2label[str(best)]
        if p["expected_label"] is None:
            assert p["matches_expected"] is None
        else:
            assert p["matches_expected"] is (p["predicted_label"] == p["expected_label"])


def test_clear_examples_have_the_expected_labels_and_high_confidence(pretrained):
    by_text = {p["text"]: p for p in pretrained["inference"]["predictions"]}
    assert by_text["I love this product, it works perfectly."]["predicted_label"] == "POSITIVE"
    assert by_text["This was a terrible experience and I want a refund."]["predicted_label"] == "NEGATIVE"
    assert by_text["The hotel room was spotless and the staff were very helpful."]["predicted_label"] == "POSITIVE"
    assert by_text["I would not recommend this restaurant to anyone."]["predicted_label"] == "NEGATIVE"
    assert by_text["I would not recommend this restaurant to anyone."]["note"] == "negation"
    for p in by_text.values():
        if p["expected_label"] is not None:
            assert p["score"] > 0.90, p["text"]


def test_neutral_sentence_is_forced_to_a_binary_label_with_high_confidence(pretrained):
    neutral = next(p for p in pretrained["inference"]["predictions"] if p["expected_label"] is None)
    assert neutral["text"] == "The package arrived on Tuesday."
    assert neutral["predicted_label"] in {"POSITIVE", "NEGATIVE"}
    assert neutral["score"] > 0.9, "two-way SST-2 models can be confidently wrong about neutrality"
    assert "forced" in neutral["note"]
    # This is the limitation worth remembering: the head has no 'neutral' class.
    assert pretrained["model"]["architecture"]["num_labels"] == 2


def test_tokenization_aligns_tokens_ids_and_attention_mask(pretrained):
    tok = pretrained["tokenizer"]
    arch = pretrained["model"]["architecture"]
    for p in pretrained["inference"]["predictions"]:
        t = p["tokenization"]
        assert t["n_tokens"] == len(t["tokens"]) == len(t["input_ids"]) == len(t["attention_mask"])
        assert t["tokens"][0] == "[CLS]" and t["tokens"][-1] == "[SEP]"
        assert t["input_ids"][0] == tok["cls_token_id"] == 101
        assert t["input_ids"][-1] == tok["sep_token_id"] == 102
        assert all(v == 1 for v in t["attention_mask"]), "no padding is used"
        assert t["unknown_token_count"] == 0
        assert t["truncated"] is False
        assert 3 <= t["n_tokens"] <= min(arch["max_position_embeddings"], tok["model_max_length"]) == 512
        assert all(isinstance(i, int) and 0 <= i < arch["vocab_size"] for i in t["input_ids"])


def test_wordpiece_subword_tokenization_is_visible(pretrained):
    predictions = pretrained["inference"]["predictions"]
    refund = next(p for p in predictions if "refund" in p["text"])["tokenization"]["tokens"]
    assert "ref" in refund and "##und" in refund, "WordPiece splits an unknown whole word into subwords"
    spotless = next(p for p in predictions if "spotless" in p["text"])["tokenization"]["tokens"]
    assert "spot" in spotless and "##less" in spotless
    first = predictions[0]["tokenization"]
    assert first["tokens"] == [
        "[CLS]", "i", "love", "this", "product", ",", "it", "works", "perfectly", ".", "[SEP]",
    ]
    assert first["input_ids"] == [101, 1045, 2293, 2023, 4031, 1010, 2009, 2573, 6669, 1012, 102]


def test_environment_and_timing_are_recorded(pretrained):
    env = pretrained["environment"]
    for key in ("python", "platform", "numpy", "torch", "transformers", "tokenizers"):
        assert isinstance(env[key], str) and env[key], key
    assert pretrained["compute"]["load_seconds"] >= 0
    assert pretrained["compute"]["total_seconds"] >= pretrained["compute"]["load_seconds"]
    assert pretrained["notes"] and any("encoder-only" in n for n in pretrained["notes"])

"""Experiment functions: shape walkthrough, trace, architecture map, leak audit, trade-offs."""

from __future__ import annotations

import numpy as np
import pytest

from attn_lab.attention import causal_mask, scaled_dot_product_attention
from attn_lab.experiments import (
    ARCHITECTURES,
    TASK_TO_ARCHITECTURE,
    attention_example,
    bigram_report,
    make_next_token_audit_data,
    masking_audit,
    match_architecture,
    shape_walkthrough,
    tradeoff_table,
)


# --------------------------------------------------------------------------- #
# Shape walkthrough
# --------------------------------------------------------------------------- #
def test_shape_walkthrough_reports_consistent_tensor_dimensions():
    result = shape_walkthrough(batch=2, seq_len=4, d_model=8, n_heads=2, seed=0)
    shapes = result["shapes"]
    assert shapes["X"] == [2, 4, 8]
    assert shapes["Wq_Wk_Wv_Wo"] == [8, 8]
    assert shapes["Q_projected"] == [2, 4, 8]
    assert shapes["Q_per_head"] == shapes["K_per_head"] == shapes["V_per_head"] == [2, 2, 4, 4]
    assert shapes["scores_per_head"] == shapes["weights_per_head"] == [2, 2, 4, 4]
    assert shapes["context_per_head"] == [2, 2, 4, 4]
    assert shapes["concat_heads"] == [2, 4, 8]
    assert shapes["output"] == [2, 4, 8]
    assert result["config"]["d_head"] == 4
    assert all(result["checks"].values())
    assert result["param_shapes"]["Wq"] == [8, 8]
    assert result["param_shapes"]["bo"] == [8]
    assert result["param_count"] == 4 * 8 * 8 + 4 * 8


def test_shape_walkthrough_mask_is_causal_and_deterministic():
    a = shape_walkthrough(seed=5)
    b = shape_walkthrough(seed=5)
    c = shape_walkthrough(seed=6)
    assert a == b
    assert a["mask"] != c["mask"] or a["param_shapes"] == c["param_shapes"]
    assert np.array_equal(np.array(a["mask"]), causal_mask(4))


def test_shape_walkthrough_rejects_empty_batch_or_sequence():
    with pytest.raises(ValueError):
        shape_walkthrough(batch=0)
    with pytest.raises(ValueError):
        shape_walkthrough(seq_len=0)


# --------------------------------------------------------------------------- #
# Hand-checkable attention trace
# --------------------------------------------------------------------------- #
def test_attention_example_matches_independent_calculation():
    ex = attention_example()
    Q, K, V = ex["Q"], ex["K"], ex["V"]
    assert Q.shape == K.shape == (3, 2) and V.shape == (3, 2)
    assert ex["d_k"] == 2
    assert ex["scale"] == pytest.approx(1 / np.sqrt(2))
    assert np.array_equal(ex["raw_scores"], Q @ K.T)
    assert np.allclose(ex["scores"], Q @ K.T / np.sqrt(2))

    out_b, w_b = scaled_dot_product_attention(Q, K, V)
    out_c, w_c = scaled_dot_product_attention(Q, K, V, mask=causal_mask(3))
    assert np.allclose(ex["weights_bidirectional"], w_b)
    assert np.allclose(ex["output_bidirectional"], out_b)
    assert np.allclose(ex["weights_causal"], w_c)
    assert np.allclose(ex["output_causal"], out_c)


def test_attention_example_shows_causal_vs_bidirectional_difference():
    ex = attention_example()
    wc, wb = ex["weights_causal"], ex["weights_bidirectional"]
    # Row 0: causal attention can only return value 0; bidirectional mixes all values.
    assert np.allclose(wc[0], [1.0, 0.0, 0.0])
    assert np.all(wb[0] > 0) and wb[0, 1] > 0
    assert np.allclose(ex["output_causal"][0], ex["V"][0])
    # Every causal row zeroes future keys; every bidirectional weight is positive.
    for i in range(3):
        assert np.all(wc[i, i + 1:] == 0.0)
        assert np.allclose(wc[i].sum(), 1.0) and np.allclose(wb[i].sum(), 1.0)
    assert np.all(wb > 0)
    # Last row sees the whole prefix in both modes, so it is identical.
    assert np.allclose(wc[2], wb[2])
    assert np.allclose(ex["output_causal"][2], ex["output_bidirectional"][2])
    # Rows 0 and 1 differ because only bidirectional attention sees later tokens.
    assert not np.allclose(ex["output_causal"][0], ex["output_bidirectional"][0])
    assert not np.allclose(ex["output_causal"][1], ex["output_bidirectional"][1])


def test_attention_example_outputs_equal_weights_times_values():
    ex = attention_example()
    assert np.allclose(ex["output_causal"], ex["weights_causal"] @ ex["V"])
    assert np.allclose(ex["output_bidirectional"], ex["weights_bidirectional"] @ ex["V"])


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
def test_architecture_registry_has_the_three_patterns_with_evidence():
    assert [a["name"] for a in ARCHITECTURES] == ["encoder-only", "decoder-only", "encoder-decoder"]
    for arch in ARCHITECTURES:
        assert arch["attention"] and arch["representative_models"] and arch["tasks"]
        assert arch["why"] and arch["not_for"]
    by_name = {a["name"]: a for a in ARCHITECTURES}
    assert "bidirectional" in by_name["encoder-only"]["attention"]
    assert "causal" in by_name["decoder-only"]["attention"]
    assert "cross-attention" in by_name["encoder-decoder"]["attention"]
    assert "BERT" in by_name["encoder-only"]["representative_models"]
    assert "GPT-2" in by_name["decoder-only"]["representative_models"]
    assert "T5" in by_name["encoder-decoder"]["representative_models"]


@pytest.mark.parametrize(
    "task,expected",
    [
        ("sentiment classification", "encoder-only"),
        ("Named Entity Recognition", "encoder-only"),
        ("next-token generation", "decoder-only"),
        (" chat completion ", "decoder-only"),
        ("machine translation", "encoder-decoder"),
        ("document summarisation", "encoder-decoder"),
    ],
)
def test_known_tasks_match_the_expected_architecture(task, expected):
    match = match_architecture(task)
    assert match["name"] == expected
    assert match["task"] == task.strip().lower()
    assert match["representative_models"]


def test_every_registered_task_has_a_match_and_unknown_tasks_raise():
    for task, architecture in TASK_TO_ARCHITECTURE.items():
        assert match_architecture(task)["name"] == architecture
    with pytest.raises(KeyError):
        match_architecture("time travel debugging")


# --------------------------------------------------------------------------- #
# Leak-audit data
# --------------------------------------------------------------------------- #
def test_audit_data_is_shifted_next_token_pairs():
    X, Y = make_next_token_audit_data(50, seq_len=7, vocab_size=6, seed=0)
    assert X.shape == Y.shape == (50, 7)
    assert X.dtype == np.int64 and Y.dtype == np.int64
    assert np.array_equal(Y[:, :-1], X[:, 1:]), "Y[:, t] is literally the next input token"
    assert X.min() >= 0 and X.max() < 6 and Y.min() >= 0 and Y.max() < 6
    X2, Y2 = make_next_token_audit_data(50, seq_len=7, vocab_size=6, seed=0)
    assert np.array_equal(X, X2) and np.array_equal(Y, Y2)
    X3, _ = make_next_token_audit_data(50, seq_len=7, vocab_size=6, seed=1)
    assert not np.array_equal(X, X3)


@pytest.mark.parametrize("kwargs", [{"n_sequences": 0}, {"n_sequences": 2, "seq_len": 0}, {"n_sequences": 2, "vocab_size": 1}])
def test_audit_data_validation(kwargs):
    with pytest.raises(ValueError):
        make_next_token_audit_data(**kwargs)


# --------------------------------------------------------------------------- #
# Masking audit (one shared run)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def audit():
    return masking_audit(seed=0)


def test_masking_audit_causal_model_is_at_chance_on_held_out_data(audit):
    record = audit["causal"]
    assert record["val_accuracy"] < audit["chance_accuracy"] + 0.05
    assert audit["assertions"]["causal_is_near_chance"] is True
    assert record["val_loss"] > 1.8  # ln(6) = 1.79 for a uniform predictor
    # Training accuracy above validation accuracy is ordinary memorisation.
    assert record["train_accuracy"] > record["val_accuracy"]


def test_masking_audit_bidirectional_model_leaks_the_next_token(audit):
    record = audit["bidirectional"]
    assert record["val_accuracy"] > 0.80
    assert audit["assertions"]["bidirectional_is_above_chance"] is True
    assert record["val_loss"] < audit["causal"]["val_loss"]
    assert record["train_accuracy"] > 0.80


def test_masking_audit_gap_and_controls(audit):
    assert audit["accuracy_gap"] == pytest.approx(
        audit["bidirectional"]["val_accuracy"] - audit["causal"]["val_accuracy"]
    )
    assert audit["accuracy_gap"] > 0.5
    assert audit["assertions"] == {
        "causal_is_near_chance": True,
        "bidirectional_is_above_chance": True,
        "gap_exceeds_half": True,
        "same_parameter_count": True,
    }
    assert audit["causal"]["param_count"] == audit["bidirectional"]["param_count"]
    assert len(audit["causal"]["history"]) == audit["config"]["epochs"]
    assert len(audit["bidirectional"]["history"]) == audit["config"]["epochs"]
    assert audit["chance_accuracy"] == pytest.approx(1 / audit["config"]["vocab_size"])
    assert "leakage" in audit["conclusion"].lower()


def test_the_only_difference_between_audit_models_is_information_flow(audit):
    causal = audit["_models"]["causal"]
    bidir = audit["_models"]["bidirectional"]
    assert causal.causal is True and bidir.causal is False
    c_cfg, b_cfg = causal.config.to_dict(), bidir.config.to_dict()
    assert {k: v for k, v in c_cfg.items() if k != "causal"} == {
        k: v for k, v in b_cfg.items() if k != "causal"
    }
    assert set(causal.params) == set(bidir.params)
    for name in causal.params:
        assert causal.params[name].shape == bidir.params[name].shape

    X, _ = make_next_token_audit_data(2, seq_len=8, vocab_size=6, seed=99)
    X_future = X.copy()
    X_future[:, 4] = (X_future[:, 4] + 1) % 6
    with np.errstate(all="ignore"):
        causal_before = causal.forward(X)[0]
        causal_after = causal.forward(X_future)[0]
        bidir_before = bidir.forward(X)[0]
        bidir_after = bidir.forward(X_future)[0]
    assert np.allclose(causal_before[:, :4], causal_after[:, :4])
    assert not np.allclose(bidir_before[:, :4], bidir_after[:, :4], atol=1e-10)


# --------------------------------------------------------------------------- #
# Trade-offs
# --------------------------------------------------------------------------- #
def test_tradeoff_table_uses_the_documented_scaling_formulas():
    rows = tradeoff_table(seq_lengths=(8, 32, 128, 512, 2048), d_model=64)
    assert [r["seq_len"] for r in rows] == [8, 32, 128, 512, 2048]
    for row in rows:
        T, D = row["seq_len"], 64
        assert row["attention_score_entries"] == T * T
        assert row["attention_macs_estimate"] == 2 * T * T * D
        assert row["recurrent_macs_estimate"] == T * D * D
        assert row["attention_to_recurrent_macs_ratio"] == pytest.approx(2 * T / D)
        assert row["attention_parallel_positions_during_training"] == T
        assert row["recurrent_sequential_steps"] == T
        assert row["crossover"] is (T > D / 2)


def test_tradeoff_table_shows_quadratic_doubling_and_a_crossover():
    rows = tradeoff_table(seq_lengths=(8, 16, 32, 64, 128), d_model=64)
    # Doubling T multiplies score entries by 4 and recurrence MACs only by 2.
    assert rows[1]["attention_score_entries"] == 4 * rows[0]["attention_score_entries"]
    assert rows[1]["recurrent_macs_estimate"] == 2 * rows[0]["recurrent_macs_estimate"]
    assert rows[2]["crossover"] is False  # T == d_model: equal MACs, no strict crossover
    assert rows[3]["crossover"] is True
    assert rows[-1]["attention_to_recurrent_macs_ratio"] == pytest.approx(4.0)


def test_tradeoff_table_validation_and_single_row():
    assert tradeoff_table(seq_lengths=[4], d_model=8)[0]["attention_to_recurrent_macs_ratio"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        tradeoff_table(seq_lengths=[0], d_model=8)
    with pytest.raises(ValueError):
        tradeoff_table(seq_lengths=[4], d_model=0)


# --------------------------------------------------------------------------- #
# Sample diversity report
# --------------------------------------------------------------------------- #
def test_bigram_report_counts_distinct_and_repeated_pairs():
    report = bigram_report(["aba"])
    assert report == {
        "n_bigrams": 2, "distinct_bigrams": 2,
        "distinct_bigram_ratio": 1.0, "repeated_bigram_fraction": 0.0,
    }
    report = bigram_report(["aaa"])
    assert report["n_bigrams"] == 2 and report["distinct_bigrams"] == 1
    assert report["distinct_bigram_ratio"] == pytest.approx(0.5)
    assert report["repeated_bigram_fraction"] == pytest.approx(1.0)


def test_bigram_report_handles_empty_or_short_samples():
    assert bigram_report([])["distinct_bigram_ratio"] == 0.0
    assert bigram_report(["a", ""])["n_bigrams"] == 0

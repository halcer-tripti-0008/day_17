"""End-to-end TinyTransformer: shapes, causality, loss, gradients, persistence."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from attn_lab.model import TinyTransformer, TransformerConfig


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_config_defaults_and_derived_head_size():
    cfg = TransformerConfig(vocab_size=11)
    assert cfg.d_model == 32 and cfg.n_heads == 4 and cfg.d_head == 8
    assert cfg.causal is True and cfg.tie_weights is True
    assert cfg.to_dict()["vocab_size"] == 11
    assert "d_head" not in cfg.to_dict()


def test_config_round_trips_through_dict_and_ignores_derived_d_head():
    cfg = TransformerConfig(11, d_model=16, n_heads=2, n_layers=3, d_ff=24, max_seq_len=9, causal=False, tie_weights=False)
    data = cfg.to_dict()
    assert TransformerConfig.from_dict(data) == cfg
    data["d_head"] = 8
    assert TransformerConfig.from_dict(data) == cfg


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 1},
        {"vocab_size": 5, "d_model": 0},
        {"vocab_size": 5, "d_model": 8, "n_heads": 0},
        {"vocab_size": 5, "d_model": 8, "n_heads": 3},
        {"vocab_size": 5, "n_layers": 0},
        {"vocab_size": 5, "d_ff": 0},
        {"vocab_size": 5, "max_seq_len": 0},
        {"vocab_size": 5, "eps": 0.0},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        TransformerConfig(**kwargs)


def test_config_from_dict_rejects_unknown_fields():
    with pytest.raises(ValueError, match="unknown config"):
        TransformerConfig.from_dict({"vocab_size": 5, "dropout": 0.1})


def test_replace_returns_a_new_validated_config():
    cfg = TransformerConfig(5, d_model=8, n_heads=2)
    changed = replace(cfg, n_heads=4)
    assert changed.n_heads == 4 and changed.d_head == 2
    assert cfg.n_heads == 2


# --------------------------------------------------------------------------- #
# Parameter inventory
# --------------------------------------------------------------------------- #
def test_parameter_count_matches_the_architecture_formula():
    model = TinyTransformer(
        vocab_size=5, d_model=8, n_heads=2, n_layers=2, d_ff=16,
        max_seq_len=6, tie_weights=True, seed=0,
    )
    D, F, V, T, L = 8, 16, 5, 6, 2
    block = 4 * D * D + 4 * D + 4 * D + (2 * D * F + F + D)
    expected = V * D + T * D + L * block + 2 * D + V  # no separate W_out when tied
    assert model.param_count == expected == 1309
    assert model.param_count == sum(p.size for p in model.params.values())
    assert "W_out" not in model.params
    assert all(not np.shares_memory(p, q) for p, q in zip(model.params.values(), list(model.params.values())[1:]))


def test_untied_model_has_a_separate_output_projection():
    tied = TinyTransformer(vocab_size=5, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=6, tie_weights=True, seed=0)
    untied = TinyTransformer(vocab_size=5, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=6, tie_weights=False, seed=0)
    assert "W_out" in untied.params and untied.W_out.shape == (8, 5)
    assert untied.param_count == tied.param_count + 8 * 5
    assert untied.tie_weights is False


def test_same_seed_reproduces_every_parameter_and_different_seed_does_not():
    kwargs = dict(vocab_size=5, d_model=8, n_heads=2, n_layers=2, d_ff=16, max_seq_len=6)
    a = TinyTransformer(seed=7, **kwargs)
    b = TinyTransformer(seed=7, **kwargs)
    c = TinyTransformer(seed=8, **kwargs)
    for name in a.params:
        assert np.array_equal(a.params[name], b.params[name]), name
    assert any(not np.array_equal(a.params[name], c.params[name]) for name in a.params)


# --------------------------------------------------------------------------- #
# Forward and causality
# --------------------------------------------------------------------------- #
@pytest.fixture
def model_and_batch(rng):
    model = TinyTransformer(vocab_size=5, d_model=8, n_heads=2, n_layers=2, d_ff=16, max_seq_len=6, seed=0)
    X = rng.integers(0, 5, size=(2, 4))
    Y = rng.integers(0, 5, size=(2, 4))
    return model, X, Y


def test_forward_logits_shape_and_probabilities(model_and_batch):
    model, X, _ = model_and_batch
    logits, cache = model.forward(X)
    assert logits.shape == (2, 4, 5)
    assert cache["logits"].shape == logits.shape
    assert cache["mask"].shape == (4, 4)
    probs = model.predict_proba(X)
    assert probs.shape == logits.shape
    assert np.all(probs > 0) and np.allclose(probs.sum(axis=-1), 1.0)
    assert np.allclose(np.argmax(probs, axis=-1), np.argmax(logits, axis=-1))


def test_causal_model_does_not_look_ahead(model_and_batch):
    model, X, _ = model_and_batch
    X2 = X.copy()
    X2[:, 2:] = (X2[:, 2:] + 1) % 5
    logits1, _ = model.forward(X)
    logits2, _ = model.forward(X2)
    assert np.allclose(logits1[:, :2], logits2[:, :2]), "positions 0 and 1 cannot see tokens 2 and 3"
    assert not np.allclose(logits1[:, 2:], logits2[:, 2:])
    assert model.causal is True


def test_bidirectional_model_does_look_ahead(rng):
    model = TinyTransformer(vocab_size=5, d_model=8, n_heads=2, n_layers=2, d_ff=16, max_seq_len=6, causal=False, seed=0)
    X = rng.integers(0, 5, size=(2, 4))
    X2 = X.copy()
    X2[0, 3] = (X2[0, 3] + 1) % 5
    logits1, cache = model.forward(X)
    logits2, _ = model.forward(X2)
    assert cache["mask"] is None
    assert not np.allclose(logits1[0, 0], logits2[0, 0]), "position 0 now reads future position 3"
    assert np.allclose(logits1[1], logits2[1]), "the other batch element is unchanged"


def test_first_position_logits_ignore_the_rest_of_the_sequence(model_and_batch):
    model, X, _ = model_and_batch
    X2 = X.copy()
    X2[:, 1:] = (X2[:, 1:] + 2) % 5
    a, _ = model.forward(X)
    b, _ = model.forward(X2)
    assert np.allclose(a[:, 0], b[:, 0])


def test_forward_padding_position_embeddings_for_shorter_sequences(rng):
    model = TinyTransformer(vocab_size=5, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=6, seed=0)
    X = rng.integers(0, 5, size=(1, 3))
    logits3, cache3 = model.forward(X)
    # The first three positions use exactly the same embeddings as in a length-6 input.
    X6 = np.concatenate([X, np.zeros((1, 3), dtype=np.int64)], axis=1)
    _, cache6 = model.forward(X6)
    assert np.array_equal(cache3["emb"], cache6["emb"][:, :3])
    assert logits3.shape == (1, 3, 5)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "X",
    [
        np.array([0, 1, 2]),                         # 1-D
        np.array([[0.0, 1.0]]),                      # float ids
        np.array([[0, 5]]),                          # id == vocab_size
        np.array([[-1, 2]]),                         # negative id
        np.empty((2, 0), dtype=int),                 # empty time
        np.array([[0, 1, 2, 3, 4, 5, 0]]),           # longer than max_seq_len=6
    ],
)
def test_forward_rejects_invalid_tokens(model_and_batch, X):
    model, _, _ = model_and_batch
    with pytest.raises(ValueError):
        model.forward(X)


def test_forward_rejects_empty_batch(model_and_batch):
    model, _, _ = model_and_batch
    with pytest.raises(ValueError, match="non-empty"):
        model.forward(np.empty((0, 3), dtype=int))


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def test_loss_equals_manual_cross_entropy(model_and_batch):
    model, X, Y = model_and_batch
    logits, _ = model.forward(X)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    picked = np.take_along_axis(p, Y[..., None], axis=-1)[..., 0]
    expected = float(-np.mean(np.log(picked)))
    assert model.loss(X, Y) == pytest.approx(expected, abs=1e-12)
    report = model.evaluate(X, Y)
    assert report["loss"] == pytest.approx(expected, abs=1e-12)
    assert report["perplexity"] == pytest.approx(np.exp(expected), rel=1e-12)
    assert report["token_accuracy"] == pytest.approx(float(np.mean(np.argmax(logits, axis=-1) == Y)))
    assert report["n_tokens"] == X.size


def test_loss_uses_per_token_mask_weights(model_and_batch):
    model, X, Y = model_and_batch
    mask = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=float)
    logits, _ = model.forward(X)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    picked = np.take_along_axis(p, Y[..., None], axis=-1)[..., 0]
    expected = -np.sum(np.log(picked) * mask) / mask.sum()
    assert model.loss(X, Y, mask=mask) == pytest.approx(float(expected), abs=1e-12)
    assert model.evaluate(X, Y, mask=mask)["n_tokens"] == 2


def test_loss_mask_validation(model_and_batch):
    model, X, Y = model_and_batch
    with pytest.raises(ValueError, match="same shape"):
        model.loss(X, Y, mask=np.ones((2, 3)))
    with pytest.raises(ValueError, match="non-negative"):
        model.loss(X, Y, mask=-np.ones_like(Y, dtype=float))
    with pytest.raises(ValueError, match="no tokens"):
        model.loss(X, Y, mask=np.zeros_like(Y, dtype=float))
    mask = np.ones_like(Y, dtype=float)
    mask[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.loss(X, Y, mask=mask)


def test_target_validation(model_and_batch):
    model, X, _ = model_and_batch
    with pytest.raises(ValueError, match="Y shape"):
        model.loss(X, np.zeros((2, 3), dtype=int))
    with pytest.raises(ValueError, match="integer"):
        model.loss(X, np.zeros((2, 4), dtype=float))
    with pytest.raises(ValueError, match="outside"):
        model.loss(X, np.full((2, 4), 5, dtype=int))
    with pytest.raises(ValueError, match="outside"):
        model.loss(X, np.full((2, 4), -1, dtype=int))


# --------------------------------------------------------------------------- #
# Backward pass
# --------------------------------------------------------------------------- #
def test_loss_and_grads_returns_all_parameters_with_correct_shapes(model_and_batch):
    model, X, Y = model_and_batch
    result = model.loss_and_grads(X, Y)
    assert set(result.grads) == set(model.params)
    for name, param in model.params.items():
        assert result.grads[name].shape == param.shape, name
    assert result.n_tokens == X.size
    assert result.accuracy == pytest.approx(model.evaluate(X, Y)["token_accuracy"])
    assert result.grad_norm > 0
    assert result.grad_norm == pytest.approx(
        float(np.sqrt(sum(float(np.sum(g * g)) for g in result.grads.values())))
    )


def test_full_model_backward_matches_finite_differences(model_and_batch, numeric_grad, rng):
    model, X, Y = model_and_batch
    mask = np.array([[1.0, 1.0, 0.5, 0.0], [1.0, 0.0, 1.0, 1.0]])
    result = model.loss_and_grads(X, Y, mask=mask)

    def loss():
        return model.loss(X, Y, mask=mask)

    for name, param in model.params.items():
        assert result.grads[name].shape == param.shape
        for _ in range(1):
            idx = tuple(int(i) for i in rng.integers(0, param.shape))
            assert numeric_grad(loss, param, idx, eps=1e-6) == pytest.approx(result.grads[name][idx], abs=2e-6), name


def test_untied_model_backward_matches_finite_differences(rng, numeric_grad):
    model = TinyTransformer(
        vocab_size=5, d_model=4, n_heads=2, n_layers=1, d_ff=8, max_seq_len=5,
        tie_weights=False, seed=3,
    )
    X = rng.integers(0, 5, size=(2, 3))
    Y = rng.integers(0, 5, size=(2, 3))
    result = model.loss_and_grads(X, Y)

    def loss():
        return model.loss(X, Y)

    for name in ("W_out", "b_out", "tok_emb", "blocks.0.ffn.W1"):
        param = model.params[name]
        idx = tuple(int(i) for i in rng.integers(0, param.shape))
        assert numeric_grad(loss, param, idx, eps=1e-6) == pytest.approx(result.grads[name][idx], abs=2e-6), name


def test_tied_embedding_gradient_receives_both_the_input_and_output_paths(rng):
    model = TinyTransformer(vocab_size=5, d_model=4, n_heads=2, n_layers=1, d_ff=8, max_seq_len=5, tie_weights=True, seed=0)
    X = np.array([[0, 1]])
    Y = np.array([[1, 2]])
    result = model.loss_and_grads(X, Y)
    # Head path alone is h_ln^T @ dlogits; compare to the total tok_emb gradient.
    _, cache = model.forward(X)
    logits = cache["logits"]
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    dlogits = p.copy()
    np.put_along_axis(dlogits, Y[..., None], np.take_along_axis(dlogits, Y[..., None], axis=-1) - 1.0, axis=-1)
    dlogits /= Y.size
    head_only = (cache["h_ln"].reshape(-1, 4).T @ dlogits.reshape(-1, 5)).T
    assert not np.allclose(result.grads["tok_emb"], head_only), "input embedding path must also contribute"
    # The output-layer-only parameters include b_out with the usual sum(dlogits).
    assert np.allclose(result.grads["b_out"], dlogits.reshape(-1, 5).sum(axis=0))


def test_clip_norm_scales_gradients_but_reports_raw_norm(model_and_batch):
    model, X, Y = model_and_batch
    raw = model.loss_and_grads(X, Y)
    clipped = model.loss_and_grads(X, Y, clip_norm=raw.grad_norm / 10.0)
    clipped_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in clipped.grads.values())))
    assert clipped.grad_norm == pytest.approx(raw.grad_norm)
    assert clipped_norm == pytest.approx(raw.grad_norm / 10.0, rel=1e-6)
    for name in raw.grads:
        assert np.allclose(clipped.grads[name], raw.grads[name] / 10.0)
    with pytest.raises(ValueError, match="clip_norm"):
        model.loss_and_grads(X, Y, clip_norm=0.0)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def test_save_load_round_trip_restores_config_parameters_metadata_and_logits(model_and_batch, tmp_path):
    model, X, Y = model_and_batch
    path = tmp_path / "model.npz"
    meta_in = {"itos": ["a", "b", "c", "d", "e"], "note": "hello", "val_loss": 0.5}
    model.save(path, meta=meta_in)
    loaded, meta = TinyTransformer.load(path)

    assert loaded.config == model.config
    assert meta["itos"] == meta_in["itos"]
    assert meta["note"] == "hello" and meta["val_loss"] == 0.5
    assert meta["model_type"] == "tiny_transformer"
    for name in model.params:
        assert np.array_equal(loaded.params[name], model.params[name]), name
    assert np.array_equal(model.predict_proba(X), loaded.predict_proba(X))
    assert loaded.loss(X, Y) == pytest.approx(model.loss(X, Y), abs=1e-15)


def test_load_detects_missing_and_extra_parameters(model_and_batch, tmp_path):
    model, X, _ = model_and_batch
    path = tmp_path / "model.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as data:
        payload = {k: np.array(data[k]) for k in data.files}

    missing = dict(payload)
    missing.pop("b_out")
    np.savez_compressed(tmp_path / "missing.npz", **missing)
    with pytest.raises(ValueError, match="missing"):
        TinyTransformer.load(tmp_path / "missing.npz")

    extra = dict(payload)
    extra["surprise"] = np.zeros(1)
    np.savez_compressed(tmp_path / "extra.npz", **extra)
    with pytest.raises(ValueError, match="extra"):
        TinyTransformer.load(tmp_path / "extra.npz")


def test_load_detects_parameter_shape_mismatch_and_wrong_model_type(model_and_batch, tmp_path):
    model, _, _ = model_and_batch
    path = tmp_path / "model.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as data:
        payload = {k: np.array(data[k]) for k in data.files}

    bad_shape = dict(payload)
    bad_shape["b_out"] = np.zeros(7)
    np.savez_compressed(tmp_path / "shape.npz", **bad_shape)
    with pytest.raises(ValueError, match="shape"):
        TinyTransformer.load(tmp_path / "shape.npz")

    wrong = dict(payload)
    meta = json.loads(str(wrong["meta"]))
    meta["model_type"] = "something_else"
    wrong["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(tmp_path / "wrong.npz", **wrong)
    with pytest.raises(ValueError, match="not a tiny transformer"):
        TinyTransformer.load(tmp_path / "wrong.npz")


def test_load_detects_missing_or_corrupt_metadata(model_and_batch, tmp_path):
    model, _, _ = model_and_batch
    path = tmp_path / "model.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as data:
        payload = {k: np.array(data[k]) for k in data.files}

    no_meta = dict(payload)
    no_meta.pop("meta")
    np.savez_compressed(tmp_path / "no_meta.npz", **no_meta)
    with pytest.raises(ValueError, match="no metadata"):
        TinyTransformer.load(tmp_path / "no_meta.npz")

    bad_meta = dict(payload)
    bad_meta["meta"] = np.array("{not json")
    np.savez_compressed(tmp_path / "bad_meta.npz", **bad_meta)
    with pytest.raises(json.JSONDecodeError):
        TinyTransformer.load(tmp_path / "bad_meta.npz")

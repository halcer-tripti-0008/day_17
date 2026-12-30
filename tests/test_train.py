"""Optimisation utilities and the training loop."""

from __future__ import annotations

import numpy as np
import pytest

from attn_lab.model import TinyTransformer
from attn_lab.train import adam_update, clip_gradients, init_adam, train_transformer


# --------------------------------------------------------------------------- #
# Gradient clipping
# --------------------------------------------------------------------------- #
def test_clip_gradients_below_threshold_leaves_gradients_untouched():
    grads = {"a": np.array([3.0, 0.0]), "b": np.array([4.0])}
    norm, scale = clip_gradients(grads, 10.0)
    assert norm == pytest.approx(5.0)
    assert scale == 1.0
    assert np.array_equal(grads["a"], [3.0, 0.0]) and np.array_equal(grads["b"], [4.0])


def test_clip_gradients_above_threshold_scales_global_norm_in_place():
    grads = {"a": np.array([3.0, 0.0]), "b": np.array([4.0])}
    norm, scale = clip_gradients(grads, 2.5)
    assert norm == pytest.approx(5.0)
    assert scale == pytest.approx(0.5)
    clipped_norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    assert clipped_norm == pytest.approx(2.5)
    assert np.allclose(grads["a"], [1.5, 0.0]) and np.allclose(grads["b"], [2.0])


def test_clip_gradients_exact_threshold_is_not_rescaled():
    grads = {"g": np.array([3.0, 4.0])}
    norm, scale = clip_gradients(grads, 5.0)
    assert norm == pytest.approx(5.0) and scale == 1.0
    assert np.array_equal(grads["g"], [3.0, 4.0])


def test_clip_gradients_zero_gradients_and_invalid_threshold():
    grads = {"g": np.zeros(3)}
    norm, scale = clip_gradients(grads, 1.0)
    assert norm == 0.0 and scale == 1.0
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="max_norm"):
            clip_gradients(grads, bad)


# --------------------------------------------------------------------------- #
# Adam
# --------------------------------------------------------------------------- #
def test_init_adam_allocates_zero_moments_with_parameter_shapes():
    params = {"w": np.ones((2, 3)), "b": np.zeros(3)}
    state = init_adam(params)
    assert state["t"] == 0
    for name, param in params.items():
        assert state["m"][name].shape == param.shape and np.all(state["m"][name] == 0)
        assert state["v"][name].shape == param.shape and np.all(state["v"][name] == 0)


def test_adam_update_matches_the_manual_formula_for_two_steps():
    p = {"w": np.array([1.0, -2.0])}
    grads1 = {"w": np.array([0.5, -1.0])}
    grads2 = {"w": np.array([-0.25, 2.0])}
    state = init_adam(p)
    lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8

    p_ref = p["w"].copy()
    m = np.zeros(2)
    v = np.zeros(2)
    for t, g in enumerate((grads1["w"], grads2["w"]), start=1):
        adam_update(p, {"w": g}, state, lr=lr, beta1=b1, beta2=b2, eps=eps)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        p_ref -= lr * m_hat / (np.sqrt(v_hat) + eps)
        assert np.allclose(p["w"], p_ref, atol=1e-15), f"step {t}"
    assert state["t"] == 2
    assert np.allclose(state["m"]["w"], m)
    assert np.allclose(state["v"]["w"], v)


def test_adam_first_step_with_zero_gradient_changes_nothing():
    p = {"w": np.array([1.0, 2.0])}
    state = init_adam(p)
    adam_update(p, {"w": np.zeros(2)}, state, lr=0.1)
    assert np.array_equal(p["w"], [1.0, 2.0])
    assert state["t"] == 1
    assert np.all(state["m"]["w"] == 0) and np.all(state["v"]["w"] == 0)


def test_adam_update_is_in_place_and_direction_is_minus_gradient():
    p = {"w": np.array([0.0, 0.0])}
    state = init_adam(p)
    before = p["w"]
    adam_update(p, {"w": np.array([1.0, -1.0])}, state, lr=0.1)
    assert p["w"] is before
    assert p["w"][0] < 0 < p["w"][1]


def test_adam_update_validation():
    p = {"w": np.ones(2)}
    g = {"w": np.ones(2)}
    with pytest.raises(ValueError, match="lr"):
        adam_update(p, g, init_adam(p), lr=0.0)
    with pytest.raises(ValueError, match="beta"):
        adam_update(p, g, init_adam(p), lr=0.1, beta1=1.0)
    with pytest.raises(ValueError, match="beta"):
        adam_update(p, g, init_adam(p), lr=0.1, beta2=1.0)
    with pytest.raises(ValueError, match="eps"):
        adam_update(p, g, init_adam(p), lr=0.1, eps=0.0)
    with pytest.raises(ValueError, match="different keys"):
        adam_update(p, {"x": np.ones(2)}, init_adam(p), lr=0.1)
    with pytest.raises(ValueError, match="shape"):
        adam_update(p, {"w": np.ones(3)}, init_adam(p), lr=0.1)


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def periodic_dataset():
    rows = [[ord(ch) - 97 for ch in s] for s in ("abcabcabcabcabcabcabc", "bcabcabcabcabcabcabca", "cabcabcabcabcabcabcab")]
    xs, ys = [], []
    for row in rows:
        for start in range(len(row) - 6):
            xs.append(row[start:start + 6])
            ys.append(row[start + 1:start + 7])
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)


def _fresh_model(seed: int = 0) -> TinyTransformer:
    return TinyTransformer(
        vocab_size=3, d_model=8, n_heads=2, n_layers=1, d_ff=16,
        max_seq_len=6, seed=seed,
    )


def test_training_learns_the_periodic_task_and_beats_the_untrained_loss(periodic_dataset):
    X, Y = periodic_dataset
    model = _fresh_model()
    before = model.evaluate(X, Y)
    history = train_transformer(
        model, X, Y, epochs=45, batch_size=16, lr=0.02,
        clip_norm=5.0, seed=0, val=(X, Y),
    )
    after = model.evaluate(X, Y)
    assert len(history) == 45
    assert history[0]["train_loss"] > history[-1]["train_loss"]
    assert after["loss"] < 0.05
    assert after["token_accuracy"] > 0.95
    assert after["loss"] < before["loss"]
    assert after["perplexity"] == pytest.approx(np.exp(after["loss"]))
    assert history[-1]["val_loss"] == pytest.approx(after["loss"], abs=1e-12)
    assert history[-1]["val_token_accuracy"] == pytest.approx(after["token_accuracy"], abs=1e-12)


def test_training_history_records_epoch_metrics(periodic_dataset):
    X, Y = periodic_dataset
    history = train_transformer(_fresh_model(), X, Y, epochs=3, batch_size=8, lr=0.01, seed=0)
    assert [h["epoch"] for h in history] == [1, 2, 3]
    for record in history:
        assert set(record) == {"epoch", "train_loss", "train_accuracy", "grad_norm"}
        assert np.isfinite(record["train_loss"]) and record["train_loss"] > 0
        assert 0.0 <= record["train_accuracy"] <= 1.0
        assert record["grad_norm"] >= 0.0
    with_val = train_transformer(_fresh_model(), X, Y, epochs=2, batch_size=8, lr=0.01, seed=0, val=(X, Y))
    for record in with_val:
        assert {"val_loss", "val_perplexity", "val_token_accuracy"} <= set(record)


def test_training_is_deterministic_for_a_seed(periodic_dataset):
    X, Y = periodic_dataset
    model_a, model_b = _fresh_model(), _fresh_model()
    hist_a = train_transformer(model_a, X, Y, epochs=5, batch_size=7, lr=0.01, seed=11)
    hist_b = train_transformer(model_b, X, Y, epochs=5, batch_size=7, lr=0.01, seed=11)
    assert hist_a == hist_b
    for name in model_a.params:
        assert np.array_equal(model_a.params[name], model_b.params[name]), name


def test_training_uses_the_seed_for_shuffling_not_just_initialisation(periodic_dataset):
    X, Y = periodic_dataset
    model_a, model_b = _fresh_model(), _fresh_model()
    hist_a = train_transformer(model_a, X, Y, epochs=2, batch_size=7, lr=0.01, seed=0)
    hist_b = train_transformer(model_b, X, Y, epochs=2, batch_size=7, lr=0.01, seed=1)
    assert hist_a[0]["train_loss"] == pytest.approx(hist_b[0]["train_loss"])  # full pass, order-independent loss
    assert hist_a[1] != hist_b[1], "different shuffles should produce different updates"


def test_training_does_not_touch_the_global_numpy_rng(periodic_dataset):
    X, Y = periodic_dataset
    np.random.seed(123)
    expected = np.random.random(3)
    np.random.seed(123)
    train_transformer(_fresh_model(), X, Y, epochs=1, batch_size=8, lr=0.01, seed=0)
    assert np.array_equal(np.random.random(3), expected)


def test_training_with_gradient_clipping_stays_finite(periodic_dataset):
    X, Y = periodic_dataset
    model = _fresh_model()
    train_transformer(model, X, Y, epochs=3, batch_size=8, lr=0.05, clip_norm=0.01, seed=0)
    assert all(np.all(np.isfinite(p)) for p in model.params.values())


def test_batch_size_larger_than_the_dataset_is_one_step_per_epoch(periodic_dataset):
    X, Y = periodic_dataset
    model = _fresh_model()
    history = train_transformer(model, X, Y, epochs=4, batch_size=10_000, lr=0.01, seed=0)
    assert len(history) == 4
    assert history[0]["train_loss"] > 0


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"X": np.zeros((2, 3), dtype=int), "Y": np.zeros((2, 2), dtype=int)}, "same shape"),
        ({"X": np.zeros(3, dtype=int), "Y": np.zeros(3, dtype=int)}, "2-D"),
        ({"X": np.empty((0, 3), dtype=int), "Y": np.empty((0, 3), dtype=int)}, "empty"),
        ({"X": np.zeros((2, 3), dtype=int), "Y": np.zeros((2, 3), dtype=int), "epochs": 0}, "epochs"),
        ({"X": np.zeros((2, 3), dtype=int), "Y": np.zeros((2, 3), dtype=int), "epochs": 1.5}, "epochs"),
        ({"X": np.zeros((2, 3), dtype=int), "Y": np.zeros((2, 3), dtype=int), "epochs": True}, "epochs"),
        ({"X": np.zeros((2, 3), dtype=int), "Y": np.zeros((2, 3), dtype=int), "batch_size": 0}, "batch_size"),
        ({"X": np.zeros((2, 3), dtype=int), "Y": np.zeros((2, 3), dtype=int), "batch_size": 1.5}, "batch_size"),
        ({"X": np.zeros((2, 3), dtype=int), "Y": np.zeros((2, 3), dtype=int), "lr": 0.0}, "lr"),
        ({"X": np.zeros((2, 3), dtype=int), "Y": np.zeros((2, 3), dtype=int), "clip_norm": 0.0}, "clip_norm"),
    ],
)
def test_training_argument_validation(kwargs, match):
    args = {"epochs": 1, "batch_size": 2, "lr": 0.01, "seed": 0}
    args.update(kwargs)
    model = _fresh_model()
    with pytest.raises(ValueError, match=match):
        train_transformer(model, args.pop("X"), args.pop("Y"), **args)

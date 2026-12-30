"""LayerNorm, GELU feed-forward network and the pre-norm Transformer block."""

from __future__ import annotations

import math

import numpy as np
import pytest

from attn_lab.attention import causal_mask
from attn_lab.layers import (
    FeedForward,
    LayerNorm,
    TransformerBlock,
    gelu,
    gelu_backward,
)


# --------------------------------------------------------------------------- #
# GELU
# --------------------------------------------------------------------------- #
def test_gelu_matches_reference_values_and_limits():
    assert gelu(0.0) == 0.0
    x = np.array([-5.0, -1.0, -0.5, 0.0, 0.5, 1.0, 5.0])
    expected = 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
    assert np.allclose(gelu(x), expected)
    assert gelu(8.0) == pytest.approx(8.0)
    assert abs(gelu(-8.0)) < 1e-12
    # GELU is not monotonic: it dips slightly below zero for negative inputs.
    assert gelu(-1.0) < 0.0
    assert gelu_backward(0.0, 1.0) == pytest.approx(0.5)


def test_gelu_backward_matches_finite_differences(numeric_grad, rng):
    x = rng.normal(size=(2, 4))
    dout = rng.normal(size=x.shape)
    analytic = gelu_backward(x, dout)

    def loss():
        return np.sum(gelu(x) * dout)

    for idx in [(0, 0), (0, 3), (1, 1), (1, 2)]:
        assert numeric_grad(loss, x, idx) == pytest.approx(analytic[idx], abs=1e-7)


# --------------------------------------------------------------------------- #
# LayerNorm
# --------------------------------------------------------------------------- #
def test_layernorm_normalises_each_token_independently(rng):
    x = rng.normal(loc=5.0, scale=3.0, size=(2, 3, 4))
    ln = LayerNorm(4)
    out, cache = ln.forward(x)
    assert out.shape == x.shape
    assert np.allclose(out.mean(axis=-1), 0.0, atol=1e-10)
    # Variance after normalisation is var/(var+eps), very close to 1 for unit-ish data.
    assert np.allclose(out.var(axis=-1), 1.0, atol=1e-4)
    assert np.allclose(cache["xhat"] * np.sqrt(x.var(axis=-1, keepdims=True) + ln.eps) + x.mean(-1, keepdims=True), x)


def test_layernorm_is_per_position_not_across_batch(rng):
    x = rng.normal(size=(2, 3, 4))
    ln = LayerNorm(4)
    out, _ = ln.forward(x)
    # Changing another batch element must not change this token's normalisation.
    x2 = x.copy()
    x2[1] = 100.0
    out2, _ = ln.forward(x2)
    assert np.allclose(out[0], out2[0])


def test_layernorm_has_learnable_scale_and_shift(rng):
    ln = LayerNorm(4)
    x = rng.normal(size=(3, 4))
    xhat, _ = ln.forward(x)
    ln.gamma[...] = np.array([1.0, 2.0, 0.5, 3.0])
    ln.beta[...] = np.array([0.0, -1.0, 2.0, 0.25])
    out, _ = ln.forward(x)
    assert np.allclose(out, xhat * ln.gamma + ln.beta)


def test_layernorm_gamma_one_beta_zero_is_identity_parameters(rng):
    ln = LayerNorm(6)
    assert np.array_equal(ln.gamma, np.ones(6))
    assert np.array_equal(ln.beta, np.zeros(6))
    assert set(ln.params) == {"gamma", "beta"}


def test_layernorm_backward_matches_finite_differences(rng, numeric_grad):
    x = rng.normal(size=(2, 3, 4))
    ln = LayerNorm(4)
    ln.gamma[...] = np.array([1.2, 0.8, 1.5, 0.5])
    ln.beta[...] = np.array([0.1, -0.2, 0.3, 0.0])
    dout = rng.normal(size=x.shape)
    out, cache = ln.forward(x)
    dx, grads = ln.backward(dout, cache)

    def loss():
        return np.sum(ln.forward(x)[0] * dout)

    for idx in [(0, 0, 0), (0, 2, 3), (1, 1, 2)]:
        assert numeric_grad(loss, x, idx) == pytest.approx(dx[idx], abs=1e-7)
    for name in ("gamma", "beta"):
        for j in range(4):
            assert numeric_grad(loss, ln.params[name], (j,)) == pytest.approx(grads[name][j], abs=1e-7)


def test_layernorm_validation(rng):
    with pytest.raises(ValueError):
        LayerNorm(0)
    with pytest.raises(ValueError):
        LayerNorm(4, eps=0.0)
    ln = LayerNorm(4)
    with pytest.raises(ValueError, match="expected"):
        ln.forward(np.ones((2, 3)))
    with pytest.raises(ValueError, match="expected"):
        ln.forward(np.ones((4,)))
    out, cache = ln.forward(rng.normal(size=(2, 3, 4)))
    with pytest.raises(ValueError, match="dout shape"):
        ln.backward(np.ones((2, 3, 2)), cache)


# --------------------------------------------------------------------------- #
# FeedForward
# --------------------------------------------------------------------------- #
def test_feedforward_shapes_parameters_and_count():
    ffn = FeedForward(8, 16, seed=0)
    assert ffn.W1.shape == (8, 16) and ffn.b1.shape == (16,)
    assert ffn.W2.shape == (16, 8) and ffn.b2.shape == (8,)
    assert ffn.params.keys() == {"W1", "b1", "W2", "b2"}
    assert ffn.params["W1"].size + ffn.params["b1"].size + ffn.params["W2"].size + ffn.params["b2"].size == 8 * 16 + 16 + 16 * 8 + 8
    x = np.ones((2, 3, 8))
    out, _ = ffn.forward(x)
    assert out.shape == (2, 3, 8)


def test_feedforward_applies_same_mlp_at_every_position(rng):
    ffn = FeedForward(4, 6, seed=0)
    x = rng.normal(size=(2, 3, 4))
    out, _ = ffn.forward(x)
    manual = gelu(x @ ffn.W1 + ffn.b1) @ ffn.W2 + ffn.b2
    assert np.allclose(out, manual)
    # Position 0 of batch 1 changes only when that position's input changes.
    x2 = x.copy()
    x2[1, 0] += 1.0
    out2, _ = ffn.forward(x2)
    assert np.allclose(out[0], out2[0])
    assert np.allclose(out[1, 1:], out2[1, 1:])


def test_feedforward_backward_matches_finite_differences(rng, numeric_grad):
    ffn = FeedForward(4, 6, seed=1)
    x = rng.normal(size=(2, 3, 4))
    dout = rng.normal(size=(2, 3, 4))
    out, cache = ffn.forward(x)
    dx, grads = ffn.backward(dout, cache)

    def loss():
        return np.sum(ffn.forward(x)[0] * dout)

    for name, param in ffn.params.items():
        for _ in range(2):
            idx = tuple(int(i) for i in rng.integers(0, param.shape))
            assert numeric_grad(loss, param, idx) == pytest.approx(grads[name][idx], abs=1e-6), name
    for idx in [(0, 0, 0), (1, 2, 3)]:
        assert numeric_grad(loss, x, idx) == pytest.approx(dx[idx], abs=1e-6)


def test_feedforward_validation():
    with pytest.raises(ValueError):
        FeedForward(0, 4)
    with pytest.raises(ValueError):
        FeedForward(4, 0)
    ffn = FeedForward(4, 6, seed=0)
    with pytest.raises(ValueError, match="expected"):
        ffn.forward(np.ones((2, 3)))
    x = np.ones((1, 2, 4))
    out, cache = ffn.forward(x)
    with pytest.raises(ValueError, match="dout shape"):
        ffn.backward(np.ones((1, 2, 3)), cache)


# --------------------------------------------------------------------------- #
# TransformerBlock
# --------------------------------------------------------------------------- #
def test_block_parameter_inventory_and_count():
    block = TransformerBlock(8, 2, 16, seed=0)
    keys = set(block.params)
    for name in ("ln1.gamma", "ln1.beta", "ln2.gamma", "ln2.beta"):
        assert name in keys
    for name in MultiHead_expected("attn"):
        assert name in keys
    for name in ("ffn.W1", "ffn.b1", "ffn.W2", "ffn.b2"):
        assert name in keys
    D, F = 8, 16
    expected = 4 * D * D + 4 * D + 2 * D + 2 * D + 2 * D * F + F + D
    assert block.param_count == expected
    assert block.param_count == sum(p.size for p in block.params.values())


def MultiHead_expected(prefix: str) -> list[str]:
    return [f"{prefix}.{name}" for name in ("Wq", "bq", "Wk", "bk", "Wv", "bv", "Wo", "bo")]


def test_block_two_residual_paths_are_identity_when_branches_are_zeroed(rng):
    block = TransformerBlock(4, 2, 8, seed=0)
    for name in ("Wq", "bq", "Wk", "bk", "Wv", "bv", "Wo", "bo"):
        getattr(block.attn, name)[...] = 0.0
    block.ffn.W1[...] = 0.0
    block.ffn.b1[...] = 0.0
    block.ffn.W2[...] = 0.0
    block.ffn.b2[...] = 0.0
    x = rng.normal(size=(2, 3, 4))
    out, cache = block.forward(x, mask=causal_mask(3))
    assert np.allclose(out, x)
    assert np.allclose(cache["h"], x)
    assert np.allclose(cache["ffn"]["hidden"], 0.0)


def test_block_includes_attention_branch_when_only_ffn_is_zeroed(rng):
    block = TransformerBlock(4, 2, 8, seed=0)
    block.ffn.W1[...] = 0.0
    block.ffn.b1[...] = 0.0
    block.ffn.W2[...] = 0.0
    block.ffn.b2[...] = 0.0
    x = rng.normal(size=(2, 3, 4))
    out, cache = block.forward(x, mask=causal_mask(3))
    assert not np.allclose(out, x)
    assert np.allclose(out, cache["h"])
    assert np.allclose(out, x + block.attn.forward(block.ln1.forward(x)[0], mask=causal_mask(3))[0])


def test_block_is_causal_when_given_the_causal_mask(rng):
    block = TransformerBlock(4, 2, 8, seed=0)
    x = rng.normal(size=(2, 3, 4))
    x2 = x.copy()
    x2[:, 1:, 0] += 10.0
    out1, _ = block.forward(x, mask=causal_mask(3))
    out2, _ = block.forward(x2, mask=causal_mask(3))
    assert np.allclose(out1[:, 0], out2[:, 0]), "the first position sees only itself"
    assert not np.allclose(out1[:, 1], out2[:, 1])
    assert not np.allclose(out1[:, 2], out2[:, 2])


def test_block_without_mask_is_bidirectional(rng):
    block = TransformerBlock(4, 2, 8, seed=0)
    x = rng.normal(size=(2, 3, 4))
    x2 = x.copy()
    x2[:, 2, 0] += 10.0
    out1, _ = block.forward(x)
    out2, _ = block.forward(x2)
    assert not np.allclose(out1[:, 0], out2[:, 0]), "position 0 can now read future position 2"


def test_block_forward_validation():
    block = TransformerBlock(4, 2, 8, seed=0)
    with pytest.raises(ValueError, match="batch, time"):
        block.forward(np.ones((2, 4)))
    with pytest.raises(ValueError, match="batch, time"):
        block.forward(np.ones((2, 3, 5)))


def test_block_backward_matches_finite_differences_for_every_parameter(rng, numeric_grad):
    block = TransformerBlock(4, 2, 6, seed=2)
    x = rng.normal(size=(1, 3, 4))
    dout = rng.normal(size=x.shape)
    mask = causal_mask(3)
    out, cache = block.forward(x, mask=mask)
    dx, grads = block.backward(dout, cache)

    def loss():
        return np.sum(block.forward(x, mask=mask)[0] * dout)

    assert set(grads) == set(block.params)
    for name, param in block.params.items():
        assert grads[name].shape == param.shape
        idx = tuple(int(i) for i in rng.integers(0, param.shape))
        assert numeric_grad(loss, param, idx) == pytest.approx(grads[name][idx], abs=1e-6), name
    for idx in [(0, 0, 0), (0, 2, 3)]:
        assert numeric_grad(loss, x, idx) == pytest.approx(dx[idx], abs=1e-6)


def test_block_backward_without_mask_matches_finite_differences(rng, numeric_grad):
    block = TransformerBlock(4, 2, 6, seed=3)
    x = rng.normal(size=(1, 3, 4))
    dout = rng.normal(size=x.shape)
    out, cache = block.forward(x)
    _, grads = block.backward(dout, cache)

    def loss():
        return np.sum(block.forward(x)[0] * dout)

    for name in ("attn.Wq", "attn.Wv", "ffn.W1", "ln2.beta"):
        param = block.params[name]
        idx = tuple(int(i) for i in rng.integers(0, param.shape))
        assert numeric_grad(loss, param, idx) == pytest.approx(grads[name][idx], abs=1e-6), name


def test_block_backward_rejects_wrong_shape(rng):
    block = TransformerBlock(4, 2, 8, seed=0)
    x = rng.normal(size=(1, 2, 4))
    _, cache = block.forward(x)
    with pytest.raises(ValueError, match="dout shape"):
        block.backward(np.ones((1, 2, 5)), cache)

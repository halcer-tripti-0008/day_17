"""Multi-head attention: head reshaping, masking and full parameter gradients."""

from __future__ import annotations

import numpy as np
import pytest

from attn_lab.attention import MultiHeadAttention, causal_mask, softmax


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "d_model,n_heads",
    [(0, 1), (4, 0), (7, 2), (8, 3), (-4, 2)],
)
def test_invalid_head_configuration_is_rejected(d_model, n_heads):
    with pytest.raises(ValueError):
        MultiHeadAttention(d_model, n_heads)


def test_parameter_shapes_and_count():
    mha = MultiHeadAttention(12, 3, seed=0)
    assert mha.d_head == 4
    assert mha.param_count == 4 * 12 * 12 + 4 * 12
    assert mha.param_count == sum(p.size for p in mha.params.values())
    expected_shapes = {
        "Wq": (12, 12), "bq": (12,), "Wk": (12, 12), "bk": (12,),
        "Wv": (12, 12), "bv": (12,), "Wo": (12, 12), "bo": (12,),
    }
    assert {k: v.shape for k, v in mha.params.items()} == expected_shapes
    assert set(mha.params) == set(MultiHeadAttention.PARAM_NAMES)


def test_same_seed_gives_same_initial_weights():
    a = MultiHeadAttention(8, 2, seed=3)
    b = MultiHeadAttention(8, 2, seed=3)
    c = MultiHeadAttention(8, 2, seed=4)
    for name in a.PARAM_NAMES:
        assert np.array_equal(a.params[name], b.params[name])
    assert not np.array_equal(a.Wq, c.Wq)


# --------------------------------------------------------------------------- #
# Forward
# --------------------------------------------------------------------------- #
@pytest.fixture
def mha_data(rng):
    X = rng.normal(size=(2, 4, 8))
    mha = MultiHeadAttention(8, 2, rng=rng)
    dO = rng.normal(size=X.shape)
    return X, mha, dO


def test_forward_shapes_and_cache(mha_data):
    X, mha, _ = mha_data
    out, cache = mha.forward(X, mask=causal_mask(4))
    assert out.shape == (2, 4, 8)
    assert cache["Q"].shape == cache["K"].shape == cache["V"].shape == (2, 4, 8)
    assert cache["Qh"].shape == cache["Kh"].shape == cache["Vh"].shape == (2, 2, 4, 4)
    assert cache["ctx_h"].shape == (2, 2, 4, 4)
    assert cache["concat"].shape == (2, 4, 8)
    assert cache["attn"].weights.shape == (2, 2, 4, 4)
    assert np.allclose(cache["attn"].weights.sum(axis=-1), 1.0)
    assert np.allclose(out, cache["concat"] @ mha.Wo + mha.bo)


def test_split_and_merge_heads_round_trip(mha_data):
    X, mha, _ = mha_data
    Q = X @ mha.Wq + mha.bq
    heads = mha._split_heads(Q)
    assert heads.shape == (2, 2, 4, 4)
    assert np.array_equal(mha._merge_heads(heads), Q)
    # Head h of the split is exactly columns [h*d_head:(h+1)*d_head] of Q.
    for h in range(2):
        assert np.array_equal(heads[:, h], Q[:, :, h * 4:(h + 1) * 4])


def test_manual_per_head_computation_matches_forward(mha_data):
    X, mha, _ = mha_data
    out, cache = mha.forward(X, mask=causal_mask(4))
    Q = X @ mha.Wq + mha.bq
    K = X @ mha.Wk + mha.bk
    V = X @ mha.Wv + mha.bv

    contexts = []
    for h in range(2):
        qh = Q.reshape(2, 4, 2, 4)[:, :, h, :]
        kh = K.reshape(2, 4, 2, 4)[:, :, h, :]
        vh = V.reshape(2, 4, 2, 4)[:, :, h, :]
        scores = qh @ kh.swapaxes(-1, -2) / np.sqrt(4)
        scores = np.where(causal_mask(4), scores, -np.inf)
        weights = softmax(scores)
        contexts.append(weights @ vh)
    concat = np.concatenate(contexts, axis=-1)
    expected = concat @ mha.Wo + mha.bo
    assert np.allclose(out, expected)
    assert np.allclose(cache["concat"], concat)


def test_heads_are_independent_subspaces(mha_data):
    X, mha, _ = mha_data
    _, cache = mha.forward(X)
    # Different heads use different slices of K, hence generally different weights.
    assert not np.allclose(cache["attn"].weights[:, 0], cache["attn"].weights[:, 1])
    # Every head's context equals its weights times its own value slice.
    for h in range(2):
        assert np.allclose(cache["ctx_h"][:, h], cache["attn"].weights[:, h] @ cache["Vh"][:, h])


def test_causal_mask_blocks_future_within_every_head(mha_data):
    X, mha, _ = mha_data
    _, cache = mha.forward(X, mask=causal_mask(4))
    weights = cache["attn"].weights
    for h in range(2):
        for i in range(4):
            assert np.all(weights[:, h, i, i + 1:] == 0.0)


def test_causal_mha_output_at_t_does_not_depend_on_future_inputs(mha_data):
    X, mha, _ = mha_data
    X2 = X.copy()
    X2[:, 2:] = np.random.default_rng(99).normal(size=(2, 2, 8)) * 10.0
    out1, _ = mha.forward(X, mask=causal_mask(4))
    out2, _ = mha.forward(X2, mask=causal_mask(4))
    assert np.allclose(out1[:, :2], out2[:, :2])
    assert not np.allclose(out1[:, 2:], out2[:, 2:])


def test_bidirectional_mha_output_at_t_depends_on_future_inputs(mha_data):
    X, mha, _ = mha_data
    X2 = X.copy()
    X2[:, 3] += 5.0
    out1, _ = mha.forward(X)
    out2, _ = mha.forward(X2)
    assert not np.allclose(out1[:, :3], out2[:, :3])


def test_zero_value_projection_gives_only_output_bias(mha_data):
    X, mha, _ = mha_data
    mha.Wv[...] = 0.0
    mha.bv[...] = 0.0
    mha.bo[...] = np.arange(8, dtype=float)
    out, cache = mha.forward(X, mask=causal_mask(4))
    assert np.all(cache["ctx_h"] == 0.0)
    assert np.allclose(out, np.broadcast_to(mha.bo, out.shape))


def test_forward_validation(mha_data):
    X, mha, _ = mha_data
    with pytest.raises(ValueError, match="batch, time, d_model"):
        mha.forward(X[0])
    with pytest.raises(ValueError, match="d_model"):
        mha.forward(np.ones((1, 2, 7)))
    with pytest.raises(ValueError, match="sequence length"):
        mha.forward(np.ones((1, 0, 8)))
    bad = X.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        mha.forward(bad)
    with pytest.raises(ValueError, match="at least one key"):
        mha.forward(X, mask=np.zeros((4, 4), dtype=bool))


# --------------------------------------------------------------------------- #
# Backward
# --------------------------------------------------------------------------- #
def test_backward_matches_finite_differences_for_every_parameter(mha_data, numeric_grad, rng):
    X, mha, dO = mha_data
    mask = causal_mask(4)
    out, cache = mha.forward(X, mask=mask)
    dX, grads = mha.backward(dO, cache)

    def loss():
        return np.sum(mha.forward(X, mask=mask)[0] * dO)

    assert set(grads) == set(mha.params)
    assert dX.shape == X.shape

    for name, param in mha.params.items():
        assert grads[name].shape == param.shape
        for _ in range(2):
            idx = tuple(int(i) for i in rng.integers(0, param.shape))
            assert numeric_grad(loss, param, idx) == pytest.approx(grads[name][idx], abs=1e-6), name

    for _ in range(4):
        idx = tuple(int(i) for i in rng.integers(0, X.shape))
        assert numeric_grad(loss, X, idx) == pytest.approx(dX[idx], abs=1e-6)


def test_backward_gradient_on_bidirectional_mask(mha_data, numeric_grad, rng):
    X, mha, dO = mha_data
    out, cache = mha.forward(X)  # no mask: every pair is visible
    _, grads = mha.backward(dO, cache)

    def loss():
        return np.sum(mha.forward(X)[0] * dO)

    for name in ("Wq", "Wk", "Wv", "Wo"):
        param = mha.params[name]
        idx = tuple(int(i) for i in rng.integers(0, param.shape))
        assert numeric_grad(loss, param, idx) == pytest.approx(grads[name][idx], abs=1e-6), name


def test_backward_output_projection_only_contributes_to_values_and_bias(mha_data):
    X, mha, dO = mha_data
    # Zero Q/K projections so only values feed the output.
    mha.Wq[...] = 0.0
    mha.Wk[...] = 0.0
    out, cache = mha.forward(X)
    dX, grads = mha.backward(dO, cache)
    # With zero query/key projections, Q is constant, so changing Wq affects
    # nothing (dQ is zero) and its gradient must be exactly zero.
    assert np.allclose(grads["Wq"], 0.0)
    assert np.allclose(grads["bq"], 0.0)
    assert np.allclose(grads["Wk"], 0.0)
    assert np.allclose(grads["bk"], 0.0)
    assert not np.allclose(grads["Wv"], 0.0)
    assert not np.allclose(dX, 0.0)


def test_backward_rejects_wrong_upstream_shape(mha_data):
    X, mha, dO = mha_data
    _, cache = mha.forward(X)
    with pytest.raises(ValueError, match="dout shape"):
        mha.backward(dO[:, :, :4], cache)


def test_backward_zero_upstream_gives_zero_grads(mha_data):
    X, mha, _ = mha_data
    out, cache = mha.forward(X)
    dX, grads = mha.backward(np.zeros_like(out), cache)
    assert np.all(dX == 0.0)
    for name, grad in grads.items():
        assert np.all(grad == 0.0), name

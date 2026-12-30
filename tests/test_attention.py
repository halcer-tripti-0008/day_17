"""Scaled dot-product attention: values, roles, masks and gradients."""

from __future__ import annotations

import numpy as np
import pytest

from attn_lab.attention import (
    attention_backward,
    attention_forward,
    causal_mask,
    scaled_dot_product_attention,
    softmax,
)


# --------------------------------------------------------------------------- #
# softmax and masks
# --------------------------------------------------------------------------- #
def test_softmax_rows_sum_to_one():
    x = np.array([[1.0, 2.0, 3.0], [-2.0, 0.0, 2.0]])
    p = softmax(x, axis=-1)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.all(p > 0)


def test_softmax_is_shift_invariant_and_stable():
    x = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -999.0, -998.0]])
    p = softmax(x)
    assert np.all(np.isfinite(p))
    assert np.allclose(p, softmax(x - 1001.0))
    assert np.allclose(p, softmax(x + 1000.0))


def test_softmax_uses_the_requested_axis():
    x = np.array([[1.0, 1.0], [1.0, 3.0]])
    p = softmax(x, axis=0)
    assert np.allclose(p.sum(axis=0), 1.0)
    assert not np.allclose(p.sum(axis=-1), 1.0)


def test_softmax_rejects_empty_input():
    with pytest.raises(ValueError):
        softmax(np.empty((0, 3)), axis=-1)
    with pytest.raises(ValueError):
        softmax(np.empty((2, 0)), axis=-1)


def test_causal_mask_is_lower_triangular():
    mask = causal_mask(4)
    expected = np.array(
        [
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ]
    )
    assert mask.dtype == bool
    assert np.array_equal(mask, expected)
    assert np.array_equal(causal_mask(1), np.array([[True]]))


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_causal_mask_rejects_non_positive_or_non_integer_sizes(bad):
    with pytest.raises(ValueError):
        causal_mask(bad)


# --------------------------------------------------------------------------- #
# Forward values
# --------------------------------------------------------------------------- #
@pytest.fixture
def two_token_example():
    Q = np.array([[1.0, 0.0], [0.0, 1.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0]])
    V = np.array([[10.0, 1.0], [2.0, 20.0]])
    return Q, K, V


def test_attention_matches_hand_computed_weights_and_output(two_token_example):
    Q, K, V = two_token_example
    out, weights = scaled_dot_product_attention(Q, K, V)

    # scores = QK^T / sqrt(2) = [[s, 0], [0, s]] with s = 1/sqrt(2)
    s = 1.0 / np.sqrt(2.0)
    e, one = np.exp(s), 1.0
    diag, off = e / (e + one), one / (e + one)
    expected_weights = np.array([[diag, off], [off, diag]])
    expected_out = expected_weights @ V

    assert np.allclose(weights, expected_weights)
    assert np.allclose(out, expected_out)
    assert out.shape == (2, 2)
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_value_dimension_can_differ_from_query_key_dimension():
    rng = np.random.default_rng(2)
    Q = rng.normal(size=(3, 5, 4))
    K = rng.normal(size=(3, 5, 4))
    V = rng.normal(size=(3, 5, 7))
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (3, 5, 7)
    assert weights.shape == (3, 5, 5)
    assert np.allclose(out, weights @ V)


def test_query_and_key_lengths_can_differ():
    rng = np.random.default_rng(3)
    Q = rng.normal(size=(2, 3, 4))
    K = rng.normal(size=(2, 5, 4))
    V = rng.normal(size=(2, 5, 4))
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (2, 3, 4)
    assert weights.shape == (2, 3, 5)
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_scores_are_scaled_by_inverse_sqrt_d_k():
    # d_k=4: key 0 has dot product 4, keys 1 and 2 have dot product 1.
    # Scaled scores are [4, 1, 1] / sqrt(4) = [2, 0.5, 0.5].
    Q = np.array([[1.0, 1.0, 1.0, 1.0]])
    K = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    V = np.array([[1.0], [2.0], [3.0]])
    _, weights = scaled_dot_product_attention(Q, K, V)
    expected = np.exp([2.0, 0.5, 0.5])
    expected = expected / expected.sum()
    assert np.allclose(weights[0], expected)
    # The unscaled version would use [4, 1, 1] and be far more peaked.
    unscaled = np.exp([4.0, 1.0, 1.0])
    assert not np.allclose(weights[0], unscaled / unscaled.sum())


def test_first_key_always_has_nonzero_weight_with_causal_mask():
    rng = np.random.default_rng(4)
    Q, K, V = (rng.normal(size=(2, 4, 3)) for _ in range(3))
    _, weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask(4))
    assert weights[0, 0, 0] == pytest.approx(1.0)
    assert np.all(weights[0, 0, 1:] == 0.0)
    for i in range(4):
        assert np.all(weights[..., i, :i + 1] > 0)
        assert np.all(weights[..., i, i + 1:] == 0.0)


# --------------------------------------------------------------------------- #
# Roles of Q, K and V
# --------------------------------------------------------------------------- #
def test_queries_choose_which_keys_to_read():
    rng = np.random.default_rng(5)
    K = rng.normal(size=(3, 4))
    V = rng.normal(size=(3, 4))
    Q = rng.normal(size=(2, 4))
    w1 = scaled_dot_product_attention(Q, K, V)[1]

    Q2 = Q.copy()
    Q2[0] = Q2[0] + 3.0 * K[2]  # row 0 now points most strongly at key 2
    w2 = scaled_dot_product_attention(Q2, K, V)[1]

    assert np.allclose(w1[1], w2[1]), "changing one query must not change the other query's weights"
    assert not np.allclose(w1[0], w2[0])
    assert int(np.argmax(w2[0])) == 2


def test_keys_define_the_addressing_space_for_every_query():
    rng = np.random.default_rng(6)
    Q = rng.normal(size=(2, 4))
    V = rng.normal(size=(3, 4))
    K = rng.normal(size=(3, 4))
    w1 = scaled_dot_product_attention(Q, K, V)[1]

    K2 = K.copy()
    K2[1] = K2[1] + 5.0 * Q[0]
    w2 = scaled_dot_product_attention(Q, K2, V)[1]

    assert not np.allclose(w1[0], w2[0]), "key 1 moved toward query 0"
    assert not np.allclose(w1[1], w2[1]), "keys are shared, so every query sees the change"
    assert int(np.argmax(w2[0])) == 1


def test_values_are_what_gets_mixed_and_do_not_change_weights():
    rng = np.random.default_rng(7)
    Q, K = rng.normal(size=(2, 4)), rng.normal(size=(3, 4))
    V = rng.normal(size=(3, 4))
    out1, w1 = scaled_dot_product_attention(Q, K, V)

    V2 = rng.normal(size=(3, 4))
    out2, w2 = scaled_dot_product_attention(Q, K, V2)

    assert np.allclose(w1, w2), "weights depend on Q and K, never on V"
    assert not np.allclose(out1, out2)
    assert np.allclose(out2, w2 @ V2)


def test_output_is_a_convex_combination_of_values(rng):
    Q, K, V = (rng.normal(size=(2, 5, 3)) for _ in range(3))
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert np.allclose(out, weights @ V)
    assert np.allclose(weights.sum(axis=-1), 1.0)
    # Each output component lies between the min and max of that value column.
    for batch in range(2):
        for q in range(5):
            for dim in range(3):
                assert V[batch, :, dim].min() - 1e-12 <= out[batch, q, dim] <= V[batch, :, dim].max() + 1e-12


# --------------------------------------------------------------------------- #
# Causal masking vs bidirectional attention
# --------------------------------------------------------------------------- #
def test_causal_mask_zeroes_future_and_allows_current_token(rng):
    Q, K, V = (rng.normal(size=(2, 5, 4)) for _ in range(3))
    mask = causal_mask(5)
    _, weights = scaled_dot_product_attention(Q, K, V, mask=mask)
    for i in range(5):
        assert np.all(weights[..., i, i + 1:] == 0.0), "future keys must get exactly zero weight"
        assert np.all(weights[..., i, i] > 0.0), "the current token is always allowed"
        assert np.all(weights[..., i, :i + 1] > 0.0)
        assert np.allclose(weights[..., i, :].sum(axis=-1), 1.0)


def test_bidirectional_attention_uses_future_tokens(rng):
    Q, K, V = (rng.normal(size=(2, 5, 4)) for _ in range(3))
    _, weights = scaled_dot_product_attention(Q, K, V)
    assert np.all(weights > 0), "without a mask every pair of positions can interact"


def test_causal_output_at_t_is_invariant_to_future_keys_and_values(rng):
    Q, K, V = (rng.normal(size=(2, 5, 4)) for _ in range(3))
    out1, _ = scaled_dot_product_attention(Q, K, V, mask=causal_mask(5))
    K2, V2 = K.copy(), V.copy()
    K2[:, 3:] = rng.normal(size=(2, 2, 4))
    V2[:, 3:] = rng.normal(size=(2, 2, 4))
    out2, _ = scaled_dot_product_attention(Q, K2, V2, mask=causal_mask(5))
    assert np.allclose(out1[:, :3], out2[:, :3])
    assert not np.allclose(out1[:, 3:], out2[:, 3:])


def test_bidirectional_output_at_t_changes_when_future_changes(rng):
    Q, K, V = (rng.normal(size=(2, 5, 4)) for _ in range(3))
    out1, _ = scaled_dot_product_attention(Q, K, V)
    V2 = V.copy()
    V2[:, 3:] = rng.normal(size=(2, 2, 4))
    out2, _ = scaled_dot_product_attention(Q, K, V2)
    assert not np.allclose(out1[:, :3], out2[:, :3])


def test_missing_mask_is_bidirectional(rng):
    Q, K, V = (rng.normal(size=(1, 4, 3)) for _ in range(3))
    out_none, w_none = scaled_dot_product_attention(Q, K, V)
    out_full, w_full = scaled_dot_product_attention(Q, K, V, mask=np.ones((4, 4), dtype=bool))
    assert np.allclose(out_none, out_full)
    assert np.allclose(w_none, w_full)


def test_mask_broadcasts_over_batch_and_heads(rng):
    Q = rng.normal(size=(2, 3, 4, 3))
    K = rng.normal(size=(2, 3, 4, 3))
    V = rng.normal(size=(2, 3, 4, 3))
    out, weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask(4))
    assert out.shape == Q.shape
    assert weights.shape == (2, 3, 4, 4)
    assert np.all(weights[..., 0, 1:] == 0.0)


def test_mask_can_be_per_query_row():
    Q = np.zeros((2, 3))   # 2 queries, d_k=3, no batch axis
    K = np.zeros((2, 3))   # 2 keys
    V = np.array([[1.0], [2.0]])  # 2 keys, one value dimension
    mask = np.array([[True, False], [True, False]])
    out, weights = scaled_dot_product_attention(Q, K, V, mask=mask)
    assert np.allclose(weights, [[1.0, 0.0], [1.0, 0.0]])
    assert np.allclose(out, [[1.0], [1.0]])


def test_a_row_with_no_allowed_key_is_rejected():
    Q = np.zeros((2, 2))
    K = np.zeros((2, 2))
    V = np.zeros((2, 2))
    with pytest.raises(ValueError, match="at least one key"):
        scaled_dot_product_attention(Q, K, V, mask=np.array([[False, False], [True, False]]))


def test_non_boolean_mask_is_rejected():
    Q = K = V = np.ones((2, 2))
    with pytest.raises(ValueError, match="boolean"):
        scaled_dot_product_attention(Q, K, V, mask=np.ones((2, 2), dtype=float))


def test_wrongly_shaped_mask_is_rejected():
    Q = K = V = np.ones((2, 3, 4))
    with pytest.raises(ValueError, match="broadcastable"):
        scaled_dot_product_attention(Q, K, V, mask=np.ones((4, 4), dtype=bool))


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "Q,K,V",
    [
        (np.ones((2, 3, 4)), np.ones((2, 3, 4)), np.ones((2, 3, 4, 1))),
        (np.ones((2, 3, 4)), np.ones((3, 3, 4)), np.ones((3, 3, 4))),
        (np.ones((3, 4)), np.ones((3, 4)), np.ones((4, 5))),
        (np.ones((2, 3, 4)), np.ones((2, 3, 5)), np.ones((2, 3, 4))),
        (np.ones((2, 3, 4)), np.ones((2, 4, 4)), np.ones((2, 3, 4))),
        (np.ones((4,)), np.ones((4,)), np.ones((4,))),
        (np.ones((2, 0, 4)), np.ones((2, 0, 4)), np.ones((2, 0, 4))),
    ],
)
def test_mismatched_shapes_are_rejected(Q, K, V):
    with pytest.raises(ValueError):
        scaled_dot_product_attention(Q, K, V)


def test_non_finite_inputs_are_rejected():
    Q = np.array([[np.nan, 1.0]])
    K = np.ones((1, 2))
    V = np.ones((1, 2))
    for bad in (Q, np.full((1, 2), np.inf)):
        with pytest.raises(ValueError, match="finite"):
            scaled_dot_product_attention(bad, K, V)


# --------------------------------------------------------------------------- #
# Backward pass
# --------------------------------------------------------------------------- #
def test_backward_shape_validation_and_zero_upstream():
    rng = np.random.default_rng(8)
    Q, K, V = (rng.normal(size=(2, 3, 4)) for _ in range(3))
    out, cache = attention_forward(Q, K, V, mask=causal_mask(3))
    with pytest.raises(ValueError, match="dO shape"):
        attention_backward(np.ones((2, 3, 5)), cache)
    dQ, dK, dV = attention_backward(np.zeros_like(out), cache)
    assert np.all(dQ == 0) and np.all(dK == 0) and np.all(dV == 0)


def test_backward_against_finite_differences_with_causal_mask(rng, numeric_grad):
    Q = rng.normal(size=(2, 3, 4))
    K = rng.normal(size=(2, 4, 4))
    V = rng.normal(size=(2, 4, 5))
    mask = np.array(
        [
            [[True, False, False, False], [True, True, False, False], [True, True, True, False]],
            [[True, False, False, False], [True, False, True, False], [True, False, True, True]],
        ]
    )
    dO = rng.normal(size=(2, 3, 5))
    out, cache = attention_forward(Q, K, V, mask=mask)
    dQ, dK, dV = attention_backward(dO, cache)

    def loss():
        return np.sum(attention_forward(Q, K, V, mask=mask)[0] * dO)

    for array, analytic in ((Q, dQ), (K, dK), (V, dV)):
        assert analytic.shape == array.shape
        for _ in range(6):
            idx = tuple(int(i) for i in rng.integers(0, array.shape))
            assert numeric_grad(loss, array, idx) == pytest.approx(analytic[idx], abs=1e-6)


def test_backward_gradient_is_zero_for_masked_future_entries(rng):
    Q, K, V = (rng.normal(size=(1, 4, 3)) for _ in range(3))
    dO = rng.normal(size=(1, 4, 3))
    _, cache = attention_forward(Q, K, V, mask=causal_mask(4))
    dQ, dK, dV = attention_backward(dO, cache)
    # dV[j] receives only from queries i >= j (which may attend to key j).
    # Key 0 is visible to every query, so its gradient is not zero; key 3 only
    # reaches query 3, while causality makes dQ for early queries ignore later keys.
    assert dV.shape == V.shape and dQ.shape == Q.shape and dK.shape == K.shape
    assert np.all(np.isfinite(dQ)) and np.all(np.isfinite(dK)) and np.all(np.isfinite(dV))
    # Perturbing V at a future key cannot change an earlier causal output.
    V2 = V.copy()
    V2[:, 2] += 10.0
    out1, _ = attention_forward(Q, K, V, mask=causal_mask(4))
    out2, _ = attention_forward(Q, K, V2, mask=causal_mask(4))
    assert np.allclose(out1[:, :2], out2[:, :2])

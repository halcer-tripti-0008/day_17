# Task A — Shape walkthrough and a traced attention example

Notation: `B` = batch, `T` = query sequence length, `S` = key/value sequence
length, `D` = `d_model`, `H` = number of heads, `d_head = D / H`. In
self-attention `T = S`; the implementation also accepts `T != S` (useful for
cross-attention and for tests).

## 1. What Q, K and V are

For each token position, the same input vector `x_t` is projected three ways by
learned matrices:

| Tensor | Formula | Role |
| --- | --- | --- |
| Query `Q` | `Q = X W_q + b_q` | What this position is looking for. Each query row decides how much of every key to read. |
| Key `K` | `K = X W_k + b_k` | The address/index each position exposes. Dot product `q_i · k_j` scores how relevant key `j` is to query `i`. |
| Value `V` | `V = X W_v + b_v` | The content that is actually mixed. `V` never affects the attention weights; it is what the weights average. |

All three come from the **same** input sequence in self-attention and have the
same projection shape `(D, D)`; they differ only in their learned weights and
therefore in the role they play. In multi-head attention the projected vectors
are split into `H` independent subspaces of size `d_head`.

## 2. Scaled dot-product attention, step by step

For one head:

```
scores  S_ij = (q_i · k_j) / sqrt(d_k)          shape (..., T, S)
mask            allow[i, j] in {True, False}     True = may attend
weights P     = softmax(masked scores, axis=-1) shape (..., T, S)
output  O     = P V                              shape (..., T, d_v)
```

Why divide by `sqrt(d_k)`? If the entries of `q` and `k` are roughly
independent with unit variance, their dot product has variance about `d_k`.
Without scaling, larger `d_k` pushes scores into a regime where softmax is
almost one-hot, gradients through the weights become tiny, and a few tokens
dominate. Dividing by `sqrt(d_k)` keeps the score variance roughly constant as
width changes.

Why softmax? It turns arbitrary real scores into non-negative weights that sum
to one per query row, so the output is a convex combination of value vectors.
A boolean mask is applied by setting disallowed scores to `-inf`; `exp(-inf)`
is exactly zero.

## 3. Measured shapes from `shape_walkthrough()`

The experiment calls the real `MultiHeadAttention` with `B=2, T=4, D=8, H=2`
(`d_head=4`) and records the shapes from the forward cache:

| Tensor | Shape | Comment |
| --- | --- | --- |
| `X` | `(2, 4, 8)` | batch × time × model width |
| `Wq`, `Wk`, `Wv`, `Wo` | `(8, 8)` | each projection, plus a `(8,)` bias |
| `Q`, `K`, `V` projected | `(2, 4, 8)` | same shape as `X` |
| `Qh`, `Kh`, `Vh` per head | `(2, 2, 4, 4)` | batch × heads × time × d_head |
| raw scores / weights per head | `(2, 2, 4, 4)` | batch × heads × queries × keys |
| context per head | `(2, 2, 4, 4)` | weights `(T,T)` times values `(T,d_head)` |
| concatenated heads | `(2, 4, 8)` | transpose back and merge `H × d_head = D` |
| output | `(2, 4, 8)` | `concat @ Wo + bo`, same shape as `X` |

The mask is `(T, T)` and broadcasts over batch and head axes:

```
T=4 causal allow-mask          weights for a causal head (zeros above diagonal)
[[1 0 0 0]                     [[p00  0    0    0  ]
 [1 1 0 0]                      [p10 p11   0    0  ]
 [1 1 1 0]                      [p20 p21  p22   0  ]
 [1 1 1 1]]                     [p30 p31  p32  p33]]
```

`shape_walkthrough()` verifies all of these in code:
`qkv_share_projection_shape`, `scores_are_queries_by_keys`,
`concat_matches_d_model`, `output_matches_input`, `causal_future_is_zero`,
`weights_sum_to_one` — all `True` in `results/metrics.json`.

## 4. A tiny trace you can check by hand

Three tokens, `d_k = 2`, so `scale = 1/sqrt(2) ≈ 0.7071`:

```
Q = [[1, 0],      K = [[1, 0],      V = [[1, 0],
     [0, 1],           [0, 1],           [0, 1],
     [1, 1]]           [1, 1]]           [2, 2]]
```

`QK^T = [[1,0,1],[0,1,1],[1,1,2]]`; after scaling by `1/sqrt(2)`:

```
scaled scores                   causal allow-mask
[[0.7071, 0.0000, 0.7071],      [[True,  False, False],
 [0.0000, 0.7071, 0.7071],       [True,  True,  False],
 [0.7071, 0.7071, 1.4142]]       [True,  True,  True ]]
```

Softmax over all keys (bidirectional attention):

```
weights_bidirectional                 output_bidirectional = weights @ V
[[0.4011, 0.1978, 0.4011],            [[1.2033, 1.0000],
 [0.1978, 0.4011, 0.4011],             [1.0000, 1.2033],
 [0.2483, 0.2483, 0.5035]]             [1.2552, 1.2552]]
```

Softmax after applying the lower-triangular causal mask:

```
weights_causal                        output_causal = weights @ V
[[1.0000, 0.0000, 0.0000],            [[1.0000, 0.0000],   # exactly V[0]
 [0.3302, 0.6698, 0.0000],             [0.3302, 0.6698],   # only keys 0 and 1
 [0.2483, 0.2483, 0.5035]]             [1.2552, 1.2552]]   # all keys allowed
```

Rows `0` and `1` of the causal weights have exact zeros in future columns. The
last row is identical in both modes because, at the last position, the entire
sequence is already in the past. In `results/metrics.json` these arrays are
stored in full precision under `attention_trace`; the printed transcript is in
`results/run.log`.

## 5. Multi-head attention and the full model

Multi-head attention repeats the above in `H` coordinate subspaces, then
concatenates:

```
Q_h = split(X Wq + bq)  -> (B, H, T, d_head)
head_h = softmax(mask(Q_h K_h^T / sqrt(d_head))) V_h
concat = merge(heads)   -> (B, T, D)
MHA(X) = concat Wo + bo -> (B, T, D)
```

Heads let different subspaces learn different addressing patterns (for example
one attending to the previous token and another to a matching content token)
without increasing `D`. The output projection `Wo` mixes their results back
into the residual stream.

The trained demo in this repository is a decoder-only stack:

| Hyper-parameter | Value |
| --- | --- |
| vocabulary | 19 characters from the 8 training documents only |
| `B`, `T` | 32 windows per batch, context/window length 24 |
| `d_model` / `n_heads` / `d_head` | 32 / 4 / 8 |
| `n_layers` / `d_ff` | 2 / 64 |
| output head | tied to `tok_emb`; logits = `h_ln @ tok_emb.T + b_out` |
| parameters | **18,547** |

Per layer, one token's path through the stack is:

```
tokens (B,T) --tok_emb[X]--> (B,T,32) + pos_emb[:T] (T,32)
   -> block 0 -> block 1 -> ln_f -> logits (B,T,19)
```

Token embeddings turn each integer id into a `(32,)` vector. Positional
embeddings add a learned `(24, 32)` table so that the same token at different
positions gets a different input vector — without position information,
self-attention is permutation-equivariant and would treat "the dog bit the
man" like any reordering of those tokens. Logits at position `t` are trained to
predict the next token `Y[:, t]` (for example `logits[:, t]` reads context
`X[:, :t+1]` and is compared with `Y[:, t]`). The measured validation shapes
are `(81, 24)` inputs and `(81, 24)` targets; for every loss term,
`probs = softmax(logits)` has shape `(B, T, 19)` and the mean CE loss is a
scalar.

Parameter count check:

```
tok_emb + pos_emb + 2 * block + ln_f + b_out
= 19*32 + 24*32 + 2*(4*32*32 + 4*32 + 4*32 + (32*64 + 64 + 64*32 + 32)) + 2*32 + 19
= 608 + 768 + 2*8544 + 64 + 19 = 18,547
```

(`W_out` is absent because input/output embeddings are tied; the output head
reuses `tok_emb` and adds only `b_out`.)

## 6. Backward pass: the shapes are symmetric

For one attention head, with upstream `dO` of shape `(..., T, d_v)`:

```
dP     = dO @ V^T                         (..., T, S)
dV     = P^T @ dO                         (..., S, d_v)
dS     = P * (dP - sum(dP * P, axis=-1))  (..., T, S)   # softmax Jacobian-vector product
dQ     = (dS * scale) @ K                 (..., T, d_k)
dK     = (dS * scale)^T @ Q               (..., S, d_k)
```

Masked entries have `P = 0`, so their `dS` is exactly zero; gradients cannot
flow through a masked future pair. `tests/test_attention.py`,
`test_multihead.py`, `test_layers.py` and `test_model.py` check every backward
formula against central finite differences (`eps=1e-5` or `1e-6`).

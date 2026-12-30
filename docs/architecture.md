# Task B — Transformer block diagram and architecture choices

## 1. Why attention helps

A recurrent layer compresses the entire past into one fixed-size hidden state
and updates it one step at a time. Two consequences follow:

1. **Information bottleneck.** Early tokens have to survive many overwrite
   operations to influence a much later output; gradients over long spans are
   still hard even with LSTM/GRU gates.
2. **Sequential depth.** Position `t` cannot be computed until position `t-1`
   is finished, so training over a sequence of length `T` needs `T` dependent
   steps.

Self-attention lets every position form a direct, content-based link to every
allowed position in one layer. The path length between any two tokens is `O(1)`
in a full attention layer, all query-key pairs for a training sequence are
computed with matrix multiplications in parallel, and the weights are
context-dependent for every query. The cost is that the score matrix has
`T × T` entries per head and grows quadratically with sequence length (see
`docs/limitations.md`).

## 2. One pre-norm Transformer block

The implementation (`src/attn_lab/layers.py`) uses the GPT-style **pre-norm**
arrangement:

```
                           x  (B, T, D)
                           │
              ┌────────────┴──────────────────────────────┐
              │                                           │
              ▼                                           │
      ┌───────────────┐                                   │
      │   LayerNorm   │  per token, learned gamma/beta    │
      └───────┬───────┘                                   │
              ▼                                           │
      ┌───────────────────────────┐                       │
      │ Multi-Head Self-Attention │                       │
      │                           │                       │
      │  Q=XWq+bq  K=XWk+bk       │                       │
      │  V=XWv+bv    (B,T,D)      │                       │
      │      │                    │                       │
      │      ▼                    │                       │
      │  split into H heads       │                       │
      │  (B,H,T,d_head)           │                       │
      │      │                    │                       │
      │      ▼                    │                       │
      │  scores = Q Kᵀ / √d_head  │  (B,H,T,T)            │
      │      │                    │                       │
      │      ▼                    │                       │
      │  mask: set future to -∞   │  causal: j > i        │
      │      │                    │                       │
      │      ▼                    │                       │
      │  softmax(last axis)       │  row sums = 1         │
      │      │                    │                       │
      │      ▼                    │                       │
      │  context = weights · V    │  (B,H,T,d_head)       │
      │      │                    │                       │
      │      ▼                    │                       │
      │  concat heads -> (B,T,D)  │                       │
      │  output = concat·Wo + bo  │                       │
      └───────┬───────────────────┘                       │
              │  attention branch m                     │
              ▼                                         │
              +◄────────────────────────────────────────┘   h = x + m   (residual 1)
              │
              ├──────────────────────────────┐
              ▼                              │
      ┌───────────────┐                      │
      │   LayerNorm   │                      │
      └───────┬───────┘                      │
              ▼                              │
      ┌───────────────────────────┐          │
      │ Feed-Forward (position-   │          │
      │ wise, same MLP per token) │          │
      │  Linear D -> d_ff         │          │
      │  GELU                     │          │
      │  Linear d_ff -> D         │          │
      └───────┬───────────────────┘          │
              │  ffn branch f               │
              ▼                              │
              +◄─────────────────────────────┘   y = h + f   (residual 2)
              │
              ▼
         y  (B, T, D)
```

Why each piece exists:

* **LayerNorm before each branch (pre-norm).** Normalising each token's `D`
  features stabilises forward activations and backward gradients. Pre-norm
  keeps an identity residual path from the block input to its output, which is
  easier to optimise for deep stacks than post-norm (`LayerNorm(x + branch)`)
  in the original encoder/decoder design. Our gradient checks and training
  results are for this pre-norm variant.
* **Residual connections (`x + branch`).** The branch only has to learn a
  correction to the current representation; gradients have a direct additive
  path to earlier layers. Zeroing both branches leaves `y = x`, which is tested.
* **Multi-head attention.** Different heads operate on different `d_head`
  slices, so the model can learn several addressing patterns at once.
* **Position-wise GELU feed-forward network.** Attention mixes information
  *across* positions; the MLP mixes the `D` features *within* each position
  independently. It is where most of the block's parameters live
  (`2·D·d_ff + d_ff + D`).
* **Positional embeddings.** Attention itself is permutation-equivariant:
  shuffling tokens permutes outputs while leaving the weighted combinations
  unchanged. Adding a learned position vector `pos_emb[t]` to each token
  embedding breaks that symmetry so order matters.

## 3. The full decoder-only model

```
token ids X (B,T)
   │
   ├── tok_emb[X]  (V,D) ── lookup ─┐
   │                                + ──► (B,T,D)  = input to stack
   └── pos_emb[:T] (Tmax,D) ────────┘
                                         │
                       ┌─────────────────┴─────────────────┐
                       │  Block 0: LN → MHA → + → LN → FFN → + │
                       │  Block 1: LN → MHA → + → LN → FFN → + │
                       └─────────────────┬─────────────────┘
                                         ▼
                                   LayerNorm (ln_f)
                                         │
                                         ▼
                          logits = h_ln @ tok_embᵀ + b_out
                                         │
                                         ▼
                             (B, T, V)  next-token logits
```

Tying the output matrix to `tok_emb` means the same `(V, D)` matrix is used to
look up input tokens and to score output tokens. It saves `V·D` parameters and
is common in language models; `tie_weights=False` adds a separate `W_out`.

Training uses teacher forcing: the input window is `X[:, 0..T-1]`, the target
is `Y[:, t] = next token after X[:, t]`, and cross-entropy is averaged over all
valid positions. Each logit at position `t` sees only `X[:, :t+1]` because
every attention layer uses the causal allow-mask `mask[i,j] = (j <= i)`.

## 4. Causal masking versus bidirectional attention

| Aspect | Causal (masked) self-attention | Bidirectional self-attention |
| --- | --- | --- |
| Allow rule | query `i` reads keys `j <= i` only | query `i` reads every key `j` |
| Score matrix after masking | strictly upper triangle is `-∞` before softmax, exactly `0` after | no zeros (unless a token is padded/masked for another reason) |
| Information at position `t` | prefix `x_0..x_t` | whole sequence, including future tokens |
| Typical use | decoder-only generation, next-token LM | encoder representations: classification, NER, retrieval, masked-token prediction |
| Streaming next-token prediction | valid and necessary | **leaks the answer** if the target is the next token |
| Parallel training | yes, all positions in parallel | yes, all positions in parallel |
| Parallel inference/generation | no for a plain causal forward pass: each new token depends on the previous one (KV caching reduces recomputation, not step count) | not a generator in this form |

The difference is not merely cosmetic. In `docs/limitations.md` and
`results/metrics.json → masking_audit`, an otherwise identical Transformer
trained to predict the next token of random sequences scores **0.163**
(causal; chance is **0.167**) versus **0.893** (bidirectional) on held-out
data, a gap of **0.730**. The bidirectional model is reading input position
`t+1`, which is exactly the label. This is why an encoder-only model should not
be used for left-to-right generation without changing its attention mask.

`src/attn_lab/attention.py` uses a boolean **allow-mask** (`True` = allowed).
`causal_mask(T)` returns the lower-triangular matrix. `mask=None` means
bidirectional attention.

## 5. Matching architecture families to tasks

| Architecture | Attention pattern | Representative pretrained models | Fits these tasks | Why |
| --- | --- | --- | --- | --- |
| **Encoder-only** | bidirectional self-attention in every layer | BERT, RoBERTa, DeBERTa, DistilBERT | sentiment/text classification, NER/token tagging, masked-token filling, retrieval embeddings | the complete input is available before any label; every position benefits from both left and right context |
| **Decoder-only** | causal self-attention in every layer | GPT-2, GPT-3, LLaMA, Mistral | next-token generation, chat completion, code completion, few-shot prompting | generation is left-to-right; position `t` must not see the token it is asked to predict |
| **Encoder-decoder** | bidirectional encoder self-attention + causal decoder self-attention + cross-attention from decoder to encoder | T5, BART, mBART, Whisper | machine translation, summarisation, speech-to-text, seq2seq conversion | the source is fully known and can be encoded bidirectionally; the target is produced causally while conditioning on the source |

The registry and task matching are computed in
`src/attn_lab/experiments.py` (`ARCHITECTURES`, `TASK_TO_ARCHITECTURE`,
`match_architecture`) and tested in `tests/test_experiments.py`. The pretrained
model inspected for Task C, DistilBERT SST-2, is an encoder-only model: all six
layers use bidirectional attention, and the classification head reads the
final `[CLS]` representation — appropriate because the whole review is present
before the sentiment label is produced.

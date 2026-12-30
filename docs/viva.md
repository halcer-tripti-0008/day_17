# Technical viva — answers without notes

## 1. What are queries, keys and values?

Each token vector `x_t` is projected three ways: `q_t = x_t W_q + b_q`,
`k_t = x_t W_k + b_k`, `v_t = x_t W_v + b_v`.

* The **query** is what position `t` is looking for.
* Each **key** is an address/description exposed by a position; `q_i · k_j`
  measures how relevant key `j` is to query `i`.
* Each **value** is the content carried by a position. It does not influence
  the weights; once the softmax weights `P` are known, the output is
  `P @ V`, a weighted average of value vectors.

In self-attention Q, K and V all come from the same sequence through different
learned matrices. In multi-head attention they are split into `H` subspaces of
size `d_head = d_model / H`; each head computes its own weighted average and
the results are concatenated and mixed by `Wo`.

## 2. Why scale attention scores?

The score is divided by `sqrt(d_k)` before softmax. If query and key entries
are roughly independent with variance 1, their dot product over `d_k`
dimensions has variance around `d_k`, so its standard deviation grows as
`sqrt(d_k)`. Large scores make softmax saturate near one-hot: the largest
score gets almost all weight, other weights become tiny, and gradients through
softmax shrink. Scaling keeps the score variance roughly O(1) as head width
changes, giving softer weights and healthier gradients. In the trace with
`d_k = 4`, scores `[4, 1, 1]` become `[2, 0.5, 0.5]`, producing much less
peaked weights than the unscaled version.

## 3. What is causal masking?

Causal masking prevents a query at position `i` from attending to any key at a
later position `j > i`. In the implementation `causal_mask(T)` is a boolean
lower-triangular allow-mask (`True` for `j <= i`); disallowed scores are set to
`-∞` before softmax, so their weights are exactly zero. Position `i` therefore
depends only on tokens `0..i`. This is required for left-to-right language
modelling: the prediction at position `t` must be made without seeing the
target token `t+1` (or any later token). With no mask, attention is
bidirectional and every position can read every other position; that is right
for an encoder looking at a complete input, but it leaks the future in a
next-token task.

Measured example: on random next-token sequences, a causal Transformer scores
0.163 validation accuracy (chance 0.167), while the same architecture without
the mask scores 0.893 because it reads the answer at position `t+1`.

## 4. Why do Transformers need positional information?

Self-attention is permutation-equivariant. For a fixed set of projected
vectors, changing the order of tokens only permutes the rows of Q, K and V; the
score rule `q_i · k_j` treats positions as an unordered set. It does not know
that "dog" came before "bit" rather than after it. A feed-forward network
applied per position also has no ordering signal. Adding a positional encoding
to each token embedding — here a learned `pos_emb[t]` vector, and the
pretrained DistilBERT checkpoint likewise exposes a learned `(512, 768)`
position-embedding table (`sinusoidal_pos_embds=False`) — makes representations
position-aware
so that order and relative placement can influence attention scores and
predictions. Our `TinyTransformer` reserves a `(max_seq_len, d_model)` table;
shorter sequences use `pos_emb[:T]`, and longer inputs are rejected rather than
silently extrapolating.

## 5. Why can attention cost grow quickly with sequence length?

For sequence length `T` and width `D`, scores form a `T × T` matrix per head.
Two matrix products (`QK^T` and `P V`) cost about `2·T²·D` multiply-adds across
heads in one layer, and storing the weights costs `H·T²` entries (the backward
pass also needs them). Doubling `T` quadruples score entries and attention
FLOPs, while a minimal recurrent layer with `T` state updates grows about
linearly (`T·D²` matrix-vector products) and stores O(`T·D`) states. For
`D=64`, attention is already 4× the recurrent MAC estimate at `T=128` and 64×
at `T=2048` (table in `docs/limitations.md`); at `T=8` the simple attention
count is smaller because per-token projections/FFN dominate there. Attention's
big advantage in training is that all `T` queries are computed in parallel,
whereas the recurrence needs `T` sequential steps. During autoregressive
generation a decoder-only model still generates one token at a time; KV caching
avoids recomputing past keys/values but does not remove the quadratic
attention cost for very long contexts.

## 6. Why use a separate response model instead of returning the input model?

`TicketIn` describes what a client is allowed to send: title, description,
priority, assignee. `TicketOut` describes what the server returns: it adds
server-managed `id`, `status = "open"` and `created_at`, and it omits stored
`internal_notes`. If `POST /tickets` returned `TicketIn`, the client would not
get the server-managed identity/state it needs, and returning the stored record
directly would leak internal fields. If one model were used for both input and
output, clients could try to set `id`, `status` or internal fields and the
schema would not express which fields are server-controlled. With
`response_model=TicketOut`, FastAPI validates and filters the handler's return
value: extra dict keys such as `internal_notes` are dropped, while
`TicketIn` uses `extra="forbid"` so a client sending `status` gets a 422
instead of silently changing server state. The schemas also evolve
independently: an internal field can be added or renamed without expanding the
public response contract.

## 7. FastAPI follow-ups

**What does FastAPI return for a bad request body and why?** It never calls the
handler. Pydantic validates the JSON against `TicketIn` and FastAPI returns
422 with a `detail` list. For a blank description the item is
`{"type": "value_error", "loc": ["body", "description"], "msg": "Value error,
must not be empty or whitespace", "input": "   "}`. `loc` names the offending
part (`body`, field), `type`/`msg` say why, and `input` echoes the rejected
value. An invalid priority is an `enum` error listing `Low`, `Medium`, `High`;
a missing field is `missing`; an attempt to send `status` is `extra_forbidden`.
A successful create returns 201 plus a `Location: /tickets/{id}` header.

**Why are there both `Field(min_length=1)` and a custom validator?**
`Field` constraints document JSON Schema bounds and enforce type/length;
whitespace-only strings pass a naive `min_length=1`, so a before-validator
strips and rejects blank descriptions with a clear message. `ConfigDict` uses
`extra="forbid"` on input, `str_strip_whitespace=True` for normalisation, and
the validators normalise an all-whitespace assignee to `None`.

**Why use `response_model` on list and GET routes too?** Stored dictionaries
contain `internal_notes`. `response_model=list[TicketOut]` and
`response_model=TicketOut` apply the same filtering on every read route, so
there is one public output contract rather than hoping each handler remembers
which keys to remove.

**What is the difference between 422 and 404 here?** 404 means the request was
well-formed but `/tickets/9999` does not exist. 422 means validation failed
before any lookup — for example `/tickets/abc` cannot be parsed as an integer
path parameter, or a body has an invalid priority.

## 8. Design and result prompts you should be able to explain

* **Why tie input and output embeddings?** It saves `V·D` parameters and gives
  the output layer a sensible starting geometry; `tie_weights=False` is tested
  separately. Our 18,547-parameter model would have 19×32 = 608 more parameters
  untied.
* **Why pre-norm rather than post-norm?** The residual path stays an identity,
  which trains more stably in deep stacks; our tests verify that zeroing both
  branches makes the block exactly the identity. This is a design choice, not
  a claim that post-norm is never useful.
* **Why split by document, not by window?** Adjacent windows overlap by
  `block_size - 1` characters; a random row split puts near-duplicates on both
  sides. The group-aware split gives 0 shared documents (334 train windows, 81
  validation windows from disjoint documents).
* **Why is the reported validation perplexity 2.70 rather than near 1?** The
  model trains for only 30 epochs on a tiny synthetic corpus: train loss 0.561
  / acc 0.820, validation loss 0.994 / acc 0.733. It learned substantial
  structure (uniform perplexity is 19.0) but not perfectly; train accuracy
  higher than validation accuracy is ordinary memorisation on a small corpus,
  not evidence of general language ability.
* **Why can validation accuracy of 0.162 be "correct"?** On random next-token
  sequences, the best possible held-out accuracy is chance = 1/6 ≈ 0.167. The
  causal model's 0.162 is where an honest model should be; the bidirectional
  0.893 is leakage, not skill.
* **What does the pretrained run show, and what is its limitation?**
  DistilBERT SST-2 (66,955,010 parameters, 6 bidirectional layers) classifies
  four unambiguous sentiment sentences correctly with 0.91–0.9999 confidence.
  It also labels the neutral fact "The package arrived on Tuesday." POSITIVE
  with 0.983 confidence, because SST-2 is a two-way task with no neutral
  label. High confidence is not a guarantee of correctness or neutrality.

# Day 17 — Transformers & Attention

A hands-on attention and Transformer lab: scaled dot-product attention and
multi-head attention from scratch with full backward passes in NumPy, a tiny
causal decoder-only Transformer trained on a toy corpus, a controlled
causal-vs-bidirectional leakage audit, a real pretrained DistilBERT inference
record, and the Day 17 FastAPI track (`POST /tickets` with Pydantic
`TicketIn`/`TicketOut` schemas).

The aim is understanding, not benchmark performance. Every headline number
below is produced by code in this repository and saved under `results/`.

---

## 1. What was built

| Task | Deliverable |
| --- | --- |
| **Task A — Shape walkthrough** | `src/attn_lab/attention.py`, `src/attn_lab/experiments.py::shape_walkthrough`, `docs/shapes.md`: tensor shapes for Q/K/V, scores, weights, per-head context, concatenation and output, plus a 3-token hand-checkable attention trace. |
| **Task B — Architecture diagram** | `docs/architecture.md`: labelled ASCII diagram of a pre-norm Transformer block, the full decoder-only model, causal vs bidirectional table, and architecture-to-task matching. Implemented in `src/attn_lab/layers.py` and `model.py`. |
| **Task C — Pretrained inference** | `scripts/run_pretrained.py` ran real DistilBERT SST-2 sentiment classification; `results/pretrained.json`, `results/pretrained.log` and `docs/pretrained.md` record model/tokenizer configuration, tokens, ids, masks and predictions. |
| **Task D — Trade-offs** | `docs/limitations.md`: recurrence vs attention on context, compute, sequence length, memory and parallelism; measured causal-vs-bidirectional leak audit; cautious interpretation of samples and pretrained results. |
| **FastAPI track (3/16)** | `src/attn_lab/api.py`: `POST /tickets` with `TicketIn` (priority enum, non-empty description, `Field` bounds) and `TicketOut` response model; list/get routes; `/model-info` and `/generate`. Notes in `docs/fastapi.md`. |
| **Tiny causal Transformer** | `src/attn_lab/model.py`, `generate.py`, `train.py`, `data.py`: token/positional embeddings, 2 pre-norm blocks, causal masks, tied output head, hand-derived backward pass, Adam, seeded decoding, document-level split. |
| **Tests and artifacts** | `tests/` — **366 tests, all passing**; `results/metrics.json`, `results/model_transformer.npz`, `results/run.log`, `results/pytest.log`, `results/api_smoke.log`, `results/pretrained.json`, `results/pretrained.log`. |
| **Viva and report** | `docs/viva.md` (technical viva answers, separate response model question, follow-ups), `docs/daily_report.md`. |

---

## 2. Headline results

### 2.1 Tiny causal Transformer (seed 0, CPU float64 NumPy, ~9 s)

Corpus: 10 short original documents; 8 train / 2 validation documents.
Character vocabulary built from the **training documents only**: 19 tokens.
Window/context length 24; 334 train windows and 81 validation windows with
**0 shared train/validation documents**. Model: 2 layers, `d_model=32`,
4 heads (`d_head=8`), `d_ff=64`, tied input/output embeddings, **18,547
parameters**. Training: 30 epochs, batch 32, Adam `lr=0.01`, global-norm
clipping 5.0, mean next-token cross-entropy over every position.

| Metric | Train | Validation | Uniform baseline |
| --- | ---: | ---: | ---: |
| Loss | 0.561 | 0.994 | 2.944 (`ln 19`) |
| Perplexity `exp(loss)` | 1.753 | **2.702** | 19.000 |
| Token accuracy | 0.820 | **0.733** | 0.053 (`1/19`) |

The model learned structure in the toy corpus (validation perplexity 2.70 vs
19.0 uniform) but did not learn general language. Train accuracy above
validation accuracy is ordinary memorisation on a tiny synthetic distribution;
see §8 and `docs/limitations.md`.

### 2.2 Causal masking vs bidirectional attention — measured leak

Identical 10,134-parameter Transformers (2 layers, `d_model=24`, 4 heads,
`d_ff=48`, seed 0, 45 epochs) trained on random next-token sequences
(vocabulary 6, length 8, 384 train / 192 validation). `Y[:, t]` is literally
`X[:, t+1]`. The only difference between the models is `causal=True` vs
`causal=False`:

| Model on random next-token prediction | Train token acc | Val token acc | Val loss |
| --- | ---: | ---: | ---: |
| Chance (uniform over 6) | 0.167 | **0.167** | 1.792 |
| Causal Transformer | 0.453 | **0.163** | 2.182 |
| Bidirectional Transformer | 0.938 | **0.893** | 0.354 |

The gap is **0.730**. The causal model is at chance on held-out data; the
bidirectional model's 0.893 is **leakage, not skill**: at query position `t` it
attends to input position `t+1`, which is the answer. That is why a causal mask
is required for next-token prediction and why an encoder-only model should not
be used for streaming generation without changing its information flow. The
audit is controlled and synthetic; it demonstrates the mechanism, not a
universal leakage magnitude for real text.

### 2.3 Pretrained DistilBERT inference (Task C)

`distilbert-base-uncased-finetuned-sst-2-english`, Hub revision
`714eb0fa89d2f80546fda750413ed43d93601a13`, **66,955,010 parameters**, 6
encoder layers, 12 attention heads, hidden size 768, FFN 3072, vocabulary
30,522, max positions 512, **bidirectional** encoder attention. Tokenizer:
uncased WordPiece (`BertTokenizer`, `is_fast=True`), max length 512, special
ids `[PAD]=0`, `[UNK]=100`, `[CLS]=101`, `[SEP]=102`, `[MASK]=103`.

| Input | Predicted | Score |
| --- | --- | ---: |
| I love this product, it works perfectly. | POSITIVE | 0.999878 |
| This was a terrible experience and I want a refund. | NEGATIVE | 0.999047 |
| The hotel room was spotless and the staff were very helpful. | POSITIVE | 0.999011 |
| I would not recommend this restaurant to anyone. | NEGATIVE | 0.909210 |
| The package arrived on Tuesday. *(neutral fact)* | **POSITIVE** | **0.982957** |

All 4 unambiguous examples are correct (scores 0.909–0.9999). The neutral
sentence is still forced to POSITIVE with 98.3% confidence because SST-2 has
no neutral class — confidence is not a guarantee of task fit or correctness.
Full config, tokenizer fields, token strings/ids/masks and probabilities are in
`results/pretrained.json` and `docs/pretrained.md`.

### 2.4 FastAPI

`POST /tickets` accepts `TicketIn` (validated priority `Low`/`Medium`/`High`,
non-blank description, `Field` length bounds, `extra="forbid"`), returns **201**
`TicketOut` with `Location: /tickets/{id}` and strips stored `internal_notes`
from every response. Invalid bodies return **422** with a field-level `loc`
before the handler runs. Full examples and the check-question answer are in
`docs/fastapi.md`.

---

## 3. Task A — attention and tensor dimensions

For `X (B, T, D)`, each head computes
`softmax(mask(QKᵀ / √d_head)) V`; causal masking sets scores for future keys to
`-inf` before softmax, so future weights are exactly zero. Measured shapes for
`B=2, T=4, D=8, H=2` from `shape_walkthrough()`:

| Tensor | Shape |
| --- | --- |
| `X` / projected `Q,K,V` | `(2, 4, 8)` |
| per-head `Qh,Kh,Vh` | `(2, 2, 4, 4)` |
| scores / weights | `(2, 2, 4, 4)` |
| per-head context | `(2, 2, 4, 4)` |
| concatenated heads | `(2, 4, 8)` |
| output | `(2, 4, 8)` |

For the 3-token trace (`d_k=2`, `scale=1/√2`), the causal weights are
`[[1, 0, 0], [0.3302, 0.6698, 0], [0.2483, 0.2483, 0.5035]]` and the
bidirectional weights are
`[[0.4011, 0.1978, 0.4011], [0.1978, 0.4011, 0.4011], [0.2483, 0.2483, 0.5035]]`.
Causal row 0 is exactly `V[0]`; bidirectional row 0 mixes all three values.
Full derivation, equations, role of Q/K/V, scaling rationale and full-model
shapes are in **`docs/shapes.md`**.

The transformer's full parameter count (18,547) is verified by a formula test:
`V·D + Tmax·D + L·(4D² + 4D + 4D + 2DF + F + D) + 2D + V` with `V=19,D=32,
Tmax=24,L=2,F=64`; `W_out` is absent because embeddings are tied.

---

## 4. Task B — block structure and architectures

`docs/architecture.md` contains the labelled ASCII diagram. In brief, each
pre-norm block is:

```text
a = LayerNorm(x)
m = MultiHeadAttention(a, mask)       # Q,K,V projections -> heads -> scores/sqrt(d_head)
x = x + m                             # -> causal mask -> softmax -> weights @ V -> concat -> Wo
b = LayerNorm(x)
f = FeedForward(b)                    # Linear(D,d_ff) -> GELU -> Linear(d_ff,D)
y = x + f
```

The full decoder-only model is token embedding + positional embedding → N
blocks → final LayerNorm → logits (tied to token embedding) → next-token
cross-entropy. Positional information is needed because self-attention is
permutation-equivariant; it cannot tell token order without it. Causal masking
makes each position depend only on its prefix; bidirectional attention lets
every position read every other position.

| Architecture | Attention | Tasks |
| --- | --- | --- |
| Encoder-only (BERT, RoBERTa, DeBERTa, DistilBERT) | bidirectional self-attention | sentiment/text classification, NER/tagging, masked-token filling, retrieval embeddings |
| Decoder-only (GPT-2, GPT-3, LLaMA, Mistral) | causal self-attention | next-token generation, chat, code completion, few-shot prompting |
| Encoder-decoder (T5, BART, mBART, Whisper) | bidirectional encoder + causal decoder self-attention + cross-attention | translation, summarisation, speech-to-text, seq2seq conversion |

The registry and `match_architecture()` live in `src/attn_lab/experiments.py`;
DistilBERT from Task C is encoder-only and bidirectional, appropriate because
the complete review is available before the sentiment label is produced.

---

## 5. Task C — pretrained model record (summary)

* **Model:** `distilbert-base-uncased-finetuned-sst-2-english`, revision
  `714eb0fa89d2f80546fda750413ed43d93601a13`; `DistilBertForSequenceClassification`,
  66,955,010 parameters, 6 layers, 12 heads, hidden 768, FFN 3072, vocab
  30,522, max positions 512, GELU, 2 labels (`NEGATIVE`/`POSITIVE`), learned
  positional embeddings (`sinusoidal_pos_embds=False`; `(512, 768)` table),
  encoder-only bidirectional attention.
* **Tokenizer:** `BertTokenizer` with `is_fast=True` (backend
  `tokenizers.Tokenizer`), uncased WordPiece, vocab 30,522, max length 512,
  `[CLS]`/`[SEP]` wrapping, punctuation split; "refund" → `ref` + `##und`,
  "spotless" → `spot` + `##less`; 8–15 tokens per example, no truncation or
  padding, zero unknown tokens.
* **Inference:** CPU, `eval()`, `no_grad()`, softmax over two logits; four clear
  examples correct; neutral fact forced to POSITIVE with 0.983 confidence
  (limitation). Save file: `results/pretrained.json`; regenerate with
  `python scripts/run_pretrained.py` after `pip install -r
  requirements-pretrained.txt`.

More detail, including full token records and why the neutral example matters,
is in **`docs/pretrained.md`**.

---

## 6. Task D — trade-off summary

Recurrence carries a fixed-size state and updates it sequentially: compute is
roughly `O(T·d²)` per layer and memory `O(T·d)`, but training cannot parallelise
across the `T` steps and long-range information must survive every intermediate
state. Self-attention connects allowed pairs directly and computes all queries
in parallel during training, but its score matrix is `T×T` per head: about
`2T²d` multiply-adds across heads and `O(T²)` weight memory, so doubling `T`
quadruples attention cost. For `d=64`, simplified attention MACs cross
recurrent MACs at `T=32` (equal) and are 4× at `T=128`, 64× at `T=2048`; at
`T=8` the simplified count is lower for attention, which shows why constants
and workload matter and why no blanket "attention always wins" claim is made.
During generation a decoder is still sequential; KV caching avoids
recomputation but does not remove quadratic context cost. Bidirectional
attention is appropriate for offline tasks with a complete input and invalid
for streaming next-token prediction (measured gap 0.730 above).

The full table, overgeneralisation caveats, sample-diversity report and
project limitations are in **`docs/limitations.md`**.

Generated samples are deliberately reported cautiously: 6 samples (3 prompts ×
2 seeds, temperature 0.8, top-k 6) plus one greedy sample are all stored
verbatim in `results/metrics.json`. Distinct-bigram ratio is **0.158** across
278 bigrams (44 distinct), so 96.8% of bigram occurrences belong to repeated
bigrams. Some output looks plausible because the corpus repeats phrases, but
many continuations are malformed; this is not evidence of general language
ability.

---

## 7. FastAPI track (part 3/16) — request bodies with Pydantic

`POST /tickets` request schema `TicketIn`:

| Field | Constraint |
| --- | --- |
| `title` | required, non-blank, 1–120 chars after strip |
| `description` | required, non-blank, 1–2000 chars after strip; whitespace-only is rejected with "must not be empty or whitespace" |
| `priority` | required enum `Low` / `Medium` / `High`; anything else is a 422 enum error |
| `assignee` | optional, 1–60 chars if present; whitespace-only normalises to `None` |

`TicketIn` uses `ConfigDict(extra="forbid", str_strip_whitespace=True)`, so
sending server-managed `id`, `status`, `created_at` or `internal_notes` is a
422 `extra_forbidden`. `TicketOut` returns `id, title, description, priority,
status, assignee, created_at` and omits stored `internal_notes` via
`response_model`; the stored dict really contains that key, so filtering is
tested rather than assumed.

**Why separate input and output models?** `TicketIn` defines what a client may
send; `TicketOut` defines what the server exposes. `TicketOut` adds
server-managed `id`/`status`/`created_at` and is an allow-list that prevents
internal fields from leaking. One shared model would either expose internal
fields or let clients try to set server state; it would also couple input
validation and output contracts so each could not evolve independently.
FastAPI/Pydantic returns **422** with a machine-readable `detail` list (`loc`,
`type`, `msg`, `input`) before the handler runs, so rejected requests never
create tickets. Full curl examples, 422 payloads, OpenAPI contract and model
routes are in **`docs/fastapi.md`**.

---

## 8. Quickstart

```bash
# from the day_17 project root
python -m pip install -r requirements.txt

# 1) full experiment: trains the tiny Transformer and writes
#    results/metrics.json, results/model_transformer.npz, results/run.log
python scripts/run_experiment.py

# 2) exercise the API in-process; writes results/api_smoke.log
python scripts/smoke_api.py

# 3) tests (no network, no torch needed)
python -m pytest
```

Optional Task C regeneration (only this step needs torch/transformers):

```bash
python -m pip install -r requirements-pretrained.txt
python scripts/run_pretrained.py   # writes results/pretrained.json and .log
```

Run the API server and open Swagger UI at `http://127.0.0.1:8000/docs`:

```bash
uvicorn attn_lab.api:app --reload --port 8000 --app-dir src
```

`pytest.ini` puts `src/` on `PYTHONPATH` (`pythonpath = src`), so no package
installation is required for tests. `scripts/run.ps1` wraps the common tasks
(`tests`, `experiment`, `pretrained`, `smoke`, `api`, `all`) and falls back to
WSL when native Python lacks NumPy.

### Environment note (this machine)

Native Windows-ARM64 Python cannot load NumPy's compiled extension:
`ImportError: DLL load failed while importing _umath_linalg: An Application
Control policy has blocked this file.` Everything was executed in WSL Ubuntu
(Python 3.14.4, NumPy 2.5.5, FastAPI 0.168.4, Pydantic 2.14.4, pytest 9.2.0):

```bash
wsl -d Ubuntu -- bash -lc "cd '/mnt/c/Users/Tript/OneDrive/Documents/day_17' && python3 -m pytest"
wsl -d Ubuntu -- bash -lc "cd '/mnt/c/Users/Tript/OneDrive/Documents/day_17' && python3 scripts/run_experiment.py"
```

Task C additionally used torch 2.16.0+cpu, transformers 5.27.1, tokenizers
0.23.3 (installed CPU-only; see `docs/pretrained.md` and
`requirements-pretrained.txt`). Core `requirements.txt` stays NumPy/FastAPI
only.

---

## 9. Project layout

```text
day_17/
├── README.md
├── pytest.ini
├── requirements.txt              # core: numpy, fastapi, uvicorn, httpx, pytest
├── requirements-pretrained.txt   # optional Task C regeneration only
├── docs/
│   ├── shapes.md                 # Task A: shapes + traced attention example
│   ├── architecture.md           # Task B: block diagram + task matching
│   ├── pretrained.md             # Task C: DistilBERT record + predictions
│   ├── limitations.md            # Task D: trade-offs, leakage audit, limitations
│   ├── viva.md                   # viva answers + FastAPI check question
│   ├── fastapi.md                # FastAPI 3/16: TicketIn/TicketOut/422/OpenAPI
│   └── daily_report.md           # daily report fields, bug and root cause
├── scripts/
│   ├── run_experiment.py         # trains model, writes metrics/artifact/log
│   ├── run_pretrained.py         # optional real DistilBERT inference (Task C)
│   ├── smoke_api.py              # in-process API session -> api_smoke.log
│   └── run.ps1                   # tests/experiment/pretrained/smoke/api/all
├── src/attn_lab/
│   ├── attention.py              # softmax, causal_mask, scaled dot-product, MHA + backward
│   ├── layers.py                 # LayerNorm, GELU FFN, pre-norm TransformerBlock
│   ├── model.py                  # TinyTransformer, config, loss backward, save/load
│   ├── generate.py               # seeded greedy/temperature/top-k decoding
│   ├── train.py                  # Adam, gradient clipping, training loop
│   ├── data.py                   # CharTokenizer, LM windows, document split, corpus
│   ├── experiments.py            # shape walk, trace, audit, architectures, trade-offs
│   └── api.py                    # FastAPI app: TicketIn/TicketOut, /tickets, /generate
├── tests/                        # 366 tests (see §10)
└── results/                      # generated artifacts, metrics, logs
```

---

## 10. Tests

`python3 -m pytest` — **366 tests, all passing** (CPU, no network; see
`results/pytest.log` for the saved run). Numeric gradient checks use central
differences. The one real production bug caught along the way was the API
`response_model` filtering issue described in `docs/daily_report.md`: strict
`extra="forbid"` on the *output* schema caused a `ResponseValidationError`
instead of stripping stored `internal_notes`; keeping `forbid` on input and
using default ignore on output fixed it, and a test asserts the stored record
contains the key while every response does not.

| Test file | Covers |
| --- | --- |
| `test_attention.py` | softmax stability/axes, causal mask, hand-computed weights, Q/K/V roles, scaling by `1/√d_k`, masks and broadcasting, causal future invariance, bidirectional future sensitivity, input validation, finite-difference backward through Q/K/V. |
| `test_multihead.py` | head split/merge round-trip, manual per-head reference, output projection, causal vs bidirectional behavior, zero-value projection, finite-difference gradients for all 8 parameters and `X`. |
| `test_layers.py` | GELU values/backward, LayerNorm normalisation/affine/backward, FFN shapes/backward, block residual identities, causal/bidirectional behavior, block formula count, finite-difference gradients. |
| `test_model.py` | config validation/round-trip, parameter formula/count, causality, positional embeddings, CE loss/masks/validation, full-model finite-difference backward (tied and untied), clipping, save/load and corrupted-artifact detection. |
| `test_generate.py` | learned continuation, prompt preservation, zero tokens, context cropping, greedy vs temperature/top-k, seeded reproducibility, stochasticity check, all argument errors. |
| `test_data.py` | tokenizer round-trip/strictness/errors, next-token alignment `Y[i,t]=doc[start+t+1]`, window invariants, document-level split (no shared docs), corpus checks. |
| `test_train.py` | gradient clipping, Adam against the manual two-step formula, determinism, shuffle-seed effect, convergence on a periodic task, history schema, argument validation. |
| `test_experiments.py` | shape walkthrough checks, hand-checked trace, architecture registry/task matching, audit data construction, measured leak audit (chance/causal/bidirectional/gap), trade-off formulas, sample bigram report. |
| `test_api.py` | `TicketIn` validation (priority enum, blank description/title, types, length boundaries, extras), 201 + Location, stripping, response filtering, 422 payloads, storage/persistence, 404s, distinct OpenAPI schemas and response refs, injection test double, `/generate` and `/model-info`. |
| `test_pretrained.py` | offline validation of DistilBERT model card: pinned Hub revision, config/architecture fields, 66,955,010 params, tokenizer config/special tokens, token/id/mask alignment, WordPiece splits, predictions/confidences, neutral-example limitation, environment/log. |
| `test_submission.py` | README/docs presence and coverage, accepted boxes, requirements separation, re-derivation of the saved metrics and documented numbers, artifact reload and real API against the saved model, log/transcript contents. |

---

## 11. Assumptions and limitations

1. **Tiny synthetic corpus** (10 original documents, 19 lowercase characters):
   results describe this toy distribution only; validation perplexity 2.70 is
   not a claim of language ability. One seed is reported; no seed
   confidence intervals are claimed.
2. **Character-level tokenization:** tiny vocabulary and no unseen-character
   handling; the tokenizer is built from the 8 training documents only.
3. **CPU NumPy teaching implementation:** no dropout, weight decay or LR
   schedule; generation is slow compared with optimised libraries.
4. **Fixed positional table of length 24:** inputs longer than `max_seq_len`
   are rejected by `forward`; generation crops context on the left. No length
   extrapolation is claimed.
5. **Attention is quadratic:** the code materialises `T×T` weights and does not
   implement FlashAttention, sparsity, sliding windows or other efficient
   variants; the trade-off table is a simplified MAC count, not a benchmark.
6. **Leak audit is a controlled synthetic demonstration:** random next-token
   targets make information flow unambiguous; it does not estimate leakage
   magnitude for every real dataset. Passing tests check internal consistency,
   not external validity.
7. **Pretrained result is a five-example spot check:** four clear examples are
   not a benchmark; the neutral fact is confidently POSITIVE because SST-2 has
   two labels; scores are not calibrated. Optional torch/transformers are only
   needed to regenerate that record.
8. **API storage is in-process** (a lock-protected `dict`): state resets on
   restart and is not shared across workers. The global seed-101 tickets and
   ids are for the exercise; a real service would use a database, auth and
   pagination beyond `limit <= 50`.

More detail is in `docs/limitations.md`.

---

## 12. Acceptance criteria

- [x] **Q/K/V roles are correctly described** — query = what a position looks
  for, key = address it scores against, value = content mixed by the softmax
  weights; derived and tested in `docs/shapes.md`, `docs/viva.md`,
  `tests/test_attention.py`.
- [x] **Tensor dimensions are internally consistent** — measured shapes for
  `X`, Q/K/V per head, scores, weights, context, concat and output;
  `shape_walkthrough()` checks all pass in `results/metrics.json`;
  `tests/test_attention.py`, `test_multihead.py`, `test_model.py`.
- [x] **Causal masking and bidirectional attention are distinguished** — exact
  zero future weights, 3-token trace, future-invariance tests, and measured
  audit: causal 0.163 vs bidirectional 0.893 (gap 0.730) at chance 0.167.
- [x] **Pretrained model details are recorded** — DistilBERT model id, Hub
  revision, config, 66,955,010 parameters, tokenizer config/special tokens,
  tokenisation and predictions in `docs/pretrained.md` and
  `results/pretrained.json`; validated offline by `tests/test_pretrained.py`.
- [x] **Trade-offs are explained without overgeneralization** —
  `docs/limitations.md` gives conditional recurrence-vs-attention comparison,
  quadratic table with constants caveat, leakage framing, sample diversity
  caveat and pretrained failure mode.
- [x] **FastAPI `POST /tickets` with `TicketIn`/`TicketOut`** — validated
  priority and non-empty description, output filtering, 201/422/404 contracts
  in `docs/fastapi.md`, `src/attn_lab/api.py`, `tests/test_api.py`.
- [x] **All tests pass without failures** — `366 passed` in
  `results/pytest.log`.

---

## 13. Submission checklist

- [x] Source code in a meaningful Git commit (repo initialised in `day_17`;
  commit message `feat(day17): attention transformer lab, ticket API and tests`).
- [x] Tests and experiment results saved with actual output — `results/pytest.log`,
  `results/run.log`, `results/metrics.json`, `results/api_smoke.log`,
  `results/pretrained.json`, `results/pretrained.log`.
- [x] README updated with setup, assumptions and limitations — this file,
  especially §8 and §11.
- [x] Logs/results included where they verify behaviour — saved transcripts
  under `results/`, OpenAPI contract and measured audit numbers in the docs.
- [x] Developer can explain the implementation without reading line by line —
  `docs/viva.md`, `docs/architecture.md`, `docs/daily_report.md`.

---

## 14. Daily report (summary; full version in `docs/daily_report.md`)

* **Topics learned:** scaled dot-product attention, Q/K/V, scaling by
  `√d_k`, multi-head attention, causal vs bidirectional masking, positional
  information, pre-norm blocks, architecture families, FastAPI request-body
  validation and response models.
* **What I can explain without notes:** Q selects, K addresses, V is mixed;
  mask sets future scores to `-∞` before softmax; attention costs `O(T²)` but
  trains in parallel; positional encodings break permutation symmetry;
  `TicketOut` filters internal fields while `TicketIn` forbids client-supplied
  server state.
* **Implementation completed:** NumPy attention/block/Transformer with backward
  passes, training, decoding, audit, trade-off table, DistilBERT record,
  FastAPI ticket service, 7 docs, README, scripts and tests.
* **Tests/experiment results:** 366 tests passed; tiny Transformer val
  perplexity 2.702 vs uniform 19.0 (val acc 0.733, train 0.820); leak audit
  causal 0.163 vs bidirectional 0.893 (gap 0.730, chance 0.167); DistilBERT 4/4
  clear examples correct with scores 0.909–0.9999, neutral example forced
  POSITIVE at 0.983; API 201/422/404 behaviours verified.
* **One bug or challenge and its root cause:** `extra="forbid"` on the
  *response* model made FastAPI reject the stored `internal_notes` key with a
  500 `ResponseValidationError`; fixed by keeping strictness on `TicketIn` and
  using default ignore on `TicketOut` so `response_model` filters extras.
* **One design decision and why:** pre-norm blocks + boolean allow-masks + tied
  embeddings: identity residual path, explicit future-forbidden mask, fewer
  parameters; trade-offs documented and untied mode tested.
* **Blocker and what I tried:** native Windows-ARM64 NumPy is blocked by
  Application Control; switched to WSL Ubuntu. A default torch install pulled
  CUDA/Triton wheels and stalled; reinstalled CPU-only torch from the PyTorch
  CPU index and then transformers, after which DistilBERT inference completed.
* **Tomorrow's plan:** Day 18 tokenization/fine-tuning — fine-tune a small
  pretrained encoder on a real classification split, compare with a
  frozen-encoder baseline, and inspect attention on ambiguous/neutral examples.

---

## 15. Reproducibility notes

* Seeds: data split `seed=0`, model init `seed=0`, training shuffles `seed=0`,
  sampling seeds 0 and 1 (all stored in `results/metrics.json`). Model artifact
  and predictions are deterministic for a given seed and environment.
* DistilBERT provenance: Hub commit `714eb0fa89d2f80546fda750413ed43d93601a13`
  recorded in `results/pretrained.json → model_revision`; raw config and
  environment versions are stored there. Regenerating that file requires
  network access to the Hugging Face Hub, optional torch/transformers, and
  produces the same deterministic eval predictions on the recorded versions.
* Metrics `compute.wall_time_s` and pretrained `compute` timings are
  environment-dependent and are not asserted for exact values in tests.

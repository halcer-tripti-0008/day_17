# Task D — Trade-offs, measured leakage, and limitations

This document explains the comparison between recurrence and attention without
overgeneralization: it is not a universal ranking. The numbers come from
`scripts/run_experiment.py` and are stored in `results/metrics.json`; they are
measurements on small synthetic tasks, not benchmark claims about production
models.

## 1. Recurrence versus attention

| Dimension | Recurrent layer (RNN / LSTM / GRU) | Self-attention layer (Transformer) |
| --- | --- | --- |
| State carried across time | fixed-size hidden state (plus cell state for LSTM), overwritten every step | no recurrent state inside a layer; each position reads all allowed positions directly |
| Path between distant tokens | information must pass through every intermediate state; `O(T)` sequential steps | direct interaction in one layer; path length `O(1)` for visible pairs |
| Compute per layer vs length `T` | about `O(T · d²)` for a single state update (constant number of matrix-vector products per token; gated cells add constants) | score/weighted-sum products about `O(T² · d)`; FFN and projections add `O(T · d²)` |
| Activation memory for scores | `O(T · d)` states | `O(T²)` attention weights per head (often the practical memory bottleneck) |
| Parallelism during training | `T` sequential steps; cannot compute `h_t` before `h_{t-1}` | all query-key pairs and all positions in a layer computed in parallel with matrix multiplies |
| Parallelism during autoregressive generation | sequential by nature, one token per step | also sequential for a decoder without speculative/parallel decoding; KV caching avoids recomputing past keys/values, not the step count |
| Context use | long context is compressed through a fixed-width state, so exact recall over very long spans is hard | retains direct access to every visible token, so exact lookup/copy is easier, at quadratic cost |
| Inductive bias | locality/order bias from recurrence can suit small data and streaming | less built-in sequential bias; usually needs positional encodings and more data/compute to shine |
| Typical long-sequence mitigation | gradient clipping, gating, orthogonal init | efficient attention, local/windowed or sparse attention, linear attention/state-space hybrids: these trade exact all-pairs access or constants and do not make every attention variant free |

The honest summary is conditional: attention is attractive when direct access
to many tokens and parallel training matter; recurrence (or a hybrid/state-space
model) can be attractive when memory is tight, context is streamed, or the
task is small and sequential. Constant factors matter. At short sequences and
small width the quadratic term is not automatically dominant.

### Measured simplified cost table

The experiment computes, for **one layer** and `d_model = 64`, a deliberately
simple count that ignores constants, FFN cost, memory bandwidth and kernel
efficiency: attention MACs ≈ `2·T²·D` (across all heads, for `QK^T` and
`P V`), recurrent MACs ≈ `T·D²` (one `d×d` state update per token). The ratio
is `2T/D`:

| `T` | attention score entries `T²` | attention MACs ≈ `2T²D` | recurrent MACs ≈ `TD²` | attn / rec | attention crosses over? |
| ---: | ---: | ---: | ---: | ---: | --- |
| 8 | 64 | 8,192 | 32,768 | 0.25× | no |
| 32 | 1,024 | 131,072 | 131,072 | 1.00× | equal |
| 128 | 16,384 | 2,097,152 | 524,288 | 4.00× | yes |
| 512 | 262,144 | 33,554,432 | 2,097,152 | 16.00× | yes |
| 2048 | 4,194,304 | 536,870,912 | 8,388,608 | 64.00× | yes |

Read this as scaling intuition only: doubling `T` quadruples the attention
score matrix and MAC count, while the minimal recurrent count doubles. The
attention count is *lower* at `T=8` in this simplified accounting; that does
not prove attention is cheaper to train at `T=8`, because projections, FFN,
memory writes and GPU utilisation are omitted. Also, the table counts a single
recurrent matrix-vector update; LSTM/GRU gates multiply the constant by 3–4.

## 2. Causal masking vs bidirectional attention — a measured leak

The key question is not "which mask is better" but "which direction of
information flow is valid for this deployment?".

* **Encoder / offline tasks** (classification, NER, reranking a completed
  document): the entire input exists when the label is needed. Bidirectional
  attention may read both left and right context; this is appropriate.
* **Streaming / autoregressive tasks** (next-token prediction, chat, code
  completion): at step `t` only `x_0..x_t` exists. A causal mask is required.
  If a bidirectional encoder is trained to predict the next token, its average
  at position `t` can include input `x_{t+1}`, which *is* the target; that is
  future leakage, and offline validation accuracy will look excellent for the
  wrong reason.

`masking_audit()` isolates this with a controlled experiment. Data: 384 train
and 192 validation sequences of length 8 over a vocabulary of 6, sampled
uniformly at random. `X = seq[:8]`, `Y = seq[1:9]`, so `Y[:, t]` is literally
`X[:, t+1]`. The two models are identical (`d_model=24`, 4 heads, 2 layers,
`d_ff=48`, 10,134 parameters, seed 0, 45 epochs, batch 64, Adam `lr=0.01`) and
differ only in `causal=True` vs `causal=False`.

| Model on random next-token prediction | Train token accuracy | Val token accuracy | Val loss |
| --- | ---: | ---: | ---: |
| Chance (uniform over 6) | 0.167 | **0.167** | ln 6 = 1.792 |
| Causal Transformer | 0.453 | **0.163** | 2.182 |
| Bidirectional Transformer | 0.938 | **0.893** | 0.354 |

The accuracy gap is **0.730** (0.893 − 0.163). The causal model's training
accuracy (0.453) is above its validation accuracy (0.163): it memorises some
training sequences, which is exactly what a model with no generalisable signal
should do. Its validation score is at chance. The bidirectional model's 0.893
is **leakage, not better language modelling**: it attends from query position
`t` to key position `t+1`, whose value is the label. The backward directional
pass in a bidirectional RNN from Day 16 is the same information-flow mistake
in another architecture.

The experiment also shows the direct mechanism in a 3-token trace
(`docs/shapes.md`): with causal attention, row 0's weight on future keys is
exactly zero and its output is `V[0]`; without the mask, row 0 mixes all three
values. `tests/test_attention.py` verifies that changing future keys/values
cannot change an earlier causal output, while it does change bidirectional
output. `tests/test_experiments.py` checks the measured gap and the audit
assertions on the actual run. **The 0.893 is a warning, not a score to beat.**

## 3. Training results and what they do (and do not) show

Tiny causal Transformer on the 10-document toy corpus: vocabulary 19 characters
built from the 8 training documents only; window length 24; 334 train windows
and 81 validation windows from disjoint documents (0 shared documents);
18,547 parameters; 30 epochs, batch 32, Adam `lr=0.01`, global-norm clipping
5.0, seed 0.

| Metric | Train | Validation | Uniform baseline |
| --- | ---: | ---: | ---: |
| Loss (mean token CE) | 0.561 | 0.994 | 2.944 (= ln 19) |
| Perplexity `exp(loss)` | 1.753 | 2.702 | 19.000 |
| Token accuracy | 0.820 | 0.733 | 0.053 (= 1/19) |

The model learned real structure in this toy distribution: validation
perplexity 2.70 versus 19.0 uniform. It did not learn general English. The
corpus is synthetic, tiny, lowercase and highly repetitive; train accuracy
exceeds validation accuracy; and 30 epochs on CPU is a small budget. The
perplexity is measured on held-out documents, not on the generation prompts.

### Generation samples: read them cautiously

All six sampled continuations (two seeds × three prompts, `temperature=0.8`,
`top_k=6`, 40 new characters) plus the greedy sample are stored verbatim in
`results/metrics.json → samples`; none are cherry-picked. A few examples:

```text
prompt='the cat ' seed=1 -> 'the cat ran to the log.\nthe log.\nthe s cat s on '
prompt='the dog ' seed=0 -> 'the dog sa at.\nt sa s rat o he logtw the ma.\nthe'
greedy -> 'the cat sat on the log.\nthe dog ma s on the log.'
```

Some phrases look plausible because the corpus repeats them; many are
malformed ("sa at", "rat o he logtw"). These are not evidence of language ability. Across the 6 samples there are 278
character bigrams, only 44 distinct, so the distinct-bigram ratio is **0.158**
and **96.8%** of bigram occurrences belong to a bigram that appears more than
once. This is a repetition diagnostic, not a full evaluation metric: it makes
the low diversity visible and warns against treating toy samples as evidence of
language ability. No claim is made that the model "understands" the sentences.

## 4. Pretrained DistilBERT: useful, but not a universal judge

Task C runs `distilbert-base-uncased-finetuned-sst-2-english` at Hub revision
`714eb0fa89d2f80546fda750413ed43d93601a13` (66,955,010 parameters; 6 layers,
12 heads, hidden size 768, FFN 3072, vocabulary 30,522, max positions 512;
encoder-only with bidirectional attention). It classified all four clear
sentiment sentences correctly:

| Text | Predicted | Score |
| --- | --- | ---: |
| I love this product, it works perfectly. | POSITIVE | 0.999878 |
| This was a terrible experience and I want a refund. | NEGATIVE | 0.999047 |
| The hotel room was spotless and the staff were very helpful. | POSITIVE | 0.999011 |
| I would not recommend this restaurant to anyone. | NEGATIVE | 0.909210 |
| The package arrived on Tuesday. (neutral fact) | **POSITIVE** | **0.982957** |

The first four results show transfer learning working on a small,
well-defined task. The fifth is the important limitation: SST-2 has only two
labels (NEGATIVE / POSITIVE), so a neutral statement is still forced into one
of them, and the model gives 98.3% confidence (0.983) to "POSITIVE" for a sentence with
no evaluative content. A confidence score is not a calibrated probability that
the label is appropriate, and a two-way sentiment head is not an entailment or
neutrality detector. The model also has a 512-token position limit, was
fine-tuned on movie-review-style text, and is English/uncased; these are
distribution and task-boundary issues, not evidence that "the model is bad".
Details are in `docs/pretrained.md` and `results/pretrained.json`.

## 5. Assumptions and explicit limitations of this project

1. **Small synthetic corpus.** Ten original documents, 19 characters; results
   describe this toy distribution only. The corpus is too small to claim
   general language modelling, and 30 epochs leaves validation perplexity at
   2.70 rather than near 1.
2. **Character-level tokenizer.** No subword ambiguity and a tiny vocabulary,
   but long sequences for the same text, no pretrained semantics, and no
   handling of unseen characters. The `CharTokenizer` is built from training
   documents only, but that also means unknown validation/test characters
   would be rejected.
3. **One reported seed, CPU float64 NumPy.** Determinism is tested for the same
   seed, but no confidence intervals over seeds are reported. The experiment
   takes roughly nine seconds on this CPU; it is intended for understanding,
   not throughput.
4. **No dropout / weight decay / learning-rate schedule.** The model is a
   teaching implementation with Adam and global-norm clipping; its training
   recipe is deliberately simple and may underfit even a small corpus.
5. **Sequence length is capped at `max_seq_len`.** Positional embeddings are a
   learned table of 24 entries. Inputs longer than the table are rejected by
   `forward()`; generation crops context on the left. The model has no
   length-extrapolation mechanism.
6. **Quadratic attention remains quadratic.** The model materialises `(B, H,
   T, T)` scores and weights. It demonstrates the cost; it does not implement
   FlashAttention, sparse attention, sliding windows, or a memory-efficient
   kernel. NumPy timings are not a substitute for benchmarked GPU kernels.
7. **The trade-off table is an approximation.** It counts selected multiply-add
   terms only; it ignores constants, gating multipliers, FFN, memory movement
   and hardware utilisation. It should not be used to claim "attention beats
   recurrence at T=..." in production; measure on the target hardware and task.
8. **Leak audit uses a deliberately unlearnable causal target.** Random
   next-token sequences make leakage unmistakable. Real text has learnable
   correlations, so a bidirectional gap on real text would be smaller and would
   need a task-specific causal baseline; the controlled audit is a proof of
   the information-flow mechanism, not an estimate of leakage magnitude on
   every dataset.
9. **No claim that one architecture is always better.** Encoder-only models
   are excellent for whole-input classification and tagging; decoder-only
   models fit generation; encoder-decoder models fit conditional generation
   from a known source. Recurrence/hybrids remain sensible when memory or
   streaming latency dominates. Match the attention pattern and architecture
   to the task, not to fashion.
10. **Pretrained results are a five-example spot check.** Four clear examples
    are not a benchmark. The neutral sentence's confident POSITIVE prediction
    is a concrete failure mode, and scores are uncalibrated model outputs.
11. **Toy API state is in-process.** Tickets live in a module-level dictionary
    with a lock, so state is lost on restart and not shared across workers.
    This is intentional for the FastAPI exercise; a database would replace
    `_tickets` in a real service.
12. **Test coverage checks internal consistency, not external validity.** The
    suite checks finite-difference gradients, masks, shapes, API schemas and
    recorded artifacts. Passing tests means the implementation matches its
    stated math and contract; it does not prove the toy model is useful.

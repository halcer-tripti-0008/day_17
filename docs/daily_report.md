# Daily report — Day 17: Transformers & Attention

* **Topics learned:** Scaled dot-product attention (`QKᵀ/√d_k → mask → softmax → ·V`);
  queries, keys and values; why scaling matters; multi-head attention; causal
  vs bidirectional attention; positional information; pre-norm Transformer
  blocks (LayerNorm, residual connections, GELU feed-forward); encoder-only,
  decoder-only and encoder-decoder architectures and task matching; FastAPI
  Pydantic request bodies, `Field` constraints, `response_model` filtering and
  422 validation errors.
* **What I can explain without notes:** Q chooses what to read, K is the
  address it matches against, V is the content mixed by the weights; why scores
  are divided by `sqrt(d_k)`; how a lower-triangular allow-mask zeroes future
  weights before softmax; why attention needs positional encodings; why scores
  cost `O(T²)` time/memory while recurrence needs `O(T)` sequential steps; why
  `TicketIn` and `TicketOut` must be separate schemas and how `response_model`
  removes `internal_notes` while `extra="forbid"` blocks client-supplied
  server fields.
* **Implementation completed:**
  * NumPy `attn_lab` package: scalar/multi-head attention with full backward
    pass; LayerNorm, GELU FFN, pre-norm block; `TinyTransformer` with tied
    embeddings, causal or bidirectional mode, loss backward, save/load;
    seeded greedy/temperature/top-k generation; Adam, clipping, training loop;
    document-level corpus split; experiment helpers.
  * `scripts/run_experiment.py`: trains the 18,547-parameter 2-layer causal
    Transformer on the toy corpus, records shapes, hand-checkable attention
    trace, samples, masking audit, architecture matches and trade-off table.
  * `scripts/run_pretrained.py`: real DistilBERT SST-2 inference and model/
    tokenizer card.
  * FastAPI service with `POST /tickets` (`TicketIn`/`TicketOut`), list/get
    filters, 422 contract, `/model-info`, `/generate`, and smoke transcript.
  * Docs: shapes, architecture diagram, viva, FastAPI notes, limitations,
    pretrained record, this report, README.
* **Tests/experiment results:** **all tests pass** (`python3 -m pytest`,
  final count in `results/pytest.log`). Tiny causal Transformer: params
  18,547; val loss 0.994, val perplexity **2.702**, val token accuracy
  **0.733** (train loss 0.561, acc 0.820; uniform perplexity 19.0); 334 train /
  81 validation windows with **0 shared documents**. Masking audit: chance
  0.167; causal val accuracy **0.163**; bidirectional **0.893**; gap **0.730**
  (leakage, not skill). Pretrained DistilBERT: 4/4 clear sentiment examples
  correct with scores 0.909–0.9999; neutral fact "The package arrived on
  Tuesday." forced to POSITIVE with 0.983 confidence (limitation recorded).
  FastAPI: valid POST -> 201 + `Location: /tickets/108`; invalid priority,
  blank description, missing field and client-supplied `status` -> 422 with
  field-level `loc`; no rejected request creates a ticket.
* **One bug or challenge and its root cause:** After wiring `response_model`
  filtering, `GET /tickets` raised a FastAPI `ResponseValidationError` (500):
  `TicketOut` had inherited `extra="forbid"`, so Pydantic rejected the stored
  record's `internal_notes` key instead of stripping it. Root cause: I had
  applied the input-model strictness to the output schema without realising
  FastAPI/Pydantic v2 validates the returned dict against the response model
  before serialisation. Fix: keep `extra="forbid"` on `TicketIn` (clients must
  not send server fields) but use default extra handling (`ignore`) on
  `TicketOut`, so response validation filters internal keys exactly as
  intended. A test now checks that `internal_notes` is present in the internal
  store but absent from every ticket response, and the smoke script verifies
  the 201 response. (An earlier issue in this environment was native
  Windows-ARM64 NumPy blocked by Application Control; all work ran in WSL
  Ubuntu.)
* **One design decision and why:** Use a **pre-norm** block with a boolean
  allow-mask and tied input/output embeddings. Pre-norm keeps the residual path
  an identity (tested by zeroing both branches), an allow-mask makes "future is
  forbidden" explicit and easy to assert as exact zeros, and weight tying saves
  `V·D` parameters (608 here) while keeping the model small enough to train on
  CPU. The trade-off is that pre-norm differs from the original post-norm
  encoder block and tied weights couple input/output geometry; both are
  documented and `tie_weights=False` is tested.
* **Blocker and what I tried:** Downloading the optional pretrained model
  first pulled CUDA wheels and stalled on a large Triton download; I stopped it
  and installed CPU-only torch from the PyTorch CPU index, then installed
  transformers. The 67M-parameter checkpoint download then succeeded and
  inference ran on CPU. Native Windows NumPy remains blocked by Application
  Control, so WSL Ubuntu is used for all commands and the PowerShell helper
  (`scripts/run.ps1`) falls back to WSL automatically.
* **Tomorrow's plan:** Day 18 — tokenization/subword algorithms and/or
  fine-tuning a small pretrained Transformer on a real text classification
  dataset; compare against the frozen-encoder baseline, add a held-out
  evaluation split, and inspect attention weights for the neutral/ambiguous
  examples to see whether confident mistakes align with particular tokens.

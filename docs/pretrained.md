# Task C — Pretrained Transformer inference record

A tiny randomly initialised model is useful for checking shapes and gradients,
but it cannot show what a real pretrained Transformer knows. For Task C we ran
a real checkpoint on a small, well-defined task and recorded its provenance,
architecture, tokenizer configuration, tokenisation and predictions.

## 1. What was run

| Item | Recorded value |
| --- | --- |
| Task | binary sentiment classification (SST-2: POSITIVE vs NEGATIVE) |
| Model id | `distilbert-base-uncased-finetuned-sst-2-english` |
| Hub revision | `714eb0fa89d2f80546fda750413ed43d93601a13` (40-character commit SHA from `huggingface_hub.model_info().sha`) |
| Source | Hugging Face Hub cache; weights repo files `model.safetensors`, `pytorch_model.bin`; loaded via `transformers` |
| Architecture family | DistilBERT, encoder-only, bidirectional self-attention (no causal mask) |
| Parameters | **66,955,010** (`sum(p.numel() for p in model.parameters())`) |
| Fine-tuning head | sequence classification, 2 labels: `{0: "NEGATIVE", 1: "POSITIVE"}` |
| Runtime | CPU, `model.eval()`, `torch.no_grad()`, float32 |
| Preprocessing | `tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=False)` |
| Postprocessing | softmax over the two logits, argmax label |
| Environment | Python 3.14.4, torch 2.16.0+cpu, transformers 5.27.1, tokenizers 0.23.3, NumPy 2.5.5 (WSL Ubuntu ARM64) |

Regenerate the record with:

```bash
pip install -r requirements-pretrained.txt
python scripts/run_pretrained.py
```

These dependencies are optional and separate from `requirements.txt`: the
core lab, API and test suite use NumPy/FastAPI only, and the tests read the
saved `results/pretrained.json` offline. The full raw config, token-level
records and machine-readable predictions are in `results/pretrained.json`; the
transcript is `results/pretrained.log`.

## 2. Model configuration (recorded in `results/pretrained.json`)

Normalised architecture summary:

| Field | Value | What it means |
| --- | ---: | --- |
| `model_type` | `distilbert` | DistilBERT encoder |
| `n_layers` | 6 | six Transformer encoder blocks; each block has bidirectional self-attention + FFN |
| `n_heads` | 12 | attention heads per block |
| `hidden_size` (`dim`) | 768 | `d_model` |
| `intermediate_size` (`hidden_dim`) | 3072 | FFN inner width (4× hidden) |
| `vocab_size` | 30,522 | WordPiece vocabulary |
| `max_position_embeddings` | 512 | maximum input length; longer text is truncated |
| `num_labels` | 2 | from `id2label` of the fine-tuned checkpoint |
| `activation` | `gelu` | FFN activation |
| `dropout` / `attention_dropout` | 0.1 / 0.1 | disabled in `eval()` |
| `sinusoidal_pos_embds` | `false` | this checkpoint config selects a learned position table: loading the model exposes `position_embeddings.weight` of shape `(512, 768)`. (The original DistilBERT paper describes sinusoidal encodings, but the loaded checkpoint/config is what matters here.) |
| `tie_weights_` | `true` | embedding/decoder weight tying flag in the config |
| `is_encoder_decoder` | `false` | encoder-only, no cross-attention decoder |

Selected raw `config.to_dict()` values (the complete dictionary is stored
under `model.raw_config`):

```json
{
  "architectures": ["DistilBertForSequenceClassification"],
  "model_type": "distilbert",
  "dim": 768,
  "n_layers": 6,
  "n_heads": 12,
  "hidden_dim": 3072,
  "vocab_size": 30522,
  "max_position_embeddings": 512,
  "activation": "gelu",
  "dropout": 0.1,
  "attention_dropout": 0.1,
  "sinusoidal_pos_embds": false,
  "id2label": {"0": "NEGATIVE", "1": "POSITIVE"},
  "label2id": {"NEGATIVE": 0, "POSITIVE": 1},
  "problem_type": "single_label_classification",
  "transformers_version": "5.27.1"
}
```

Attention pattern check: DistilBERT is encoder-only. Every layer's
self-attention is **bidirectional** (no causal allow-mask); for a 6-layer
stack, every token can read the full 512-token input in the first layer. This
is the right pattern for reading a complete review before producing one
sentiment label. It is *not* a decoder for next-token generation without
changing the head/masking, and `docs/limitations.md` shows what happens when
bidirectional attention is misused for next-token prediction.

## 3. Tokenizer configuration (recorded)

| Field | Value |
| --- | --- |
| class | `BertTokenizer` (from `AutoTokenizer.from_pretrained`; `is_fast=True`, backend `tokenizers.Tokenizer` / BertTokenizerFast) |
| `vocab_size` | 30,522 |
| `model_max_length` | 512 |
| `do_lower_case` | `true` (uncased model) |
| `tokenize_chinese_chars` | `true` |
| `do_basic_tokenize` / `strip_accents` | `null` (not applicable in this transformers/tokenizers build) |
| `padding_side` / `truncation_side` | `right` / `right` |
| Special tokens | `[PAD]`=0, `[UNK]`=100, `[CLS]`=101, `[SEP]`=102, `[MASK]`=103 |
| `all_special_tokens` | `['[UNK]', '[SEP]', '[PAD]', '[CLS]', '[MASK]']` |
| Input format | `[CLS] token_1 ... token_n [SEP]`; attention mask is all ones when `padding=False` |
| Tokenisation algorithm | WordPiece subword tokenisation on lower-cased text; punctuation becomes its own token; unknown whole words split into `##` continuations |

The tokenizer is an **uncased** tokenizer: "I love this product" becomes
`['[CLS]', 'i', 'love', 'this', 'product', ',', 'it', 'works', 'perfectly', '.', '[SEP]']`
with ids `[101, 1045, 2293, 2023, 4031, 1010, 2009, 2573, 6669, 1012, 102]`.

## 4. Inference results

Five inputs were run: four unambiguous sentiment sentences and one neutral
fact. The neutral one has `expected_label: null`; the model is still forced to
pick one of its two labels. None of the inputs exceeded 15 tokens, so no
truncation or padding occurred.

| # | Input | Note | Predicted | Score | NEGATIVE | POSITIVE | Tokens |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | I love this product, it works perfectly. | clearly positive | POSITIVE | 0.999878 | 0.000122 | 0.999878 | 11 |
| 2 | This was a terrible experience and I want a refund. | clearly negative | NEGATIVE | 0.999047 | 0.999047 | 0.000953 | 14 |
| 3 | The hotel room was spotless and the staff were very helpful. | clearly positive | POSITIVE | 0.999011 | 0.000989 | 0.999011 | 15 |
| 4 | I would not recommend this restaurant to anyone. | negation | NEGATIVE | 0.909210 | 0.909210 | 0.090790 | 11 |
| 5 | The package arrived on Tuesday. | neutral fact; two-way model is forced to choose | **POSITIVE** | **0.982957** | 0.017043 | 0.982957 | 8 |

Clear examples correct: **4 / 4**. Every row's recorded probabilities sum to
1 and its predicted label is the argmax of the two logits (checked by
`tests/test_pretrained.py`). Scores are rounded for display here; full
precision is in `results/pretrained.json`.

### Tokenisation records

* Example 1 (11 tokens, no `##` splits):
  `['[CLS]', 'i', 'love', 'this', 'product', ',', 'it', 'works', 'perfectly', '.', '[SEP]']`
* Example 2 (14 tokens) shows WordPiece splitting "refund" into
  `'ref'` + `'##und'`:
  `['[CLS]', 'this', 'was', 'a', 'terrible', 'experience', 'and', 'i', 'want', 'a', 'ref', '##und', '.', '[SEP]']`
* Example 3 (15 tokens) splits "spotless" into `'spot'` + `'##less'`.
* Example 4 (11 tokens) keeps the negation token `'not'`.
* Example 5 (8 tokens):
  `['[CLS]', 'the', 'package', 'arrived', 'on', 'tuesday', '.', '[SEP]']`

For every example the JSON stores `tokens`, `input_ids`, `attention_mask`,
`n_tokens`, `truncated`, and `unknown_token_count`; all have first id 101
(`[CLS]`), last id 102 (`[SEP]`), attention mask all ones, zero unknown
tokens, and `truncated=False`. This demonstrates that the tokenizer and model
input alignment is correct before any logits are interpreted.

## 5. Interpretation and limitations

* The first four predictions show transfer learning working: a pretrained
  encoder with a two-class head recognises positive, negative and negated
  sentiment without any training in this project. Negation (#4) is harder than
  the other clear examples (score 0.909 vs >0.999).
* **The neutral fact (#5) is a confident error of task fit.** SST-2 has only
  POSITIVE/NEGATIVE labels, so a sentence with no opinion is forced into one;
  the model gives POSITIVE 98.3% confidence (score 0.983, rounded to three
  decimal places). The lesson is not "DistilBERT is
  bad" — it is that a model's label set and training distribution bound what
  its confidence can mean. Use a neutral-capable/entailment model or a
  threshold/abstention policy when neutrality matters.
* Model confidence scores on five hand-picked examples are not a benchmark and
  are not calibrated probabilities of correctness. No claim is made about
  accuracy on any broader dataset.
* "Uncased" was handled by the tokenizer; the model was fine-tuned on SST-2
  (movie-review-style English), and the maximum input length is 512 tokens.
  Inputs longer than that would be truncated by the pipeline recorded here.
* Exact revision, raw config, tokenizer fields, environment versions and
  inference timings are saved so the result can be audited or reproduced. Load
  time is cache/hardware dependent and is stored in
  `results/pretrained.json → compute`; the exact predictions are deterministic
  in eval/no-grad mode on the same revision and environment.

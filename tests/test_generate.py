"""Seeded decoding: greedy, temperature, top-k, context cropping and validation."""

from __future__ import annotations

import numpy as np
import pytest

from attn_lab.data import CharTokenizer
from attn_lab.generate import generate
from attn_lab.model import TinyTransformer


def test_greedy_continuation_learns_the_periodic_toy_pattern(toy_model, toy_tokenizer):
    assert generate(toy_model, toy_tokenizer, "a", max_new_tokens=9, temperature=0.0, top_k=3) == "abcabcabca"
    assert generate(toy_model, toy_tokenizer, "ab", max_new_tokens=9, temperature=0.0, top_k=3) == "abcabcabcab"
    assert generate(toy_model, toy_tokenizer, "abc", max_new_tokens=9, temperature=0.0, top_k=3) == "abcabcabcabc"
    assert toy_model.evaluate(*_toy_windows(toy_tokenizer))["token_accuracy"] == pytest.approx(1.0)


def _toy_windows(tokenizer):
    rows = [tokenizer.encode(s) for s in ("abcabcabcabc", "bcabcabcabca", "cabcabcabcab")]
    xs, ys = [], []
    for row in rows:
        for start in range(len(row) - 6):
            xs.append(row[start:start + 6])
            ys.append(row[start + 1:start + 7])
    return np.asarray(xs), np.asarray(ys)


def test_prompt_is_preserved_and_exactly_max_new_tokens_are_added(toy_model, toy_tokenizer):
    prompt = "bca"
    text = generate(toy_model, toy_tokenizer, prompt, max_new_tokens=7, temperature=0.8, top_k=3, seed=2)
    assert text.startswith(prompt)
    assert len(text) == len(prompt) + 7
    assert set(text[len(prompt):]) <= set("abc")


def test_zero_new_tokens_returns_the_prompt_unchanged(toy_model, toy_tokenizer):
    text = generate(toy_model, toy_tokenizer, "cab", max_new_tokens=0, temperature=0.0, top_k=3)
    assert text == "cab"


def test_generation_crops_context_to_max_seq_len(toy_model, toy_tokenizer):
    # max_seq_len=6, but we generate 15 tokens.  A learned periodic model keeps going.
    text = generate(toy_model, toy_tokenizer, "abc", max_new_tokens=15, temperature=0.0, top_k=3)
    assert text == "abc" + "abc" * 5
    assert len(text) == 18


def test_greedy_decoding_ignores_temperature_and_seed(toy_model, toy_tokenizer):
    a = generate(toy_model, toy_tokenizer, "a", max_new_tokens=9, temperature=0.0, top_k=3, seed=0)
    b = generate(toy_model, toy_tokenizer, "a", max_new_tokens=9, temperature=0.0, top_k=3, seed=99)
    assert a == b == "abcabcabca"


def test_greedy_first_token_is_the_argmax_of_the_next_token_distribution(toy_model, toy_tokenizer):
    prompt = "ab"
    ids = np.asarray([toy_tokenizer.encode(prompt)], dtype=np.int64)
    logits, _ = toy_model.forward(ids)
    expected = toy_tokenizer.itos[int(np.argmax(logits[0, -1]))]
    text = generate(toy_model, toy_tokenizer, prompt, max_new_tokens=1, temperature=0.0, top_k=3)
    assert text == prompt + expected


def test_top_k_one_is_always_greedy_even_with_positive_temperature(toy_model, toy_tokenizer):
    greedy = generate(toy_model, toy_tokenizer, "a", max_new_tokens=9, temperature=0.0, top_k=3)
    for seed in (0, 1, 7):
        sampled = generate(toy_model, toy_tokenizer, "a", max_new_tokens=9, temperature=1.3, top_k=1, seed=seed)
        assert sampled == greedy


def test_sampling_is_reproducible_for_a_seed(toy_model, toy_tokenizer):
    kwargs = dict(max_new_tokens=8, temperature=1.0, top_k=3, seed=4)
    a = generate(toy_model, toy_tokenizer, "a", **kwargs)
    b = generate(toy_model, toy_tokenizer, "a", **kwargs)
    assert a == b


def test_sampling_without_top_k_is_valid_and_uses_the_whole_vocabulary(toy_model, toy_tokenizer):
    text = generate(toy_model, toy_tokenizer, "ab", max_new_tokens=10, temperature=1.2, top_k=None, seed=3)
    assert text.startswith("ab") and len(text) == 12
    assert set(text) <= set(toy_tokenizer.itos)


def test_high_temperature_sampling_varies_across_seeds_for_an_untrained_model(small_model):
    tokenizer = CharTokenizer.from_text("abcde")
    texts = {
        generate(small_model, tokenizer, "a", max_new_tokens=8, temperature=1.5, top_k=None, seed=seed)
        for seed in range(6)
    }
    assert len(texts) > 1, "an untrained model at temperature 1.5 should not be deterministic"


def test_non_causal_model_cannot_generate(small_model, toy_tokenizer):
    bidir = TinyTransformer(
        vocab_size=5, d_model=8, n_heads=2, n_layers=1, d_ff=16,
        max_seq_len=6, causal=False, seed=0,
    )
    with pytest.raises(ValueError, match="causal"):
        generate(bidir, CharTokenizer.from_text("abcde"), "ab", max_new_tokens=2)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"prompt": ""}, "non-empty"),
        ({"prompt": 123}, "non-empty"),
        ({"prompt": "abd"}, "outside the vocabulary"),
        ({"prompt": "a", "max_new_tokens": -1}, ">= 0"),
        ({"prompt": "a", "max_new_tokens": 2.5}, "integer"),
        ({"prompt": "a", "max_new_tokens": True}, "integer"),
        ({"prompt": "a", "temperature": -0.1}, "temperature"),
        ({"prompt": "a", "temperature": np.nan}, "temperature"),
        ({"prompt": "a", "temperature": np.inf}, "temperature"),
        ({"prompt": "a", "top_k": 0}, "top_k"),
        ({"prompt": "a", "top_k": 4}, "top_k"),
        ({"prompt": "a", "top_k": 2.0}, "integer"),
        ({"prompt": "a", "top_k": True}, "integer"),
        ({"prompt": "a", "seed": -1}, "seed"),
        ({"prompt": "a", "seed": 1.5}, "seed"),
        ({"prompt": "a", "seed": True}, "seed"),
    ],
)
def test_invalid_generation_arguments_are_rejected(toy_model, toy_tokenizer, kwargs, match):
    args = dict(prompt="a", max_new_tokens=3, temperature=0.8, top_k=3, seed=0)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        generate(toy_model, toy_tokenizer, **args)

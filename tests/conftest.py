"""Shared fixtures for the Day 17 test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attn_lab.data import CharTokenizer, window_documents  # noqa: E402
from attn_lab.model import TinyTransformer  # noqa: E402
from attn_lab.train import train_transformer  # noqa: E402


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def numeric_grad():
    """Central-difference gradient for one scalar coordinate of an array."""
    def grad(fn, array: np.ndarray, index: tuple[int, ...], eps: float = 1e-5) -> float:
        old = np.array(array[index], copy=True)
        array[index] = old + eps
        plus = float(fn())
        array[index] = old - eps
        minus = float(fn())
        array[index] = old
        return (plus - minus) / (2.0 * eps)
    return grad


@pytest.fixture(scope="session")
def toy_tokenizer() -> CharTokenizer:
    return CharTokenizer.from_text("abc")


@pytest.fixture(scope="session")
def toy_model(toy_tokenizer) -> TinyTransformer:
    """A tiny causal Transformer trained to continue the periodic pattern ``abc``."""
    docs = [
        [toy_tokenizer.stoi[ch] for ch in "abcabcabcabc"],
        [toy_tokenizer.stoi[ch] for ch in "bcabcabcabca"],
        [toy_tokenizer.stoi[ch] for ch in "cabcabcabcab"],
    ]
    windows = window_documents(docs, block_size=6)
    model = TinyTransformer(
        vocab_size=3, d_model=8, n_heads=2, n_layers=1, d_ff=16,
        max_seq_len=6, seed=0,
    )
    train_transformer(
        model, windows.X, windows.Y, epochs=60, batch_size=18,
        lr=0.02, clip_norm=5.0, seed=0,
    )
    return model


@pytest.fixture
def small_model() -> TinyTransformer:
    """Untrained, fast model shaped for shape and gradient tests."""
    return TinyTransformer(
        vocab_size=5, d_model=8, n_heads=2, n_layers=2, d_ff=16,
        max_seq_len=6, seed=0,
    )


@pytest.fixture
def api_client():
    from fastapi.testclient import TestClient

    from attn_lab.api import app, reset_state

    reset_state()
    with TestClient(app) as client:
        yield client
    reset_state()


@pytest.fixture
def api_model_client(api_client, toy_model, toy_tokenizer):
    from attn_lab.api import set_model

    set_model(
        toy_model,
        {
            "itos": list(toy_tokenizer.itos),
            "val_loss": 0.01,
            "val_perplexity": 1.01,
            "val_token_accuracy": 1.0,
        },
        toy_tokenizer,
    )
    return api_client

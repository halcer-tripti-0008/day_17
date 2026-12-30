"""Tokenizer, next-token window alignment and leak-free document splits."""

from __future__ import annotations

import numpy as np
import pytest

from attn_lab.data import (
    CORPUS_DOCS,
    CharTokenizer,
    LMWindows,
    split_by_document,
    split_corpus_documents,
    window_documents,
)


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
def test_tokenizer_vocabulary_is_sorted_unique_characters():
    tok = CharTokenizer.from_text("banana\ncab")
    assert tok.itos == ("\n", "a", "b", "c", "n")
    assert tok.stoi == {"\n": 0, "a": 1, "b": 2, "c": 3, "n": 4}
    assert len(tok) == 5


@pytest.mark.parametrize("text", ["", 123, None])
def test_tokenizer_from_text_rejects_empty_or_non_string(text):
    with pytest.raises(ValueError):
        CharTokenizer.from_text(text)


@pytest.mark.parametrize(
    "itos",
    [[], ["ab"], [1], ["a", "a"], [""], "abc"],
)
def test_tokenizer_rejects_malformed_vocabularies(itos):
    with pytest.raises(ValueError):
        CharTokenizer(itos)


def test_encode_decode_round_trip_including_newline_and_space():
    text = "the cat\nsat."
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)
    assert ids == [tok.stoi[ch] for ch in text]
    assert tok.decode(ids) == text
    assert tok.decode([]) == ""


def test_encode_is_strict_and_lists_unknown_characters():
    tok = CharTokenizer.from_text("abc")
    assert tok.encode("cab") == [2, 0, 1]
    with pytest.raises(ValueError, match="outside the vocabulary"):
        tok.encode("abz")
    try:
        tok.encode("z!")
    except ValueError as exc:
        message = str(exc)
        assert "'!'" in message and "'z'" in message


def test_encode_rejects_non_string():
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError):
        tok.encode(["a"])


@pytest.mark.parametrize("bad_id", [-1, 3, 1.0, True, "1"])
def test_decode_rejects_invalid_token_ids(bad_id):
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError):
        tok.decode([bad_id])


def test_from_itos_accepts_lists_and_round_trips():
    tok = CharTokenizer.from_itos(["x", "y", "\n"])
    assert tok.encode("yx\n") == [1, 0, 2]
    assert tok.decode([1, 0, 2]) == "yx\n"


# --------------------------------------------------------------------------- #
# Windows
# --------------------------------------------------------------------------- #
def test_window_target_is_literally_the_next_token():
    docs = [[0, 1, 2, 3, 4, 5, 6]]
    windows = window_documents(docs, block_size=3)
    assert windows.X.tolist() == [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]
    assert windows.Y.tolist() == [[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]]
    assert windows.doc_ids.tolist() == [0, 0, 0, 0]
    assert windows.block_size == 3
    assert len(windows) == 4
    assert np.array_equal(windows.Y[:, :-1], windows.X[:, 1:])
    windows.validate(docs)


def test_windows_keep_documents_from_bleeding_into_each_other():
    docs = [[0, 1, 2, 3, 4], [10, 11, 12, 13, 14, 15]]
    windows = window_documents(docs, block_size=3)
    assert windows.doc_ids.tolist() == [0, 0, 1, 1, 1]
    assert windows.X[0].tolist() == [0, 1, 2] and windows.Y[0].tolist() == [1, 2, 3]
    assert windows.X[2].tolist() == [10, 11, 12] and windows.Y[2].tolist() == [11, 12, 13]
    # No window crosses the document boundary (e.g. 3,4,10 never appears).
    assert not any(row[:2] == [3, 4] for row in windows.X.tolist())
    windows.validate(docs)


def test_window_count_for_document_of_length_l_with_block_b():
    docs = [list(range(12)), list(range(8))]
    windows = window_documents(docs, block_size=4)
    assert len(windows) == (12 - 4) + (8 - 4)
    windows.validate(docs)


@pytest.mark.parametrize("block_size", [0, -2, 2.5, True, "3"])
def test_window_documents_rejects_invalid_block_size(block_size):
    with pytest.raises(ValueError, match="block_size"):
        window_documents([[0, 1, 2, 3, 4]], block_size=block_size)


def test_window_documents_requires_documents_long_enough_for_an_input_and_target():
    with pytest.raises(ValueError, match="no windows fit"):
        window_documents([[0, 1, 2]], block_size=3)  # needs block_size + 1 = 4 tokens
    with pytest.raises(ValueError, match="must not be empty"):
        window_documents([], block_size=3)


def test_window_documents_rejects_invalid_token_values():
    with pytest.raises(ValueError):
        window_documents([[-1, 0, 1, 2]], block_size=2)
    with pytest.raises(ValueError):
        window_documents([[0, 1.5, 2, 3]], block_size=2)
    with pytest.raises(ValueError):
        window_documents([[0, True, 2, 3]], block_size=2)


def test_validate_detects_a_corrupted_target():
    docs = [[0, 1, 2, 3, 4, 5]]
    windows = window_documents(docs, block_size=3)
    windows.Y[1, 2] = 0
    with pytest.raises(ValueError, match="not shifted by one"):
        windows.validate(docs)


def test_validate_detects_a_corrupted_input_and_bad_document_id():
    docs = [[0, 1, 2, 3, 4, 5]]
    windows = window_documents(docs, block_size=3)
    windows.X[0, 0] = 5
    with pytest.raises(ValueError, match="not a slice"):
        windows.validate(docs)

    windows = window_documents(docs, block_size=3)
    windows.doc_ids[0] = 7
    with pytest.raises(ValueError, match="invalid document id"):
        windows.validate(docs)


def test_validate_rejects_structural_corruption():
    docs = [[0, 1, 2, 3, 4, 5]]
    w = window_documents(docs, block_size=3)
    with pytest.raises(ValueError, match="same shape"):
        LMWindows(w.X, w.Y[:-1], w.doc_ids, 3).validate(docs)
    with pytest.raises(ValueError, match="2-D"):
        LMWindows(w.X[0], w.Y[0], w.doc_ids[:1], 3).validate(docs)
    with pytest.raises(ValueError, match="one entry per window"):
        LMWindows(w.X, w.Y, w.doc_ids[:-1], 3).validate(docs)
    with pytest.raises(ValueError, match="window width"):
        LMWindows(w.X, w.Y, w.doc_ids, 4).validate(docs)


# --------------------------------------------------------------------------- #
# Group-aware splits
# --------------------------------------------------------------------------- #
def _ten_doc_windows():
    rng = np.random.default_rng(0)
    docs = [rng.integers(0, 10, size=30).tolist() for _ in range(10)]
    return docs, window_documents(docs, block_size=5)


def test_document_split_keeps_every_document_on_only_one_side():
    docs, windows = _ten_doc_windows()
    train, val = split_by_document(windows, val_fraction=0.3, seed=0)
    train_docs = set(train.doc_ids.tolist())
    val_docs = set(val.doc_ids.tolist())
    assert train_docs.isdisjoint(val_docs)
    assert train_docs | val_docs == set(range(10))
    assert len(val_docs) == 3 and len(train_docs) == 7
    assert len(train) + len(val) == len(windows)
    assert train.block_size == val.block_size == 5
    train.validate(docs)
    val.validate(docs)


def test_document_split_is_deterministic_for_a_seed():
    _, windows = _ten_doc_windows()
    a_train, a_val = split_by_document(windows, 0.2, seed=42)
    b_train, b_val = split_by_document(windows, 0.2, seed=42)
    assert np.array_equal(a_train.X, b_train.X) and np.array_equal(a_val.X, b_val.X)
    assert np.array_equal(a_train.doc_ids, b_train.doc_ids)


def test_document_split_rounding_always_leaves_both_sides_nonempty():
    docs = [list(range(10 + i)) for i in range(4)]
    windows = window_documents(docs, block_size=3)
    train, val = split_by_document(windows, 0.01, seed=0)
    assert len(set(train.doc_ids.tolist())) == 3 and len(set(val.doc_ids.tolist())) == 1
    train, val = split_by_document(windows, 0.99, seed=0)
    assert len(set(train.doc_ids.tolist())) == 1 and len(set(val.doc_ids.tolist())) == 3


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.2, 1.5, np.nan])
def test_invalid_validation_fraction_is_rejected(fraction):
    _, windows = _ten_doc_windows()
    with pytest.raises(ValueError, match="val_fraction"):
        split_by_document(windows, fraction)


def test_split_requires_at_least_two_documents():
    windows = window_documents([[0, 1, 2, 3, 4, 5]], block_size=3)
    with pytest.raises(ValueError, match="at least two documents"):
        split_by_document(windows, 0.2)


# --------------------------------------------------------------------------- #
# Shipped corpus
# --------------------------------------------------------------------------- #
def test_corpus_has_enough_documents_and_every_document_fits_the_window():
    assert len(CORPUS_DOCS) == 10
    assert len(set(CORPUS_DOCS)) == 10
    for doc in CORPUS_DOCS:
        assert len(doc) >= 24 + 1, "block_size=24 needs a target token after the window"
        assert doc.endswith("\n")
        assert set(doc) <= set("abcdefghijklmnopqrstuvwxyz .\n")


def test_split_corpus_documents_is_disjoint_and_holds_out_the_last_documents():
    train_docs, val_docs = split_corpus_documents(CORPUS_DOCS, val_fraction=0.2)
    assert len(train_docs) == 8 and len(val_docs) == 2
    assert train_docs + val_docs == list(CORPUS_DOCS)
    assert set(train_docs).isdisjoint(val_docs)
    with pytest.raises(ValueError):
        split_corpus_documents(CORPUS_DOCS[:1])

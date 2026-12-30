"""Character tokenizer and next-token window helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class CharTokenizer:
    """Lossless character-level tokenizer with a fixed, sorted vocabulary."""

    def __init__(self, itos) -> None:
        if isinstance(itos, (str, bytes)):
            raise ValueError("itos must be a sequence of single-character strings")
        itos = list(itos)
        if not itos:
            raise ValueError("vocabulary must not be empty")
        if any(not isinstance(ch, str) or len(ch) != 1 for ch in itos):
            raise ValueError("each vocabulary entry must be a single character")
        if len(set(itos)) != len(itos):
            raise ValueError("vocabulary contains duplicate characters")
        self.itos = tuple(itos)
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not isinstance(text, str) or not text:
            raise ValueError("text must be a non-empty string")
        return cls(sorted(set(text)))

    @classmethod
    def from_itos(cls, itos) -> "CharTokenizer":
        return cls(itos)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        unknown = sorted({ch for ch in text if ch not in self.stoi})
        if unknown:
            raise ValueError(
                "text contains characters outside the vocabulary: "
                + ", ".join(repr(ch) for ch in unknown)
            )
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        out = []
        for token in ids:
            if not isinstance(token, (int, np.integer)) or isinstance(token, bool):
                raise ValueError("token ids must be integers")
            if int(token) < 0 or int(token) >= len(self.itos):
                raise ValueError(f"token id {token} outside [0, {len(self.itos)})")
            out.append(self.itos[int(token)])
        return "".join(out)


@dataclass
class LMWindows:
    """Next-token windows: ``Y[i, t]`` is the token after ``X[i, t]``."""

    X: np.ndarray
    Y: np.ndarray
    doc_ids: np.ndarray
    block_size: int

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def validate(self, encoded_docs: list[list[int]] | tuple[list[int], ...]) -> None:
        if self.X.shape != self.Y.shape:
            raise ValueError("X and Y must have the same shape")
        if self.X.ndim != 2:
            raise ValueError("X and Y must be 2-D")
        if len(self.doc_ids) != len(self):
            raise ValueError("doc_ids must have one entry per window")
        if self.X.shape[1] != self.block_size:
            raise ValueError("window width does not match block_size")
        for i in range(len(self)):
            doc_id = int(self.doc_ids[i])
            if doc_id < 0 or doc_id >= len(encoded_docs):
                raise ValueError(f"window {i} has invalid document id {doc_id}")
            doc = list(encoded_docs[doc_id])
            # Find the unique start offset matching X, then verify Y is exactly +1.
            starts = [
                s for s in range(max(0, len(doc) - self.block_size))
                if doc[s:s + self.block_size] == list(self.X[i])
            ]
            if not starts:
                raise ValueError(f"window {i} input is not a slice of document {doc_id}")
            s = starts[0]
            expected = doc[s + 1:s + self.block_size + 1]
            if list(self.Y[i]) != expected:
                raise ValueError(f"window {i} target is not shifted by one token")


def window_documents(encoded_docs, block_size: int) -> LMWindows:
    """Cut each encoded document into overlapping ``(X, Y)`` next-token windows.

    For a document of length ``L`` and start offset ``s``::

        X = doc[s : s + block_size]
        Y = doc[s + 1 : s + block_size + 1]

    so every target is literally the next token.  Only starts where the target
    slice exists are used.
    """
    if (
        not isinstance(block_size, (int, np.integer))
        or isinstance(block_size, bool)
        or int(block_size) < 1
    ):
        raise ValueError("block_size must be >= 1")
    block_size = int(block_size)
    docs = [list(d) for d in encoded_docs]
    if not docs:
        raise ValueError("encoded_docs must not be empty")
    for d in docs:
        if any((not isinstance(t, (int, np.integer)) or isinstance(t, bool) or int(t) < 0) for t in d):
            raise ValueError("documents must contain non-negative integer token ids")

    xs, ys, ids = [], [], []
    for doc_id, doc in enumerate(docs):
        for start in range(0, len(doc) - block_size):
            xs.append(doc[start:start + block_size])
            ys.append(doc[start + 1:start + block_size + 1])
            ids.append(doc_id)
    if not xs:
        raise ValueError("no windows fit: every document must be at least block_size + 1 tokens")
    return LMWindows(
        X=np.asarray(xs, dtype=np.int64),
        Y=np.asarray(ys, dtype=np.int64),
        doc_ids=np.asarray(ids, dtype=np.int64),
        block_size=block_size,
    )


def split_by_document(windows: LMWindows, val_fraction: float = 0.2, *, seed: int = 0):
    """Group-aware split: whole documents go to train or validation, never both."""
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    unique = np.unique(windows.doc_ids)
    if len(unique) < 2:
        raise ValueError("need at least two documents for a train/validation split")
    n_val = int(round(len(unique) * float(val_fraction)))
    n_val = max(1, min(len(unique) - 1, n_val))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    val_docs = set(int(d) for d in shuffled[:n_val])
    val_mask = np.array([int(d) in val_docs for d in windows.doc_ids], dtype=bool)
    train_mask = ~val_mask

    def subset(mask):
        return LMWindows(
            X=windows.X[mask], Y=windows.Y[mask], doc_ids=windows.doc_ids[mask],
            block_size=windows.block_size,
        )

    return subset(train_mask), subset(val_mask)


# An original ten-document corpus.  Four short lines per document give enough
# context for overlapping windows while keeping training on a CPU fast.
CORPUS_DOCS: tuple[str, ...] = (
    "the cat sat on the mat.\nthe cat saw the dog.\nthe mat is on the floor.\n",
    "the dog sat on the log.\nthe dog saw the cat.\nthe log is on the floor.\n",
    "a cat ran to the mat.\na dog ran to the log.\nthe cat saw a dog.\n",
    "the cat sat on the log.\nthe dog sat on the mat.\na dog saw a cat.\n",
    "the mat is on the floor.\nthe log is on the floor.\nthe cat ran.\n",
    "a dog ran to the mat.\na cat ran to the log.\nthe dog ran.\n",
    "the cat saw the dog.\nthe dog saw the cat.\nthe mat sat on the cat.\n",
    "the log sat on the dog.\na cat saw a dog.\na dog saw a cat.\n",
    "the dog ran to the mat.\nthe cat ran to the log.\nthe mat is on the log.\n",
    "the cat sat on the mat.\nthe dog sat on the log.\nthe dog ran to the log.\n",
)


def split_corpus_documents(docs=CORPUS_DOCS, val_fraction: float = 0.2):
    """Return ``(train_docs, val_docs)`` by whole document; deterministic."""
    docs = list(docs)
    if len(docs) < 2:
        raise ValueError("need at least two documents")
    n_val = int(round(len(docs) * float(val_fraction)))
    n_val = max(1, min(len(docs) - 1, n_val))
    return docs[:-n_val], docs[-n_val:]

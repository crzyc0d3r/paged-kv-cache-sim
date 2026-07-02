"""Single-head scaled dot-product attention over a KV cache."""

from __future__ import annotations

import numpy as np

from .sequence import PagedSequence


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def attend(q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Attention for one query vector against cached K/V (decode step)."""
    scores = K @ q / np.sqrt(q.shape[-1])
    weights = softmax(scores)
    return weights @ V


def attend_paged(q: np.ndarray, seq: PagedSequence) -> np.ndarray:
    """Same computation, but K/V are gathered through the block table.

    The model never cares where blocks physically live — the block table
    resolves logical token positions to physical frames, exactly like a
    page table resolves virtual addresses.
    """
    K, V = seq.gather()
    return attend(q, K, V)

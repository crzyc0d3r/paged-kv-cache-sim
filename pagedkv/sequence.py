"""A sequence's view of the paged cache.

Each sequence owns a *block table*: an ordered list of physical block ids —
the analogue of a per-process page table. Appending a token writes K/V
vectors into the current tail block, allocating a new physical block only
when the tail fills up. `fork()` shares every block with a child sequence
(refcount++), and writes to shared blocks trigger copy-on-write.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .pool import BlockPool


class PagedSequence:
    def __init__(self, pool: BlockPool):
        self.pool = pool
        self.block_table: List[int] = []
        self.length = 0

    # ------------------------------------------------------------------
    def append(self, k_vec: np.ndarray, v_vec: np.ndarray) -> None:
        bs = self.pool.block_size
        slot = self.length % bs
        if slot == 0:
            # Tail block is full (or sequence is empty): map a new frame.
            self.block_table.append(self.pool.allocate())
        else:
            tail = self.block_table[-1]
            if self.pool.refcount[tail] > 1:
                # Copy-on-write: don't scribble on a block another
                # sequence is still reading.
                private = self.pool.copy_block(tail)
                self.pool.release(tail)
                self.block_table[-1] = private
        tail = self.block_table[-1]
        self.pool.k[tail, slot] = k_vec
        self.pool.v[tail, slot] = v_vec
        self.length += 1

    def append_many(self, K: np.ndarray, V: np.ndarray) -> None:
        for k_vec, v_vec in zip(K, V):
            self.append(k_vec, v_vec)

    # ------------------------------------------------------------------
    def fork(self) -> "PagedSequence":
        """Create a child sharing this sequence's entire prefix (zero copy)."""
        child = PagedSequence(self.pool)
        child.block_table = list(self.block_table)
        child.length = self.length
        for block in child.block_table:
            self.pool.retain(block)
        return child

    def free(self) -> None:
        for block in self.block_table:
            self.pool.release(block)
        self.block_table = []
        self.length = 0

    # ------------------------------------------------------------------
    def gather(self) -> Tuple[np.ndarray, np.ndarray]:
        """Materialize logically-contiguous K and V from scattered blocks."""
        bs = self.pool.block_size
        K = np.empty((self.length, self.pool.head_dim), dtype=np.float32)
        V = np.empty_like(K)
        for logical, block in enumerate(self.block_table):
            start = logical * bs
            stop = min(start + bs, self.length)
            n = stop - start
            K[start:stop] = self.pool.k[block, :n]
            V[start:stop] = self.pool.v[block, :n]
        return K, V

    @property
    def blocks_used(self) -> int:
        return len(self.block_table)

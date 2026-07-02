"""Physical block pool.

The pool owns all KV storage as fixed-size blocks scattered through one big
tensor — the analogue of physical page frames in an operating system. Blocks
are reference-counted so multiple sequences can map the same physical block
(shared prompt prefixes).
"""

from __future__ import annotations

import numpy as np


class OutOfBlocksError(RuntimeError):
    pass


class BlockPool:
    def __init__(self, num_blocks: int, block_size: int, head_dim: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.head_dim = head_dim
        # Physical storage: (frame, slot-in-frame, feature)
        self.k = np.zeros((num_blocks, block_size, head_dim), dtype=np.float32)
        self.v = np.zeros((num_blocks, block_size, head_dim), dtype=np.float32)
        self.refcount = np.zeros(num_blocks, dtype=np.int64)
        # LIFO free list — physical order of allocation is deliberately
        # arbitrary; sequences only see logical order via their block table.
        self._free = list(range(num_blocks - 1, -1, -1))

    # ------------------------------------------------------------------
    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocksError("block pool exhausted")
        block = self._free.pop()
        self.refcount[block] = 1
        return block

    def retain(self, block: int) -> None:
        assert self.refcount[block] > 0
        self.refcount[block] += 1

    def release(self, block: int) -> None:
        assert self.refcount[block] > 0
        self.refcount[block] -= 1
        if self.refcount[block] == 0:
            self._free.append(block)

    def copy_block(self, block: int) -> int:
        """Copy-on-write: give the caller a private copy of a shared block."""
        new = self.allocate()
        self.k[new] = self.k[block]
        self.v[new] = self.v[block]
        return new

    # ------------------------------------------------------------------
    @property
    def blocks_in_use(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def utilization(self) -> float:
        return self.blocks_in_use / self.num_blocks

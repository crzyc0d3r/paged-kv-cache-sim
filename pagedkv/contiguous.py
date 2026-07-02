"""Baseline: contiguous pre-allocation, the strategy paging replaces.

Traditional serving reserves one contiguous slab of `max_len` tokens per
request up front, because response length is unknown. This accounting model
tracks how much of that reservation is ever used, and how many requests fit
under a fixed memory budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class ContiguousAllocator:
    capacity_tokens: int
    max_len: int
    reserved: int = 0
    used: int = 0
    admitted: int = 0
    rejected: int = 0
    _slabs: List[int] = field(default_factory=list)

    def admit(self, actual_len: int) -> bool:
        """Try to admit a request. Reserves max_len regardless of how many
        tokens the request will actually produce."""
        if self.reserved + self.max_len > self.capacity_tokens:
            self.rejected += 1
            return False
        self.reserved += self.max_len
        self.used += actual_len
        self.admitted += 1
        self._slabs.append(actual_len)
        return True

    @property
    def utilization(self) -> float:
        return self.used / self.reserved if self.reserved else 0.0

    @property
    def internal_fragmentation(self) -> int:
        """Tokens reserved but never written."""
        return self.reserved - self.used

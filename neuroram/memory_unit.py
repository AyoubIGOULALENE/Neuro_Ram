"""NeuroRAM Memory Allocation Unit - Manages memory allocation, deallocation, and lifecycle."""

import time
import numpy as np
import random
import hashlib
from typing import Dict, Optional, Set, Any, List
from dataclasses import dataclass, field
from enum import Enum


class AllocationStrategy(Enum):
    DIRECT = "direct"
    ROUND_ROBIN = "round_robin"


class EvictionPolicy(Enum):
    LRU = "lru"
    LFU = "lfu"
    RANDOM = "random"


@dataclass
class MemoryBlock:
    address: int
    vector: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    last_accessed: float = 0.0
    access_count: int = 0
    is_valid: bool = True


class MemoryAllocator:
    """Manages memory allocation for NeuroRAM."""

    def __init__(self, memory_size: int, slot_dim: int, strategy: AllocationStrategy = AllocationStrategy.DIRECT, eviction: EvictionPolicy = EvictionPolicy.LRU):
        self.memory_size = memory_size
        self.slot_dim = slot_dim
        self.strategy = strategy
        self.eviction_policy = eviction
        self._allocated: Set[int] = set()
        self._key_to_addr: Dict[str, int] = {}
        self._addr_to_key: Dict[int, str] = {}
        self._key_to_meta: Dict[str, Dict] = {}
        self._last_access: Dict[int, float] = {}
        self._access_counts: Dict[int, int] = {}
        self._rr_counter = 0

    def allocate(self, key: str, vector: np.ndarray, metadata: Optional[Dict] = None) -> int:
        if key in self._key_to_addr:
            addr = self._key_to_addr[key]
            self._update_access(addr)
            return addr
        address = self._find_allocation_address(key)
        self._allocated.add(address)
        self._key_to_addr[key] = address
        self._addr_to_key[address] = key
        self._key_to_meta[key] = metadata or {}
        self._last_access[address] = time.time()
        self._access_counts[address] = 0
        return address

    def _find_allocation_address(self, key: str) -> int:
        if self.strategy == AllocationStrategy.DIRECT:
            hash_val = int(hashlib.sha256(key.encode()).hexdigest(), 16)
            addr = hash_val % self.memory_size
            if addr not in self._allocated:
                return addr
        if self.strategy == AllocationStrategy.ROUND_ROBIN:
            for i in range(self.memory_size):
                addr = (self._rr_counter + i) % self.memory_size
                if addr not in self._allocated:
                    self._rr_counter = (addr + 1) % self.memory_size
                    return addr
        for addr in range(self.memory_size):
            if addr not in self._allocated:
                return addr
        raise ValueError("Memory is full")

    def _update_access(self, addr: int) -> None:
        self._last_access[addr] = time.time()
        self._access_counts[addr] = self._access_counts.get(addr, 0) + 1

    def deallocate(self, key: str) -> bool:
        if key not in self._key_to_addr:
            return False
        addr = self._key_to_addr[key]
        self._allocated.discard(addr)
        self._key_to_addr.pop(key, None)
        self._addr_to_key.pop(addr, None)
        self._key_to_meta.pop(key, None)
        self._last_access.pop(addr, None)
        self._access_counts.pop(addr, None)
        return True

    def evict(self) -> Optional[int]:
        if not self._allocated:
            return None
        allocated_list = list(self._allocated)
        if self.eviction_policy == EvictionPolicy.LRU:
            if not self._last_access:
                return allocated_list[0]
            return min(allocated_list, key=lambda a: self._last_access.get(a, 0))
        elif self.eviction_policy == EvictionPolicy.LFU:
            return min(allocated_list, key=lambda a: self._access_counts.get(a, 0))
        elif self.eviction_policy == EvictionPolicy.RANDOM:
            return random.choice(allocated_list)
        else:
            return allocated_list[0]

    def get_memory_usage(self) -> Dict[str, Any]:
        return {"total": self.memory_size, "allocated": len(self._allocated), "utilization": len(self._allocated) / self.memory_size if self.memory_size > 0 else 0}

    def get_key_address(self, key: str) -> Optional[int]:
        return self._key_to_addr.get(key)

    def get_all_addresses(self) -> List[int]:
        return list(self._allocated)

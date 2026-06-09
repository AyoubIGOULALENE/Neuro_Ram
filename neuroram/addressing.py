"""
NeuroRAM Addressing Mechanism

Handles:
1. Hash function for generating unique addresses from knowledge vectors
2. Collision resolution with probe sequences
3. Address space management
4. Soft addressing (differentiable memory access)

Address Space: 2^48 addresses (281 trillion)
"""

import hashlib
import struct
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Dict


# Address space configuration
ADDRESS_BITS = 48
MAX_ADDRESS = 2 ** ADDRESS_BITS  # 281,474,976,710


class KnowledgeHasher:
    """
    Generates unique memory addresses from knowledge vectors or text.
    Uses double-hash scheme for collision resolution.
    """

    def __init__(self, address_bits: int = ADDRESS_BITS):
        self.address_bits = address_bits
        self.max_address = 2 ** address_bits

    def vector_to_address(self, vector: torch.Tensor) -> int:
        """Convert a knowledge embedding vector to a memory address."""
        if isinstance(vector, np.ndarray):
            vector = torch.from_numpy(vector)
        data = vector.cpu().detach().float().numpy().tobytes()
        hash1 = hashlib.sha256(data).digest()
        addr = struct.unpack('<Q', hash1[:8])[0] % self.max_address
        return int(addr)

    def text_to_address(self, text: str) -> int:
        """Convert text directly to a memory address."""
        data = text.encode('utf-8')
        hash1 = hashlib.sha256(data).digest()
        addr = struct.unpack('<Q', hash1[:8])[0] % self.max_address
        return int(addr) & 0xFFFFFFFF

    def hash_address(self, text: str) -> int:
        """Alias for text_to_address for compatibility."""
        return self.text_to_address(text)

    def double_hash(self, vector: torch.Tensor) -> Tuple[int, int]:
        """
        Generate two independent hashes for probe-based collision resolution.
        Returns (primary_address, probe_step).
        """
        if isinstance(vector, np.ndarray):
            vector = torch.from_numpy(vector)
        data = vector.cpu().detach().float().numpy().tobytes()

        hash1 = hashlib.sha256(b"primary_" + data).digest()
        hash2 = hashlib.sha256(b"secondary_" + data).digest()

        addr1 = struct.unpack('<Q', hash1[:8])[0] % self.max_address
        # Probe step must be odd and non-zero for full table traversal
        step = (struct.unpack('<Q', hash2[:8])[0] % (self.max_address // 2)) * 2 + 1
        return int(addr1), int(step)

    def probe_sequence(
        self, primary_addr: int, step: int, probe_num: int
    ) -> int:
        """Generate probe sequence address for linear probing."""
        return (primary_addr + probe_num * step) % self.max_address


class CollisionResolver:
    """
    Handles hash collisions using probabilistic slot allocation
    with resolved chaining and similarity-based fallback.
    """

    def __init__(
        self,
        max_chain_length: int = 4,
        hasher: Optional[KnowledgeHasher] = None,
    ):
        self.max_chain = max_chain_length
        self.hasher = hasher or KnowledgeHasher()
        # Track which addresses are occupied: address -> knowledge_vector
        self._slots: Dict[int, torch.Tensor] = {}

    def allocate(
        self, knowledge_vector: torch.Tensor
    ) -> Optional[List[int]]:
        """
        Allocate a memory slot for a knowledge vector.
        Returns list of probe addresses tried, or None if full.
        """
        primary, step = self.hasher.double_hash(knowledge_vector)

        # Try each probe position
        for i in range(self.max_chain):
            addr = self.hasher.probe_sequence(primary, step, i)
            if addr not in self._slots:
                self._slots[addr] = knowledge_vector.clone()
                return [
                    self.hasher.probe_sequence(primary, step, j)
                    for j in range(i + 1)
                ]

        # All slots full - return None (caller should use similarity match)
        return None

    def find_similar(
        self,
        query_vector: torch.Tensor,
        top_k: int = 3,
        threshold: float = 0.7,
    ) -> List[Tuple[int, float]]:
        """
        Find most similar known vectors when direct allocation fails.
        Returns list of (address, similarity) tuples above threshold.
        """
        similarities = []
        for addr, stored_vec in self._slots.items():
            sim = F.cosine_similarity(
                query_vector.unsqueeze(0),
                stored_vec.unsqueeze(0),
                eps=1e-8,
            ).item()
            if sim >= threshold:
                similarities.append((addr, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def update(self, address: int, knowledge_vector: torch.Tensor):
        """Update or insert a knowledge vector at a specific address."""
        self._slots[address] = knowledge_vector.clone()

    def remove(self, address: int) -> bool:
        """Remove a knowledge vector at a specific address."""
        if address in self._slots:
            del self._slots[address]
            return True
        return False

    def get(self, address: int) -> Optional[torch.Tensor]:
        """Retrieve knowledge vector at a specific address."""
        return self._slots.get(address)

    def size(self) -> int:
        return len(self._slots)

    def clear(self):
        self._slots.clear()


class SoftAddressingModule(nn.Module):
    """
    Differentiable memory access using attention-based addressing.
    Instead of hard address lookup, uses soft/weighted memory access.

    This makes memory access differentiable and enables
    gradient-based training through the memory system.
    """

    def __init__(
        self,
        memory_size: int,
        memory_dim: int,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.memory_size = memory_size
        self.memory_dim = memory_dim
        self.temperature = temperature

        # Learnable memory matrix: each row is a memory slot
        self.memory = nn.Parameter(
            torch.randn(memory_size, memory_dim) * 0.02
        )

        # Initialization
        nn.init.normal_(self.memory, mean=0, std=0.02)

    def forward(
        self, query: torch.Tensor, keys: torch.Tensor, top_k: int = 4
    ) -> torch.Tensor:
        """
        Soft addressing: retrieve from memory using attention.

        Args:
            query: Query embedding [batch, query_dim]
            keys: Key embeddings from Index Weight [batch, num_addresses, key_dim]
            top_k: Number of memory slots to attend to per query

        Returns:
            Retrieved memory content [batch, memory_dim]
        """
        # Compute attention scores between query and memory slots
        sim = torch.matmul(query, self.memory.t()) / self.temperature

        # Softmax over memory slots
        weights = F.softmax(sim, dim=-1)

        # Optional: sparse attention - zero out low-weight slots
        if top_k < self.memory_size:
            top_values, top_indices = torch.topk(weights, top_k, dim=-1)
            sparse_weights = torch.zeros_like(weights)
            sparse_weights.scatter_(-1, top_indices, top_values)
            weights = sparse_weights

        # Weighted sum of memory slots
        retrieved = torch.matmul(weights, self.memory)
        return retrieved

    def write(
        self, address: int, content: torch.Tensor, strength: float = 1.0
    ):
        """Write content to a specific memory address with decay."""
        with torch.no_grad():
            self.memory[address] = (
                strength * content
                + (1 - strength) * self.memory[address]
            )

    def read(self, address: int) -> torch.Tensor:
        """Read content from a specific memory address."""
        return self.memory[address]

    def read_batch(
        self, addresses: List[int]
    ) -> torch.Tensor:
        """Read multiple memory addresses at once."""
        return self.memory[torch.tensor(addresses)]


class HierarchicalMemory:
    """
    Two-level memory hierarchy:
    - L1: Hot cache (fast, frequently accessed, ~10K slots)
    - L2: Cold storage (larger, slower, ~10M slots)
    
    Index Weight learns which level to query for each address.
    """

    def __init__(
        self,
        l1_size: int = 10_000,
        l2_size: int = 10_000_000,
        memory_dim: int = 4096,
        device: str = "cpu",
    ):
        self.memory_dim = memory_dim
        self.device = device
        
        # L1: Fast cache (simulated with dict for flexibility)
        self.l1_cache: Dict[int, torch.Tensor] = {}
        self.l1_sizes: int = l1_size
        self.l1_access_count: Dict[int, int] = {}
        
        # L2: Cold storage (simulated)
        self.l2_store: Dict[int, torch.Tensor] = {}
        
        # Access tracking for LRU eviction
        self._l1_timestamps: Dict[int, float] = {}
        self._current_time = 0.0

    def access(self, address: int, content: Optional[torch.Tensor] = None) \
        -> Tuple[torch.Tensor, str]:
        """
        Access hierarchical memory.
        
        Args:
            address: Memory address
            content: Optional content to write
            
        Returns:
            (memory_content, level) where level is 'L1', 'L2', or 'miss'
        """
        self._current_time += 1
        
        if content is not None:
            # Write path
            self._write(address, content)
            return content, "L1"
        
        # Read path
        # Check L1 first
        if address in self.l1_cache:
            self.l1_access_count[address] = (
                self.l1_access_count.get(address, 0) + 1
            )
            self._l1_timestamps[address] = self._current_time
            return self.l1_cache[address], "L1"
        
        # Check L2
        if address in self.l2_store:
            # Promote to L1 (cache warming)
            self._promote_to_l1(address, self.l2_store[address])
            return self.l2_store[address], "L2"
        
        # Miss - return zero vector
        return torch.zeros(self.memory_dim, device=self.device), "miss"

    def _write(self, address: int, content: torch.Tensor):
        """Write content, promoting to L1 if needed."""
        self.l1_cache[address] = content.clone()
        self.l1_access_count[address] = 0
        self._l1_timestamps[address] = self._current_time
        self._evict_if_needed()

    def _promote_to_l1(self, address: int, content: torch.Tensor):
        """Promote L2 content to L1 cache."""
        if len(self.l1_cache) < self.l1_size:
            self.l1_cache[address] = content.clone()
            self.l1_access_count[address] = 0
            self._l1_timestamps[address] = self._current_time
        else:
            # Update existing L1 entry
            self.l1_cache[address] = content.clone()
            self.l1_access_count[address] = 0
            self._l1_timestamps[address] = self._current_time

    def _evict_if_needed(self):
        """Evict least recently used entry from L1 if full."""
        if len(self.l1_cache) <= self.l1_size:
            return
        
        # Find LRU entry
        lru_addr = min(
            self._l1_timestamps,
            key=self._l1_timestamps.get
        )
        
        # Demote to L2 (keep in L2, remove from L1)
        if lru_addr not in self.l2_store:
            self.l2_store[lru_addr] = self.l1_cache.pop(lru_addr)
        else:
            del self.l1_cache[lru_addr]
        
        del self.l1_access_count[lru_addr]
        del self._l1_timestamps[lru_addr]

    def size_l1(self) -> int:
        return len(self.l1_cache)

    def size_l2(self) -> int:
        return len(self.l2_store)

    def clear(self):
        self.l1_cache.clear()
        self.l2_store.clear()
        self.l1_access_count.clear()
        self._l1_timestamps.clear()


# Convenience function for quick address generation
def quick_address(text: str) -> int:
    """Generate a quick address from text for prototyping."""
    hasher = KnowledgeHasher()
    return hasher.text_to_address(text)


# Alias for compatibility with full_weight.py
HASH_BITS = ADDRESS_BITS

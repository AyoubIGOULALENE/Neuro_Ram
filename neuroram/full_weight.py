"""
NeuroRAM Full Weight - Neural RAM Storage

Massive addressable memory where each piece of knowledge is stored at
a unique, fixed address. Retrieval is a direct memory read (no computation
through layers).
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from neuroram.addressing import KnowledgeHasher


@dataclass
class RetrievalResult:
    """Result of reading from the Neural RAM."""
    addresses: List[int]
    weight_vectors: List[np.ndarray]

    def to_tensor(self, device: str = "cpu") -> torch.Tensor:
        if not self.weight_vectors:
            return torch.zeros(0, dtype=torch.float32, device=device)
        return torch.tensor(np.stack(self.weight_vectors), dtype=torch.float32, device=device)


class FullWeight(nn.Module):
    """
    Full Weight (Neural RAM) - massive addressable memory storage.
    Each address maps to a fixed-size memory slot. Retrieval is O(1).
    
    This implements a neural Random Access Memory (RAM) system where:
    - Knowledge is stored as vectors at specific addresses
    - Reading is a direct memory access (no layer computation)
    - Writing updates memory at given addresses
    - Memory is learnable via gradient descent
    """

    def __init__(self, memory_size: int = 2**20, slot_dim: int = 256):
        super().__init__()
        self.memory_size = memory_size
        self.slot_dim = slot_dim
        self.hasher = KnowledgeHasher()
        # Learnable memory matrix - each row is a memory slot
        self.memory = nn.Parameter(torch.randn(memory_size, slot_dim) * 0.01, requires_grad=True)
        self.register_buffer('_initialized', torch.zeros(memory_size, dtype=torch.bool))
        self.register_buffer('_access_counts', torch.zeros(memory_size, dtype=torch.long))

    def get_address_space_info(self) -> Dict[str, int]:
        """Get information about the address space."""
        return {
            "memory_size": self.memory_size,
            "slot_dim": self.slot_dim,
            "total_bytes": self.memory_size * self.slot_dim * 4,
            "total_mb": self.memory_size * self.slot_dim * 4 / (1024 * 1024),
        }

    def read(self, addresses: List[int], device: str = "cpu") -> RetrievalResult:
        """
        Read memory vectors at the given addresses.
        
        Args:
            addresses: List of memory addresses to read from
            device: Target device for the output tensor
            
        Returns:
            RetrievalResult with addresses and weight vectors
        """
        valid_addrs, valid_vecs = [], []
        with torch.no_grad():
            for addr in addresses:
                addr = int(addr % self.memory_size)
                vec = self.memory[addr].cpu().numpy().copy()
                self._access_counts[addr] += 1
                valid_addrs.append(addr)
                valid_vecs.append(vec)
        return RetrievalResult(addresses=valid_addrs, weight_vectors=valid_vecs)

    def read_batched(self, addresses: List[int], device: str = "cpu") -> RetrievalResult:
        """
        Batched read for better performance with many addresses.
        """
        valid_addrs = []
        device_tensor = torch.zeros(len(addresses), self.slot_dim, dtype=self.memory.dtype, device=device)
        
        addr_to_idx = {}
        for i, addr in enumerate(addresses):
            addr = int(addr % self.memory_size)
            if addr not in addr_to_idx:
                addr_to_idx[addr] = []
            addr_to_idx[addr].append(i)
        
        for addr, indices in addr_to_idx.items():
            with torch.no_grad():
                vec = self.memory[addr].to(device)
            device_tensor[indices] = vec
            self._access_counts[addr] += len(indices)
            valid_addrs.append(addr)
        
        return RetrievalResult(addresses=valid_addrs, weight_vectors=[])

    def write(self, address: int, vector: np.ndarray) -> None:
        """
        Write a vector to a specific memory address.
        
        Args:
            address: Memory address to write to
            vector: Numpy array of the vector to store
        """
        address = int(address % self.memory_size)
        with torch.no_grad():
            self.memory[address] = torch.tensor(vector, dtype=self.memory.dtype)
            self._initialized[address] = True

    def write_batch(self, addresses: List[int], vectors: List[np.ndarray]) -> None:
        """
        Write multiple vectors to multiple addresses efficiently.
        
        Args:
            addresses: List of memory addresses
            vectors: List of numpy arrays (one per address)
        """
        addr_list = [int(a % self.memory_size) for a in addresses]
        tensor_list = [torch.tensor(v, dtype=self.memory.dtype) for v in vectors]
        combined = torch.stack(tensor_list)
        with torch.no_grad():
            self.memory[addr_list] = combined
            for addr in addr_list:
                self._initialized[addr] = True

    def store_knowledge(self, text: str, vector: np.ndarray) -> int:
        """
        Hash text to an address and store the vector.
        
        Args:
            text: Text content to hash for addressing
            vector: Vector to store at the hashed address
            
        Returns:
            The address where the vector was stored
        """
        address = self.hasher.hash_address(text)
        self.write(address, vector)
        return address

    def retrieve_knowledge(self, text: str) -> Tuple[int, np.ndarray]:
        """
        Hash text to an address and retrieve the stored vector.
        
        Args:
            text: Text to hash for addressing
            
        Returns:
            Tuple of (address, retrieved_vector)
        """
        address = self.hasher.hash_address(text)
        result = self.read([address])
        if result.weight_vectors:
            return address, result.weight_vectors[0]
        return address, np.zeros(self.slot_dim)

    def forget(self, address: int) -> None:
        """
        Clear a memory slot.
        
        Args:
            address: Address to forget
        """
        address = int(address % self.memory_size)
        with torch.no_grad():
            self.memory[address] = torch.zeros(self.slot_dim, dtype=self.memory.dtype)
            self._initialized[address] = False

    def retrieve_similar(self, query_vector: np.ndarray, top_k: int = 5, device: str = "cpu") -> List[Tuple[int, float]]:
        """
        Find the most similar memory slots to a query vector using cosine similarity.
        
        Args:
            query_vector: Query vector to compare against memory
            top_k: Number of top similar results to return
            device: Device to compute on
            
        Returns:
            List of (address, similarity_score) tuples sorted by similarity
        """
        query = torch.tensor(query_vector, dtype=self.memory.dtype, device=device)
        memory_dev = self.memory.to(device)
        similarities = nn.functional.cosine_similarity(query.unsqueeze(0), memory_dev)
        top_indices = torch.topk(similarities, min(top_k, self.memory_size)).indices
        results = [(int(idx.item()), similarities[idx].item()) for idx in top_indices]
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def memory_stats(self) -> Dict[str, any]:
        """Get memory usage statistics."""
        initialized_count = int(self._initialized.sum().item())
        total_accesses = int(self._access_counts.sum().item())
        return {
            "memory_size": self.memory_size,
            "slot_dim": self.slot_dim,
            "initialized_slots": initialized_count,
            "utilization": initialized_count / self.memory_size,
            "total_accesses": total_accesses,
        }

    def forward(self, addresses: List[int], device: str = "cpu") -> torch.Tensor:
        """
        Forward pass: read from memory and return concatenated vectors.
        
        Args:
            addresses: List of memory addresses to read
            device: Device to compute on
            
        Returns:
            Concatenated memory vectors
        """
        result = self.read(addresses, device)
        return result.to_tensor(device)

    def save_state(self, path: str) -> None:
        """
        Save memory state to file.
        
        Args:
            path: File path to save to
        """
        torch.save({
            'memory': self.memory.cpu(),
            'initialized': self._initialized.cpu(),
            'access_counts': self._access_counts.cpu(),
        }, path)

    def load_state(self, path: str) -> None:
        """
        Load memory state from file.
        
        Args:
            path: File path to load from
        """
        state = torch.load(path, map_location='cpu')
        self.memory.data = state['memory']
        self._initialized.data = state['initialized']
        self._access_counts.data = state['access_counts']

    def reset_memory(self) -> None:
        """Reset all memory slots to random initialization."""
        with torch.no_grad():
            self.memory.data = torch.randn_like(self.memory) * 0.01
            self._initialized.fill_(0)
            self._access_counts.fill_(0)
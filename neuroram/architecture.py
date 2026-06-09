"""NeuroRAM Core Architecture - Ties all Neural RAM components together."""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from neuroram.addressing import KnowledgeHasher
from neuroram.full_weight import FullWeight, RetrievalResult
from neuroram.index_weight import IndexWeight
from neuroram.memory_unit import MemoryAllocator, AllocationStrategy, EvictionPolicy

@dataclass
class NeuroRAMConfig:
    memory_size: int = 2**16
    slot_dim: int = 256
    embedding_dim: int = 768
    use_index_memory: bool = True
    allocation_strategy: str = "direct"
    eviction_policy: str = "lru"
    max_retrieval_addresses: int = 10
    similarity_threshold: float = 0.5
    device: str = "cpu"

class NeuroRAM(nn.Module):
    """NeuroRAM - Neural Random Access Memory system."""
    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = NeuroRAMConfig()
        self.config = config
        self.device = torch.device(config.device)
        self.hasher = KnowledgeHasher()
        if config.use_index_memory:
            # IndexWeight is the router; FullWeight is the actual memory store
            self.router = IndexWeight(
                vocab_size=config.slot_dim,  # simplified vocab: use slot_dim as embedding dim
                embed_dim=config.embedding_dim,
                num_heads=4,
                num_layers=2,
                num_addresses=config.max_retrieval_addresses,
                max_length=512,
            )
            self.memory = FullWeight(memory_size=config.memory_size, slot_dim=config.slot_dim)
        else:
            self.memory = FullWeight(memory_size=config.memory_size, slot_dim=config.slot_dim)
            self.router = None
        self.memory = self.memory.to(self.device)
        try:
            alloc_strategy = AllocationStrategy[config.allocation_strategy.upper()]
        except (ValueError, AttributeError):
            alloc_strategy = AllocationStrategy.DIRECT
        try:
            eviction_pol = EvictionPolicy[config.eviction_policy.upper()]
        except (ValueError, AttributeError):
            eviction_pol = EvictionPolicy.LRU
        self.allocator = MemoryAllocator(memory_size=config.memory_size, slot_dim=config.slot_dim, strategy=alloc_strategy, eviction=eviction_pol)
        if config.embedding_dim != config.slot_dim:
            self.embedding_proj = nn.Linear(config.embedding_dim, config.slot_dim)
        else:
            self.embedding_proj = nn.Linear(config.slot_dim, config.slot_dim)
        self.retrieve_proj = nn.Linear(config.slot_dim, config.slot_dim)
        self.vocab_size = 32000  # Qwen3 vocab size
        self.decoder_head = nn.Linear(config.slot_dim, self.vocab_size)
        self.to(self.device)

    def store(self, key, vector, metadata=None):
        """Store a vector in memory with a unique key."""
        if isinstance(vector, torch.Tensor):
            vector = vector.cpu().numpy()
        address = self.allocator.allocate(key, vector, metadata)
        torch_vec = torch.tensor(vector, dtype=torch.float32, device=self.device)
        torch_vec = self.embedding_proj(torch_vec).detach().cpu()
        if hasattr(self.memory, 'write'):
            self.memory.write(address, torch_vec.numpy())
        elif hasattr(self.memory, 'insert'):
            self.memory.insert(key, vector)
        return address

    def retrieve(self, key, top_k=None):
        """Retrieve a vector by key."""
        if top_k is None:
            top_k = self.config.max_retrieval_addresses
        addr = self.allocator.get_key_address(key)
        if addr is None:
            addr = self.hasher.hash_address(key) % self.config.memory_size
        if hasattr(self.memory, 'read'):
            result = self.memory.read([addr], device=self.device.type)
            if result.weight_vectors:
                vec = torch.tensor(result.weight_vectors[0], dtype=torch.float32, device=self.device)
                if hasattr(self, 'retrieve_proj'):
                    vec = self.retrieve_proj(vec)
                return vec.detach().cpu().numpy()
        return None

    def retrieve_torch(self, key):
        """Retrieve a vector as a torch tensor with grad support for training."""
        addr = self.allocator.get_key_address(key)
        if addr is None:
            addr = self.hasher.hash_address(key) % self.config.memory_size
        if hasattr(self.memory, 'read'):
            result = self.memory.read([addr], device=self.device.type)
            if result.weight_vectors:
                vec = torch.tensor(result.weight_vectors[0], dtype=torch.float32, device=self.device)
                if hasattr(self, 'retrieve_proj'):
                    vec = self.retrieve_proj(vec)
                return vec.clone()
        return None

    def retrieve_similar(self, query_vector, top_k=5):
        """Find similar vectors in memory."""
        if isinstance(query_vector, torch.Tensor):
            query_vector = query_vector.cpu().numpy()
        if hasattr(self.memory, 'retrieve_similar'):
            return self.memory.retrieve_similar(query_vector, top_k, device=self.device.type)
        return []

    def forget(self, key):
        """Remove a key from memory."""
        addr = self.allocator.get_key_address(key)
        result = self.allocator.deallocate(key)
        hash_addr = self.hasher.hash_address(key) % self.config.memory_size
        clear_addrs = [a for a in [addr, hash_addr] if a is not None]
        if clear_addrs and hasattr(self.memory, 'forget'):
            for a in clear_addrs:
                self.memory.forget(a)
        return result

    def memory_stats(self):
        """Get memory statistics."""
        stats = self.allocator.get_memory_usage()
        if hasattr(self.memory, 'memory_stats'):
            stats.update(self.memory.memory_stats())
        return stats

    def forward(self, keys, **kwargs):
        """Forward pass: retrieve vectors for given keys."""
        results = []
        for key in keys:
            vec = self.retrieve(key)
            if vec is not None:
                results.append(vec)
        if results:
            return np.stack(results)
        return np.zeros((len(keys), self.config.slot_dim))

    def save(self, path):
        """Save NeuroRAM state."""
        torch.save({
            'memory_state': self.memory.state_dict() if hasattr(self.memory, 'state_dict') else None,
            'config': self.config,
        }, path)

    def load(self, path):
        """Load NeuroRAM state."""
        state = torch.load(path, map_location=self.device)
        if hasattr(self.memory, 'load_state_dict') and state.get('memory_state'):
            self.memory.load_state_dict(state['memory_state'])

    def decode(self, vector: np.ndarray, top_k: int = 10) -> str:
        """Convert a retrieved vector to text tokens."""
        vec = torch.tensor(vector, dtype=torch.float32, device=self.device)
        vec = self.retrieve_proj(vec)
        logits = self.decoder_head(vec)
        top_indices = torch.topk(logits, top_k).indices.tolist()
        
        # Convert indices to readable text using simple mapping
        tokens = []
        for idx in top_indices:
            # Map index to printable ASCII range
            char_code = (idx % 95) + 32
            tokens.append(chr(char_code))
        
        return "".join(tokens)
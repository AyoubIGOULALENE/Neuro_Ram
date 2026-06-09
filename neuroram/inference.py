"""NeuroRAM Inference utilities."""
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from neuroram.architecture import NeuroRAM

class NeuroRAMInference:
    """Inference utilities for NeuroRAM."""
    def __init__(self, model: NeuroRAM):
        self.model = model
        self.model.eval()

    def batch_retrieve(self, keys: List[str]) -> np.ndarray:
        """Retrieve vectors for multiple keys at once."""
        results = []
        for key in keys:
            vec = self.model.retrieve(key)
            if vec is not None:
                results.append(vec)
            else:
                results.append(np.zeros(self.model.config.slot_dim))
        return np.stack(results)

    def batch_retrieve_similar(self, query_vectors: np.ndarray, top_k: int = 5) -> List[List[Dict]]:
        """Find similar vectors for multiple queries."""
        results = []
        for query in query_vectors:
            sim_results = self.model.retrieve_similar(query, top_k)
            results.append(sim_results)
        return results

    def store_batch(self, keys: List[str], vectors: np.ndarray):
        """Store multiple vectors in memory."""
        for key, vector in zip(keys, vectors):
            self.model.store(key, vector)

    def similarity_matrix(self, vectors_a: np.ndarray, vectors_b: np.ndarray) -> np.ndarray:
        """Compute pairwise cosine similarity between two sets of vectors."""
        def normalize(v):
            norm = np.linalg.norm(v, axis=1, keepdims=True)
            norm = np.where(norm == 0, 1.0, norm)
            return v / norm
        a_norm = normalize(vectors_a)
        b_norm = normalize(vectors_b)
        return np.dot(a_norm, b_norm.T)

    def get_memory_summary(self) -> Dict:
        """Get a summary of current memory state."""
        stats = self.model.memory_stats()
        return stats
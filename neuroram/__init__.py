"""NeuroRAM - Neural Random Access Memory system for AI/LLM applications."""
__version__ = "0.1.0"

from neuroram.architecture import NeuroRAM, NeuroRAMConfig
from neuroram.addressing import KnowledgeHasher
from neuroram.memory_unit import MemoryAllocator, AllocationStrategy, EvictionPolicy
from neuroram.trainer import NeuroRAMTrainer, TrainingDataset
from neuroram.inference import NeuroRAMInference

__all__ = [
    "NeuroRAM",
    "NeuroRAMConfig",
    "KnowledgeHasher",
    "IndexWeight",
    "FullWeight",
    "MemoryAllocator",
    "AllocationStrategy",
    "EvictionPolicy",
    "NeuroRAMTrainer",
    "TrainingDataset",
    "NeuroRAMInference",
    "IndexRetrievalResult",
    "FullRetrievalResult",
]
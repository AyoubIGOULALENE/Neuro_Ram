"""Tests for NeuroRAM components."""
import unittest
import numpy as np
import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from neuroram.architecture import NeuroRAM, NeuroRAMConfig
from neuroram.addressing import KnowledgeHasher
from neuroram.full_weight import FullWeight
from neuroram.memory_unit import MemoryAllocator, AllocationStrategy, EvictionPolicy
from neuroram.trainer import NeuroRAMTrainer, TrainingDataset
from neuroram.inference import NeuroRAMInference


class TestKnowledgeHasher(unittest.TestCase):
    def test_hash_consistency(self):
        hasher = KnowledgeHasher()
        h1 = hasher.hash_address("test_key")
        h2 = hasher.hash_address("test_key")
        self.assertEqual(h1, h2)

    def test_different_keys_different_hashes(self):
        hasher = KnowledgeHasher()
        h1 = hasher.hash_address("key1")
        h2 = hasher.hash_address("key2")
        self.assertNotEqual(h1, h2)

    def test_hash_range(self):
        hasher = KnowledgeHasher()
        for i in range(100):
            h = hasher.hash_address(f"key_{i}")
            self.assertGreaterEqual(h, 0)
            self.assertLess(h, 2**32)


class TestMemoryAllocator(unittest.TestCase):
    def test_allocate_and_deallocate(self):
        allocator = MemoryAllocator(1000, 256)
        addr = allocator.allocate("key1", np.random.randn(256))
        self.assertIsNotNone(addr)
        self.assertTrue(allocator.deallocate("key1"))

    def test_allocate_duplicate_key(self):
        allocator = MemoryAllocator(1000, 256)
        addr1 = allocator.allocate("key1", np.random.randn(256))
        addr2 = allocator.allocate("key1", np.random.randn(256))
        self.assertEqual(addr1, addr2)

    def test_memory_full(self):
        allocator = MemoryAllocator(2, 256)
        a1 = allocator.allocate("k1", np.random.randn(256))
        a2 = allocator.allocate("k2", np.random.randn(256))
        with self.assertRaises(ValueError):
            allocator.allocate("k3", np.random.randn(256))

    def test_eviction_lru(self):
        allocator = MemoryAllocator(3, 256, eviction=EvictionPolicy.LRU)
        allocator.allocate("k1", np.random.randn(256))
        allocator.allocate("k2", np.random.randn(256))
        allocator.allocate("k3", np.random.randn(256))
        evicted = allocator.evict()
        self.assertIsNotNone(evicted)

    def test_memory_usage(self):
        allocator = MemoryAllocator(100, 256)
        stats = allocator.get_memory_usage()
        self.assertEqual(stats["total"], 100)
        self.assertEqual(stats["allocated"], 0)


class TestFullWeight(unittest.TestCase):
    def test_init(self):
        mem = FullWeight(1000, 256)
        self.assertEqual(mem.memory_size, 1000)

    def test_store_knowledge(self):
        mem = FullWeight(1000, 256)
        vec = np.random.randn(256)
        addr = mem.store_knowledge("key1", vec)
        self.assertIsNotNone(addr)


class TestNeuroRAM(unittest.TestCase):
    def setUp(self):
        self.config = NeuroRAMConfig(memory_size=256, slot_dim=64, embedding_dim=64, device="cpu")
        self.model = NeuroRAM(self.config)

    def test_init(self):
        self.assertIsNotNone(self.model)

    def test_store_and_retrieve(self):
        vec = np.random.randn(64).astype(np.float32)
        addr = self.model.store("test_key", vec)
        self.assertIsNotNone(addr)
        retrieved = self.model.retrieve("test_key")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.shape, (64,))

    def test_forget(self):
        vec = np.random.randn(64).astype(np.float32)
        addr = self.model.store("forget_key", vec)
        self.assertIsNotNone(addr)
        self.assertTrue(self.model.forget("forget_key"))
        retrieved = self.model.retrieve("forget_key")
        if retrieved is not None:
            np.testing.assert_array_less(np.abs(retrieved), 0.15)

    def test_memory_stats(self):
        vec = np.random.randn(64).astype(np.float32)
        self.model.store("stats_key", vec)
        stats = self.model.memory_stats()
        self.assertIn("allocated", stats)


class TestTrainer(unittest.TestCase):
    def setUp(self):
        self.config = NeuroRAMConfig(memory_size=256, slot_dim=64, embedding_dim=64, device="cpu")
        self.model = NeuroRAM(self.config)
        self.trainer = NeuroRAMTrainer(self.model, lr=0.001)

    def test_trainer_init(self):
        self.assertIsNotNone(self.trainer)

    def test_train_step(self):
        vec = np.random.randn(64).astype(np.float32)
        self.model.store("train_key", vec)
        loss = self.trainer.train_step(["train_key"], vec)
        self.assertIsInstance(loss, float)


class TestInference(unittest.TestCase):
    def setUp(self):
        self.config = NeuroRAMConfig(memory_size=256, slot_dim=64, embedding_dim=64, device="cpu")
        self.model = NeuroRAM(self.config)
        self.inference = NeuroRAMInference(self.model)

    def test_batch_retrieve(self):
        self.model.store("k1", np.random.randn(64).astype(np.float32))
        self.model.store("k2", np.random.randn(64).astype(np.float32))
        result = self.inference.batch_retrieve(["k1", "k2"])
        self.assertEqual(result.shape, (2, 64))

    def test_similarity_matrix(self):
        a = np.random.randn(3, 64)
        b = np.random.randn(4, 64)
        sim = self.inference.similarity_matrix(a, b)
        self.assertEqual(sim.shape, (3, 4))


class TestTrainingDataset(unittest.TestCase):
    def test_add_and_len(self):
        ds = TrainingDataset()
        ds.add("key1", np.random.randn(64))
        ds.add("key2", np.random.randn(64))
        self.assertEqual(len(ds), 2)

    def test_getitem(self):
        ds = TrainingDataset()
        vec = np.random.randn(64)
        ds.add("key1", vec)
        key, retrieved_vec = ds[0]
        self.assertEqual(key, "key1")
        np.testing.assert_array_equal(retrieved_vec, vec)


if __name__ == "__main__":
    unittest.main()
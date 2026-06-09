"""Tests for NeuroRAM converter."""
import unittest
import numpy as np
import torch
import sys
import os
import json
import tempfile

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from neuroram.converter import (
    NeuroRAMConverter,
    ConversionReport,
    WeightMapping,
    MappingStrategy,
    WeightSourceType,
)
from neuroram.architecture import NeuroRAMConfig
from neuroram.addressing import KnowledgeHasher


class TestConversionReport(unittest.TestCase):
    def test_to_dict(self):
        report = ConversionReport(
            source_path="test.pt",
            source_format="pytorch",
            total_weights_converted=10,
            total_bytes_converted=1024,
        )
        d = report.to_dict()
        self.assertEqual(d["source_path"], "test.pt")
        self.assertEqual(d["total_weights_converted"], 10)

    def test_save_and_load(self):
        report = ConversionReport(
            source_path="test.pt",
            source_format="pytorch",
            total_weights_converted=5,
        )
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            path = f.name

        try:
            report.save(path)
            with open(path, 'r') as f:
                loaded = json.load(f)
            self.assertEqual(loaded["source_path"], "test.pt")
            self.assertEqual(loaded["total_weights_converted"], 5)
        finally:
            os.unlink(path)


class TestNeuroRAMConverter(unittest.TestCase):
    def setUp(self):
        self.config = NeuroRAMConfig(
            memory_size=10000,
            slot_dim=256,
            embedding_dim=384,
            device="cpu"
        )
        self.converter = NeuroRAMConverter(config=self.config)

    def test_init(self):
        self.assertIsNotNone(self.converter)
        self.assertEqual(self.converter.config.memory_size, 10000)
        self.assertEqual(self.converter.config.slot_dim, 256)

    def test_model_property(self):
        model = self.converter.model
        self.assertIsNotNone(model)

    def test_detect_format_pytorch(self):
        fmt = self.converter._detect_format("model.pt")
        self.assertEqual(fmt, "pytorch")

    def test_detect_format_safetensors(self):
        fmt = self.converter._detect_format("model.safetensors")
        self.assertEqual(fmt, "safetensors")

    def test_detect_format_gguf(self):
        fmt = self.converter._detect_format("model.gguf")
        self.assertEqual(fmt, "gguf")

    def test_detect_format_numpy(self):
        fmt = self.converter._detect_format("data.npy")
        self.assertEqual(fmt, "numpy")

    def test_normalize_vector_exact(self):
        vec = np.random.randn(256).astype(np.float32)
        normalized = self.converter._normalize_vector(vec, 256)
        self.assertEqual(len(normalized), 256)
        norm = np.linalg.norm(normalized)
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_normalize_vector_truncate(self):
        vec = np.random.randn(512).astype(np.float32)
        normalized = self.converter._normalize_vector(vec, 256)
        self.assertEqual(len(normalized), 256)

    def test_normalize_vector_pad(self):
        vec = np.random.randn(128).astype(np.float32)
        normalized = self.converter._normalize_vector(vec, 256)
        self.assertEqual(len(normalized), 256)

    def test_normalize_vector_zero_norm(self):
        vec = np.zeros(256, dtype=np.float32)
        normalized = self.converter._normalize_vector(vec, 256)
        self.assertEqual(len(normalized), 256)

    def test_convert_weight_dict_basic(self):
        """Test converting a simple weight dict to NeuroRAM memory."""
        weights = {
            "embed_tokens.weight": torch.randn(1000, 256),
            "encoder.layer.0.attention.weight": torch.randn(256, 256),
        }
        report = ConversionReport()
        count = self.converter._convert_weight_dict(
            weights, report, strategy="hash", min_dim=64
        )
        self.assertEqual(count, 2)
        self.assertEqual(report.total_weights_converted, 2)
        self.assertGreater(report.total_bytes_converted, 0)
        self.assertEqual(len(report.weight_mappings), 2)

    def test_convert_weight_dict_filter_extract(self):
        """Test filtering by layer pattern."""
        weights = {
            "embed_tokens.weight": torch.randn(1000, 256),
            "encoder.layer.0.attention.weight": torch.randn(256, 256),
            "encoder.layer.1.attention.weight": torch.randn(256, 256),
        }
        report = ConversionReport()
        count = self.converter._convert_weight_dict(
            weights, report, strategy="hash",
            extract_layers=[r"layer\.0"], min_dim=64
        )
        self.assertEqual(count, 1)

    def test_convert_weight_dict_exclude(self):
        """Test excluding keys."""
        weights = {
            "embed_tokens.weight": torch.randn(1000, 256),
            "encoder.layer.0.bias": torch.randn(256),
            "encoder.layer.0.attention.weight": torch.randn(256, 256),
        }
        report = ConversionReport()
        count = self.converter._convert_weight_dict(
            weights, report, strategy="hash",
            exclude_keys=["bias"], min_dim=64
        )
        # Should skip bias keys (1 skipped), keep 2 valid
        self.assertEqual(count, 2)
        # Check that bias key was skipped
        bias_skipped = any("bias" in sk for sk in report.skipped_keys)
        self.assertTrue(bias_skipped)

    def test_convert_weight_dict_min_dim(self):
        """Test minimum dimension filter."""
        weights = {
            "large.weight": torch.randn(1000, 256),
            "small.weight": torch.randn(10, 4),
        }
        report = ConversionReport()
        count = self.converter._convert_weight_dict(
            weights, report, strategy="hash", min_dim=64
        )
        self.assertEqual(count, 1)
        self.assertEqual(len(report.skipped_keys), 1)

    def test_convert_weight_dict_max_count(self):
        """Test maximum weight limit."""
        weights = {
            f"weight.{i}": torch.randn(256, 256) for i in range(10)
        }
        report = ConversionReport()
        count = self.converter._convert_weight_dict(
            weights, report, strategy="hash", max_count=3, min_dim=64
        )
        self.assertEqual(count, 3)

    def test_load_pytorch_format(self):
        """Test loading PyTorch saved weights."""
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            path = f.name

        try:
            # Save a simple dict with a tensor
            torch.save({
                "state_dict": {
                    "layer1.weight": torch.randn(256, 256),
                    "layer2.weight": torch.randn(256, 64),
                }
            }, path)

            weights, metadata = self.converter._load_pytorch(path)
            self.assertIn("layer1.weight", weights)
            self.assertIn("layer2.weight", weights)
            self.assertEqual(weights["layer1.weight"].shape, (256, 256))
        finally:
            os.unlink(path)

    def test_load_pytorch_wrapped_format(self):
        """Test loading PyTorch wrapped model state."""
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            path = f.name

        try:
            torch.save({
                "model": {
                    "embed.weight": torch.randn(100, 256),
                }
            }, path)

            weights, metadata = self.converter._load_pytorch(path)
            self.assertIn("embed.weight", weights)
        finally:
            os.unlink(path)

    def test_load_numpy_array(self):
        """Test loading NumPy array files."""
        with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f:
            path = f.name

        try:
            arr = np.random.randn(256, 256).astype(np.float32)
            np.save(path, arr)

            weights, metadata = self.converter._load_numpy(path)
            self.assertIn("default", weights)
            self.assertEqual(weights["default"].shape, (256, 256))
        finally:
            os.unlink(path)

    def test_load_numpy_npz(self):
        """Test loading NumPy .npz files."""
        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as f:
            path = f.name

        try:
            np.savez(path, layer1=np.random.randn(256, 256).astype(np.float32),
                     layer2=np.random.randn(128, 128).astype(np.float32))

            weights, metadata = self.converter._load_numpy(path)
            self.assertIn("layer1", weights)
            self.assertIn("layer2", weights)
        finally:
            os.unlink(path)

    def test_generate_neuroram_key_hash(self):
        """Test hash-based key generation."""
        key = self.converter._generate_neuroram_key("encoder.layer.0.attention.weight", "hash")
        self.assertEqual(key, "encoder.layer.0.attention.weight")

    def test_generate_neuroram_key_layer_based(self):
        """Test layer-based key generation."""
        key = self.converter._generate_neuroram_key("encoder.layer.0.attention.weight", "layer_based")
        self.assertEqual(key, "layer_0")

    def test_generate_neuroram_key_layer_based_no_int(self):
        """Test layer-based key generation when no integer found."""
        key = self.converter._generate_neuroram_key("embedding.weight", "layer_based")
        self.assertEqual(key, "embedding.weight")

    def test_is_valid_weight_name(self):
        """Test weight name filtering."""
        self.assertTrue(self.converter._is_valid_weight_name("encoder.layer.0.attention.weight"))
        self.assertFalse(self.converter._is_valid_weight_name("pos_embedding_index"))
        self.assertFalse(self.converter._is_valid_weight_name("some_buffer_data"))

    def test_load_and_save_model(self):
        """Test full save/load cycle of NeuroRAM model."""
        # Store some knowledge using embedding_dim so embedding_proj accepts it
        vec = np.random.randn(self.config.embedding_dim).astype(np.float32)
        self.converter.model.store("test_key", vec)

        # Save
        with tempfile.NamedTemporaryFile(suffix='.neuroram.pt', delete=False) as f:
            path = f.name

        try:
            self.converter.save_model(path)

            # Load into new converter with matching config
            new_config = NeuroRAMConfig(
                memory_size=10000, slot_dim=256, embedding_dim=384, device="cpu"
            )
            new_converter = NeuroRAMConverter(config=new_config)
            loaded_model = new_converter.load_model(path)

            # Verify
            self.assertIsNotNone(loaded_model)
            retrieved = new_converter.model.retrieve("test_key")
            self.assertIsNotNone(retrieved)
            self.assertEqual(retrieved.shape, (256,))
        finally:
            os.unlink(path)

    def test_convert_model_to_neuroram_pytorch(self):
        """Test full conversion pipeline with PyTorch weights."""
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            path = f.name
            out_path = f.name.replace('.pt', '.neuroram.pt')

        try:
            torch.save({
                "state_dict": {
                    "embed.weight": torch.randn(1000, 256),
                    "encoder.layer.0.attn": torch.randn(256, 256),
                }
            }, path)

            model, report = self.converter.convert_model_to_neuroram(
                source_path=path,
                source_format="pytorch",
                output_path=out_path,
                mapping_strategy="hash",
            )

            self.assertIsNotNone(model)
            self.assertEqual(report.total_weights_converted, 2)
            self.assertEqual(report.source_path, path)
            self.assertTrue(os.path.exists(out_path))
        finally:
            os.unlink(path)
            if os.path.exists(out_path):
                os.unlink(out_path)

    def test_text_to_neuroram(self):
        """Test converting text pairs to NeuroRAM."""
        pairs = [("key1", "value1"), ("key2", "value2")]
        with tempfile.NamedTemporaryFile(suffix='.neuroram.pt', delete=False) as f:
            path = f.name

        try:
            model = self.converter.convert_from_text_pairs(pairs, path)
            self.assertIsNotNone(model)

            # Verify retrieval - should work even without sentence_transformers
            # because fallback uses hash_address which produces slot_dim vectors
            retrieved = self.converter.model.retrieve("key1")
            self.assertIsNotNone(retrieved)
            self.assertEqual(retrieved.shape, (256,))
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_detect_format_huggingface(self):
        """Test HuggingFace format detection."""
        fmt = self.converter._detect_format("bert-base-uncased")
        # Either huggingface or pytorch (fallback)
        self.assertIn(fmt, ["huggingface", "pytorch"])


class TestWeightMapping(unittest.TestCase):
    def test_weight_mapping(self):
        mapping = WeightMapping(
            source_key="layer1.weight",
            neuroram_key="layer_1",
            shape=(256, 256),
            dtype="float32",
        )
        self.assertEqual(mapping.source_key, "layer1.weight")
        self.assertEqual(mapping.shape, (256, 256))
        self.assertEqual(mapping.dtype, "float32")


class TestMappingStrategy(unittest.TestCase):
    def test_enum_values(self):
        self.assertEqual(MappingStrategy.HASH.value, "hash")
        self.assertEqual(MappingStrategy.LAYER_BASED.value, "layer_based")
        self.assertEqual(MappingStrategy.EMBEDDING_BASED.value, "embedding_based")
        self.assertEqual(MappingStrategy.KEYWORD.value, "keyword")


class TestWeightSourceType(unittest.TestCase):
    def test_enum_values(self):
        self.assertEqual(WeightSourceType.PYTORCH.value, "pytorch")
        self.assertEqual(WeightSourceType.SAFETENSORS.value, "safetensors")
        self.assertEqual(WeightSourceType.GGUF.value, "gguf")
        self.assertEqual(WeightSourceType.NUMPY.value, "numpy")
        self.assertEqual(WeightSourceType.HUGGINGFACE.value, "huggingface")


if __name__ == "__main__":
    unittest.main()
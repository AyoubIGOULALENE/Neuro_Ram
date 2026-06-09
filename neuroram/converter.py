"""
NeuroRAM Weight Converter

Converts external weight formats (PyTorch, safetensors, GGUF) to NeuroRAM format.
Supports LLM weights, embedding models, and custom knowledge vectors.
"""

import torch
import torch.nn as nn
import numpy as np
import json
import struct
import zlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass, field, asdict
from enum import Enum

try:
    from safetensors.torch import load_file as load_safetensors
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False

try:
    import gguf
    HAS_GGUF = True
except ImportError:
    HAS_GGUF = False

from neuroram.architecture import NeuroRAM, NeuroRAMConfig
from neuroram.addressing import KnowledgeHasher
from neuroram.full_weight import FullWeight


class WeightSourceType(Enum):
    """Supported source weight formats."""
    PYTORCH = "pytorch"
    SAFETENSORS = "safetensors"
    GGUF = "gguf"
    NUMPY = "numpy"
    HUGGINGFACE = "huggingface"


class MappingStrategy(Enum):
    """How to map source weights to NeuroRAM addresses."""
    HASH = "hash"
    LAYER_BASED = "layer_based"
    EMBEDDING_BASED = "embedding_based"
    KEYWORD = "keyword"


@dataclass
class WeightMapping:
    """Maps a source weight to a NeuroRAM address/knowledge entry."""
    source_key: str
    neuroram_key: str
    address_hint: Optional[int] = None
    shape: Tuple[int, ...] = ()
    dtype: str = "float32"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversionReport:
    """Report of a weight conversion operation."""
    source_path: str = ""
    source_format: str = ""
    target_path: str = ""
    total_weights_converted: int = 0
    total_bytes_converted: int = 0
    weight_mappings: List[Dict] = field(default_factory=list)
    skipped_keys: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    config: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


class NeuroRAMConverter:
    """
    Converts external model weights to NeuroRAM format.
    
    NeuroRAM stores knowledge as addressable memory slots. This converter:
    1. Loads weights from various formats (PyTorch, GGUF, safetensors)
    2. Extracts meaningful weight vectors (embeddings, layer weights, etc.)
    3. Maps them to NeuroRAM addresses via hashing
    4. Saves in NeuroRAM-compatible format
    """

    # Patterns for weight names to extract meaningful knowledge
    KNOWLEDGE_PATTERNS = [
        r"(?i)embed",
        r"(?i)token.embed",
        r"(?i)word_embeddings",
        r"(?i)input_embedding",
        r"(?i)layer_norm.*weight",
        r"(?i)ln.*weight",
        r"(?i)rms_norm.*weight",
        r"(?i)bias",
        r"(?i)classifier.*weight",
        r"(?i)lm_head.*weight",
        r"(?i)output.*weight",
        r"(?i)gate",
        r"(?i)attention.*weight",
    ]

    SKIP_PATTERNS = [
        r"(?i)pos_embedding.*index",
        r"(?i)buffer",
        r"(?i)access_count",
        r"(?i)mask",
    ]

    def __init__(
        self,
        memory_size: int = 2**16,
        slot_dim: int = 256,
        embedding_dim: int = 768,
        device: str = "cpu",
        config: Optional[NeuroRAMConfig] = None,
    ):
        if config is None:
            config = NeuroRAMConfig(
                memory_size=memory_size,
                slot_dim=slot_dim,
                embedding_dim=embedding_dim,
                device=device,
            )
        self.config = config
        self.hasher = KnowledgeHasher()
        self.neuroram = NeuroRAM(config)
        self._conversion_count = 0

    @property
    def model(self) -> NeuroRAM:
        return self.neuroram

    def load_weights(
        self,
        source_path: str,
        source_format: str = "auto",
        mapping_strategy: str = "hash",
        max_weights: int = None,
        extract_layers: List[str] = None,
        exclude_keys: List[str] = None,
        min_dim: int = 64,
    ) -> ConversionReport:
        """
        Load and convert weights from a source file.

        Args:
            source_path: Path to the source weight file
            source_format: One of 'auto', 'pytorch', 'safetensors', 'gguf', 'numpy', 'huggingface'
            mapping_strategy: How to map weights to addresses
            max_weights: Maximum number of weights to convert (None = all)
            extract_layers: Only extract these layer name patterns
            exclude_keys: Exclude weight names containing these strings
            min_dim: Minimum dimension to consider as a valid weight

        Returns:
            ConversionReport with details of what was converted
        """
        report = ConversionReport(
            source_path=source_path,
            source_format=source_format if source_format != "auto" else self._detect_format(source_path),
        )
        report.config = {
            "memory_size": self.config.memory_size,
            "slot_dim": self.config.slot_dim,
            "embedding_dim": self.config.embedding_dim,
            "mapping_strategy": mapping_strategy,
            "max_weights": max_weights,
            "extract_layers": extract_layers,
            "exclude_keys": exclude_keys,
            "min_dim": min_dim,
        }

        if source_format == "auto":
            source_format = report.source_format

        if source_format == "huggingface":
            weights, metadata = self._load_huggingface(source_path, exclude_keys)
        elif source_format in ("pytorch", "pth", "bin", "ckpt"):
            weights, metadata = self._load_pytorch(source_path)
        elif source_format == "safetensors":
            weights, metadata = self._load_safetensors(source_path)
        elif source_format == "gguf":
            weights, metadata = self._load_gguf(source_path)
        elif source_format == "numpy":
            weights, metadata = self._load_numpy(source_path)
        else:
            report.errors.append(f"Unsupported format: {source_format}")
            return report

        count = self._convert_weight_dict(
            weights,
            report,
            strategy=mapping_strategy,
            max_count=max_weights,
            extract_layers=extract_layers,
            exclude_keys=exclude_keys,
            min_dim=min_dim,
        )
        report.total_weights_converted = count
        report.target_path = ""

        return report

    def convert_model_to_neuroram(
        self,
        source_path: str,
        source_format: str = "auto",
        output_path: str = None,
        **kwargs,
    ) -> Tuple[NeuroRAM, ConversionReport]:
        """
        Full pipeline: load weights, convert, save.

        Returns:
            Tuple of (NeuroRAM model, ConversionReport)
        """
        report = self.load_weights(source_path, source_format, **kwargs)

        if report.errors:
            print(f"Conversion errors: {report.errors}")

        if output_path:
            self.save_model(output_path)
            report.target_path = output_path
            report.save(output_path.replace('.neuroram.pt', '.report.json'))

        return self.neuroram, report

    def save_model(self, path: str, include_config: bool = True):
        """Save the NeuroRAM model state."""
        state = {
            'model_state': self.neuroram.state_dict(),
            'memory_state': {},
        }

        if hasattr(self.neuroram.memory, 'memory'):
            state['memory_state']['memory'] = self.neuroram.memory.memory.cpu()
        if hasattr(self.neuroram.memory, '_initialized'):
            state['memory_state']['initialized'] = self.neuroram.memory._initialized.cpu()
        if hasattr(self.neuroram.memory, '_access_counts'):
            state['memory_state']['access_counts'] = self.neuroram.memory._access_counts.cpu()

        state['allocator_state'] = {
            'keys': dict(self.neuroram.allocator._key_to_addr),
            'address_to_key': {str(v): k for k, v in self.neuroram.allocator._addr_to_key.items()},
            'memory_vectors': self._extract_memory_vectors(),
        }

        state['config'] = {
            'memory_size': self.config.memory_size,
            'slot_dim': self.config.slot_dim,
            'embedding_dim': self.config.embedding_dim,
            'device': self.config.device,
        }

        torch.save(state, path)

    def load_model(self, path: str) -> NeuroRAM:
        """Load a NeuroRAM model from file."""
        state = torch.load(path, map_location='cpu')

        # Rebuild allocator state
        alloc_state = state.get('allocator_state', {})
        keys = alloc_state.get('keys', {})
        mem_vectors = alloc_state.get('memory_vectors', {})

        self.neuroram = NeuroRAM(self.config)

        # Restore memory
        memory_data = state.get('memory_state', {}).get('memory')
        if memory_data is not None:
            self.neuroram.memory.memory.data = memory_data

        initialized = state.get('memory_state', {}).get('initialized')
        if initialized is not None:
            self.neuroram.memory._initialized.data = initialized

        access_counts = state.get('memory_state', {}).get('access_counts')
        if access_counts is not None:
            self.neuroram.memory._access_counts.data = access_counts

        # Restore allocator
        self.neuroram.allocator._key_to_addr = keys
        # addr_to_key maps int -> str; keys are stored as strings in JSON
        addr_to_key_raw = alloc_state.get('address_to_key', {})
        try:
            self.neuroram.allocator._addr_to_key = {int(k): v for k, v in addr_to_key_raw.items()}
        except (ValueError, TypeError):
            # Keys may be string identifiers; store as-is with a sentinel
            self.neuroram.allocator._addr_to_key = addr_to_key_raw
        # Rebuild vectors from stored data
        self.neuroram.allocator._vectors = {
            k: np.array(v, dtype=np.float32) for k, v in mem_vectors.items()
        }

        # Restore model state
        model_state = state.get('model_state', {})
        self.neuroram.load_state_dict(model_state)

        return self.neuroram

    def convert_from_text_pairs(self, pairs: List[Tuple[str, str]], output_path: str = None):
        """
        Convert text pairs to NeuroRAM format by embedding and storing.

        Args:
            pairs: List of (key, value) text pairs to store
            output_path: Where to save the model
        """
        from transformers import AutoTokenizer, AutoModel

        tokenizer = None
        model = None
        try:
            # Try using sentence-transformers or transformers
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('all-MiniLM-L6-v2')
        except ImportError:
            print("sentence_transformers not found, using simple hash-based storage")
            model = None

        for key, value in pairs:
            if model is not None:
                vec = model.encode(value).astype(np.float32)
            else:
                vec = np.array(self.hasher.hash_address(key + value), dtype=np.float32)
                vec = np.tile(vec / 255.0, (self.config.slot_dim,))[:self.config.slot_dim]

            self.neuroram.store(key, vec)

        if output_path:
            self.save_model(output_path)

        return self.neuroram

    def convert_layer_weights_to_memory(
        self,
        source_path: str,
        source_format: str = "auto",
        layer_pattern: str = r"layer\.\d+",
        output_path: str = None,
    ) -> Tuple[NeuroRAM, ConversionReport]:
        """
        Convert specific layers of a model to NeuroRAM memory slots.
        Each matching layer becomes one memory entry.

        Args:
            source_path: Path to source weights
            source_format: Format of source weights
            layer_pattern: Regex pattern for layers to extract
            output_path: Where to save

        Returns:
            (NeuroRAM, ConversionReport)
        """
        report = ConversionReport(
            source_path=source_path,
            source_format=source_format if source_format != "auto" else self._detect_format(source_path),
        )

        if source_format == "auto":
            source_format = report.source_format

        weights, metadata = self._load_pytorch(source_path) if source_format in ("pytorch", "pth", "bin", "ckpt") else (None, None)
        if weights is None:
            weights, metadata = self._load_safetensors(source_path) if source_format == "safetensors" else (None, None)

        if weights is None:
            report.errors.append(f"Could not load weights in format: {source_format}")
            return self.neuroram, report

        # Group by layer
        layer_groups: Dict[str, List[Tuple[str, torch.Tensor]]] = {}
        for key, tensor in weights.items():
            match = re.search(layer_pattern, key)
            if match:
                layer_name = match.group(0)
                if layer_name not in layer_groups:
                    layer_groups[layer_name] = []
                layer_groups[layer_name].append((key, tensor))

        # Each layer group becomes one memory slot
        converted = 0
        for layer_name, tensors in layer_groups.items():
            # Concatenate all weight vectors from this layer
            combined = []
            total_bytes = 0
            for key, tensor in tensors:
                vec = tensor.detach().cpu().numpy().flatten().astype(np.float32)
                # Truncate or pad to slot_dim
                if len(vec) > self.config.slot_dim:
                    vec = vec[:self.config.slot_dim]
                elif len(vec) < self.config.slot_dim:
                    vec = np.pad(vec, (0, self.config.slot_dim - len(vec)))
                combined.append(vec)
                total_bytes += vec.nbytes

            if combined:
                # Average the vectors to get a single representation
                combined_vec = np.mean(np.stack(combined), axis=0).astype(np.float32)
                self.neuroram.store(layer_name, combined_vec)
                report.weight_mappings.append({
                    "source_key": ",".join(k for k, _ in tensors),
                    "neuroram_key": layer_name,
                    "shape": combined_vec.shape,
                    "dtype": "float32",
                })
                report.total_bytes_converted += total_bytes
                converted += 1

        report.total_weights_converted = converted
        if output_path:
            self.save_model(output_path)
            report.target_path = output_path
            report.save(output_path.replace('.neuroram.pt', '.report.json'))

        return self.neuroram, report

    def _extract_memory_vectors(self) -> Dict[str, List]:
        """Extract memory vectors for serialization."""
        vectors = {}
        for key in self.neuroram.allocator._key_to_addr:
            addr = self.neuroram.allocator._key_to_addr[key]
            with torch.no_grad():
                vec = self.neuroram.memory.memory[addr].cpu().numpy().tolist()
            vectors[key] = vec
        return vectors

    def export_as_safetensors(self, output_path: str):
        """Export NeuroRAM memory as safetensors."""
        if not HAS_SAFETENSORS:
            raise ImportError("safetensors is required. Install with: pip install safetensors")

        # Export each memory slot
        data = {}
        for key in self.neuroram.allocator._key_to_addr:
            addr = self.neuroram.allocator._key_to_addr[key]
            with torch.no_grad():
                vec = self.neuroram.memory.memory[addr].cpu().numpy()
            data[f"slot_{key}"] = torch.tensor(vec, dtype=torch.float32)

        from safetensors.torch import save_file
        save_file(data, output_path)

    def export_as_gguf(self, output_path: str):
        """Export NeuroRAM memory as GGUF format."""
        if not HAS_GGUF:
            raise ImportError("gguf package is required. Install with: pip install gguf")

        import gguf

        # Create GGUF file
        w = gguf.GGUFWriter(
            output_path,
            "neuroram",
            architecture="NeuroRAM Memory Bank",
            total_parameters=0,
            total_bytes=0,
        )

        # Add config as metadata
        w.add_string("neuroram.memory_size", str(self.config.memory_size))
        w.add_string("neuroram.slot_dim", str(self.config.slot_dim))
        w.add_string("neuroram.embedding_dim", str(self.config.embedding_dim))

        # Add each memory slot
        for i, (key, vec) in enumerate(self.neuroram.allocator.vectors.items()):
            gguf_key = f"neuroram.slot.{i}.{key}"
            w.add_tensor(gguf_key, vec.astype(np.float32))

        w.close()

    # ========== Internal Methods ==========

    def _detect_format(self, path: str) -> str:
        """Auto-detect weight format from file extension."""
        path_lower = Path(path).suffix.lower()
        ext_map = {
            '.pt': 'pytorch',
            '.pth': 'pytorch',
            '.bin': 'pytorch',
            '.ckpt': 'pytorch',
            '.safetensors': 'safetensors',
            '.gguf': 'gguf',
            '.npy': 'numpy',
            '.npz': 'numpy',
        }
        fmt = ext_map.get(path_lower)
        if fmt is None:
            # Try HuggingFace
            from huggingface_hub import list_repo_files
            try:
                files = list_repo_files(path, token=False)
                has_config = any('config.json' in f for f in files)
                if has_config:
                    return 'huggingface'
            except Exception:
                pass
            return 'pytorch'
        return fmt

    def _is_valid_weight_name(self, name: str) -> bool:
        """Check if a weight name matches our knowledge patterns."""
        for pattern in self.SKIP_PATTERNS:
            if re.search(pattern, name):
                return False
        return True

    def _normalize_vector(self, vec: np.ndarray, dim: int) -> np.ndarray:
        """Normalize/truncate a vector to target dimension."""
        if vec.shape[0] > dim:
            vec = vec[:dim]
        elif vec.shape[0] < dim:
            vec = np.pad(vec, (0, dim - vec.shape[0]), mode='constant')
        # L2 normalize (always, even if exact dim)
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        return vec

    def _convert_weight_dict(
        self,
        weights: Dict[str, torch.Tensor],
        report: ConversionReport,
        strategy: str = "hash",
        max_count: int = None,
        extract_layers: List[str] = None,
        exclude_keys: List[str] = None,
        min_dim: int = 64,
    ) -> int:
        """Convert a dict of weights to NeuroRAM memory slots."""
        count = 0
        excluded = 0

        for key, tensor in weights.items():
            # Skip if too small
            if tensor.numel() < min_dim:
                report.skipped_keys.append(key)
                excluded += 1
                continue

            # Apply layer filter
            if extract_layers:
                if not any(re.search(p, key) for p in extract_layers):
                    report.skipped_keys.append(key)
                    excluded += 1
                    continue

            # Apply exclude filter
            if exclude_keys:
                if any(k in key for k in exclude_keys):
                    report.skipped_keys.append(key)
                    excluded += 1
                    continue

            # Normalize vector to embedding_dim so store() can pass through embedding_proj
            vec = tensor.detach().cpu().numpy().flatten().astype(np.float32)
            vec = self._normalize_vector(vec, self.config.embedding_dim)

            # Generate NeuroRAM key from weight name
            neuroram_key = self._generate_neuroram_key(key, strategy)

            # Store in memory
            try:
                self.neuroram.store(neuroram_key, vec)
                report.weight_mappings.append({
                    "source_key": key,
                    "neuroram_key": neuroram_key,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "strategy": strategy,
                })
                report.total_bytes_converted += tensor.numel() * 4
                count += 1
            except ValueError:
                report.errors.append(f"Failed to store: {key} (memory full?)")
                continue

            if max_count and count >= max_count:
                break

        report.total_weights_converted = count
        report.skipped_keys = list(set(report.skipped_keys))
        return count

    def _generate_neuroram_key(self, source_key: str, strategy: str) -> str:
        """Generate a NeuroRAM key from a source weight key."""
        if strategy == "layer_based":
            # Use layer number for contiguous addressing
            parts = source_key.split('.')
            layer_num = None
            for i, part in enumerate(parts):
                try:
                    layer_num = int(part)
                    break
                except ValueError:
                    continue
            if layer_num is not None:
                return f"layer_{layer_num}"
            return source_key

        # Default: hash-based
        return source_key

    def _load_pytorch(self, path: str) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """Load PyTorch weights."""
        state = torch.load(path, map_location='cpu', weights_only=False)

        # Handle various PyTorch save formats
        if isinstance(state, dict):
            # Might be wrapped in 'state_dict', 'model', etc.
            for key in ('state_dict', 'model', 'weights', 'model_state', 'model_weights'):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
            metadata = {k: v for k, v in state.items() if isinstance(v, (str, int, float, bool, list, dict)) and not isinstance(v, torch.Tensor)}
            weights = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
        else:
            weights = {'default': state}
            metadata = {}

        return weights, metadata

    def _load_safetensors(self, path: str) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """Load safetensors weights."""
        if not HAS_SAFETENSORS:
            raise ImportError("safetensors is not installed")

        tensors = load_safetensors(path)
        metadata = {}
        weights = {}
        for k, v in tensors.items():
            weights[k] = v
            metadata[k] = str(v.dtype)
        return weights, metadata

    def _load_gguf(self, path: str) -> Tuple[Dict[str, torch.Tensor], Dict]:
        if not HAS_GGUF:
            raise ImportError("gguf package is not installed")

        reader = gguf.GGUFReader(path)
        weights = {}
        metadata = {}

        for tensor in reader.tensors:
            tensor_name = tensor.name
            shape = tuple(reversed(tensor.shape.tolist()))

            if len(shape) < 1 or shape[0] == 0:
                continue

            try:
                arr = np.array(tensor.data, dtype=np.float32)
                if arr.size == 0:
                    continue
                weights[tensor_name] = torch.tensor(arr.flatten(), dtype=torch.float32)
                metadata[tensor_name] = str(shape)
            except Exception as e:
                metadata[tensor_name] = f"error: {str(e)}"

        return weights, metadata



    def _load_numpy(self, path: str) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """Load NumPy weights."""
        suffix = Path(path).suffix.lower()
        weights = {}
        metadata = {}

        if suffix == '.npz':
            # .npz files: allow_pickle=True for named arrays
            data = np.load(path, allow_pickle=True)
            # Get all array keys
            keys = list(data.keys())
            if keys:
                for k in keys:
                    v = data[k]
                    if isinstance(v, np.ndarray):
                        weights[str(k)] = torch.tensor(v, dtype=torch.float32)
                        metadata[str(k)] = str(v.shape)
            else:
                # Fallback: single array
                weights['default'] = torch.tensor(data, dtype=torch.float32)
                metadata['shape'] = str(data.shape)
        else:
            # .npy files: single array
            data = np.load(path, allow_pickle=False)
            if isinstance(data, np.ndarray):
                weights['default'] = torch.tensor(data, dtype=torch.float32)
                metadata['shape'] = str(data.shape)

        return weights, metadata

    def _load_huggingface(self, model_id: str, exclude_keys: List[str] = None) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """Load from HuggingFace model hub."""
        from huggingface_hub import hf_hub_download

        # Download config for metadata
        config_path = hf_hub_download(model_id, 'config.json')
        with open(config_path, 'r') as f:
            config = json.load(f)

        metadata = {'model_id': model_id, 'config': config}

        # Try safetensors first
        weights = {}
        try:
            sf_path = hf_hub_download(model_id, 'model.safetensors')
            weights, _ = self._load_safetensors(sf_path)
        except Exception:
            # Fall back to PyTorch
            try:
                pt_path = hf_hub_download(model_id, 'pytorch_model.bin')
                weights, _ = self._load_pytorch(pt_path)
            except Exception:
                raise ValueError(f"Could not find weights in model {model_id}")

        return weights, metadata


# ========== CLI Entry Points ==========

def cli_convert(
    source: str,
    output: str,
    format: str = "auto",
    strategy: str = "hash",
    memory_size: int = 65536,
    slot_dim: int = 256,
    embedding_dim: int = 768,
    device: str = "cpu",
    extract_layers: List[str] = None,
    exclude_keys: List[str] = None,
    max_weights: int = None,
):
    """CLI for converting weights to NeuroRAM format."""
    import click

    click.echo(f"Converting {source} to NeuroRAM format...")
    click.echo(f"  Format: {format}")
    click.echo(f"  Strategy: {strategy}")
    click.echo(f"  Memory size: {memory_size}")
    click.echo(f"  Slot dim: {slot_dim}")

    config = NeuroRAMConfig(
        memory_size=memory_size,
        slot_dim=slot_dim,
        embedding_dim=embedding_dim,
        device=device,
    )

    converter = NeuroRAMConverter(config=config)
    model, report = converter.convert_model_to_neuroram(
        source_path=source,
        source_format=format,
        output_path=output,
        mapping_strategy=strategy,
        extract_layers=extract_layers,
        exclude_keys=exclude_keys,
        max_weights=max_weights,
    )

    click.echo(f"\nConversion complete!")
    click.echo(f"  Weights converted: {report.total_weights_converted}")
    click.echo(f"  Bytes converted: {report.total_bytes_converted / (1024*1024):.2f} MB")
    click.echo(f"  Target: {output}")
    if report.errors:
        click.echo(f"\nErrors ({len(report.errors)}):")
        for err in report.errors:
            click.echo(f"  - {err}")


def cli_export_neuroram(model_path: str, output_format: str = "safetensors", output_path: str = None):
    """Export a NeuroRAM model to external format."""
    config = NeuroRAMConfig(memory_size=65536, slot_dim=256, embedding_dim=768, device="cpu")
    converter = NeuroRAMConverter(config=config)
    converter.load_model(model_path)

    if output_format == "safetensors":
        ext = '.safetensors'
        out = output_path if output_path else model_path.replace('.neuroram.pt', f'{ext}')
        converter.export_as_safetensors(out)
        click.echo(f"Exported to {out}")
    elif output_format == "gguf":
        ext = '.gguf'
        out = output_path if output_path else model_path.replace('.neuroram.pt', f'{ext}')
        converter.export_as_gguf(out)
        click.echo(f"Exported to {out}")


def cli_text_to_neuramoram(pairs_file: str, output: str, slot_dim: int = 256):
    """Convert text pairs to NeuroRAM format."""
    config = NeuroRAMConfig(memory_size=65536, slot_dim=slot_dim, embedding_dim=768, device="cpu")
    converter = NeuroRAMConverter(config=config)

    # Load pairs from JSON file
    with open(pairs_file, 'r') as f:
        pairs = json.load(f)

    converter.convert_from_text_pairs(pairs, output)
    click.echo(f"Converted {len(pairs)} pairs to {output}")


if __name__ == "__main__":
    import click

    @click.group()
    def cli():
        """NeuroRAM Weight Converter CLI"""
        pass

    @cli.command()
    @click.option('--source', '-s', required=True, help='Source weight file or model ID')
    @click.option('--output', '-o', required=True, help='Output .neuroram.pt file')
    @click.option('--format', '-f', default='auto', type=click.Choice(['auto', 'pytorch', 'safetensors', 'gguf', 'numpy', 'huggingface']))
    @click.option('--strategy', '-m', default='hash', type=click.Choice(['hash', 'layer_based', 'embedding_based', 'keyword']))
    @click.option('--memory-size', default=65536)
    @click.option('--slot-dim', default=256)
    @click.option('--embedding-dim', default=768)
    @click.option('--device', default='cpu')
    @click.option('--extract-layers', '-l', multiple=True, help='Layer patterns to extract')
    @click.option('--exclude-keys', '-e', multiple=True, help='Key substrings to exclude')
    @click.option('--max-weights', default=None, type=int, help='Max weights to convert')
    def convert(source, output, format, strategy, memory_size, slot_dim, embedding_dim, device, extract_layers, exclude_keys, max_weights):
        cli_convert(source, output, format, strategy, memory_size, slot_dim, embedding_dim, device, list(extract_layers), list(exclude_keys), max_weights)

    @cli.command('export')
    @click.option('--model', '-m', required=True, help='NeuroRAM model file (.neuroram.pt)')
    @click.option('--format', '-f', required=True, type=click.Choice(['safetensors', 'gguf']))
    @click.option('--output', '-o', default=None, help='Output path')
    def export(model, format, output):
        cli_export_neuroram(model, format, output)

    @cli.command('text')
    @click.option('--pairs-file', '-p', required=True, help='JSON file with text pairs')
    @click.option('--output', '-o', required=True, help='Output .neuroram.pt file')
    @click.option('--slot-dim', default=256)
    def text_to_neuroram(pairs_file, output, slot_dim):
        cli_text_to_neuramoram(pairs_file, output, slot_dim)

    cli()
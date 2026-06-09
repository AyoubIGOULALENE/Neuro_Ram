# NeuroRAM: Memory-Addressable AI Architecture

A novel neural architecture that replaces traditional layer-by-layer computation with **addressable memory retrieval**. A lightweight router (Index Weight) maps inputs to fixed addresses in a massive knowledge store (Full Weight).

## Architecture Overview

```
Input → Encoder → Index Weight (Router) → Addresses → Full Weight (Memory) → Decoder → Output

Key: Only Index Weight computes. Full Weight retrieves.
```

### Core Components

- **Index Weight** (~200M params): Lightweight router that outputs memory addresses
- **Full Weight** (70B+ params): Massive addressable memory store
- **Memory Allocation Unit**: Validates, retrieves, and blends memory chunks
- **Collision Resolver**: Handles hash collisions with probe sequences

### Key Features

- Convert existing open weights (Llama, Qwen, Mistral)
- Run on low-end hardware ("potato computer")
- Incremental knowledge updates without full retraining
- Zero retraining needed for knowledge updates

---

## Quick Start

```bash
pip install -r requirements.txt
python -c "from neuroram import NeuroRAM; print('NeuroRAM ready!')"
```

---

## Basic Usage: Store & Retrieve Knowledge

```python
from neuroram.architecture import NeuroRAM, NeuroRAMConfig
import numpy as np

# Configure and initialize
config = NeuroRAMConfig(
    memory_size=2**16,     # 65536 memory slots available
    slot_dim=256,          # Each slot stores a 256-dimensional vector
    embedding_dim=768,     # Input vectors are projected from 768-dim to 256-dim
    device="cpu"           # Use "cuda" for GPU
)
model = NeuroRAM(config)

# Store any knowledge vector at a keyed address
vec = np.random.randn(768).astype(np.float32)
addr = model.store("my_knowledge", vec)
print(f"Stored at address: {addr}")

# Retrieve by key — returns the 256-dim vector
retrieved = model.retrieve("my_knowledge")
print(retrieved.shape)  # (256,)

# Batch retrieval
batch = model.forward(["my_knowledge", "another_key"])

# Remove from memory
model.forget("my_knowledge")
```

---

## Using the Index Weight (Router Mode)

The Index Weight is a lightweight transformer-based router that maps text inputs directly to memory addresses:

```python
config = NeuroRAMConfig(
    memory_size=2**16,
    slot_dim=256,
    embedding_dim=768,
    use_index_memory=True,   # Enables the lightweight router
    device="cpu"
)
model = NeuroRAM(config)

# model.router is an IndexWeight module
# It takes embeddings and outputs memory addresses directly
# Only ~200M params vs 70B+ in Full Weight
```

---

## Training

```python
from neuroram.trainer import NeuroRAMTrainer
from neuroram.training_dataset import TrainingDataset

# Create dataset
dataset = TrainingDataset()
dataset.add_sample(query="what is AI?", answer="Artificial Intelligence")

# Initialize trainer
trainer = NeuroRAMTrainer(model, config)
trainer.train(dataset, epochs=10)
```

---

## Inference & Similarity Search

```python
from neuroram.inference import NeuroRAMInference

inference = NeuroRAMInference(model)

# Find similar vectors to a query
results = inference.similarity_search(query_vector, top_k=5)

# Batch retrieval
batch_results = inference.batch_retrieve(["key1", "key2", "key3"])

# Compute similarity matrix
sim_matrix = inference.similarity_matrix(vectors_list)
```

---

## Converting GGUF Weights to NeuroRAM Architecture

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
pip install gguf  # Optional: for GGUF support
```

### Step 2: Convert GGUF to NeuroRAM Format

```python
from neuroram.converter import NeuroRAMConverter, NeuroRAMConfig

# Create converter — embedding_dim MUST match your source model
# - BERT-base: 768
# - Llama-2-7B: 4096
# - Mistral-7B: 4096
config = NeuroRAMConfig(
    memory_size=65536,
    slot_dim=256,
    embedding_dim=768,   # ← Match source model
    device="cpu"
)
converter = NeuroRAMConverter(config=config)

# Convert GGUF file → NeuroRAM format
model, report = converter.convert_model_to_neuroram(
    source_path="path/to/model.gguf",      # Your GGUF file
    source_format="gguf",                   # Auto-detected from .gguf extension
    output_path="output.neuroram.pt",       # NeuroRAM saved model
    mapping_strategy="hash",                # See strategies below
    min_dim=64,                             # Skip weight vectors < 64 elements
)

print(f"Converted {report.total_weights_converted} weights")
print(f"Total bytes: {report.total_bytes_converted}")
print(f"Errors: {report.errors}")
```

### Mapping Strategies

| Strategy | Description | Use Case |
|----------|-------------|----------|
| `"hash"` | Each weight key becomes its own unique address (default) | Full weight preservation |
| `"layer_based"` | Groups by layer number → `layer_0`, `layer_1`, etc. | Layer-level knowledge |
| `"embedding_based"` | Projects weights through embedding dimension | Dimension alignment |
| `"keyword"` | Extracts keywords from weight names | Semantic grouping |

### Step 3: Use the Converted Model

```python
from neuroram.converter import NeuroRAMConverter
from neuroram.architecture import NeuroRAMConfig

# Load the converted NeuroRAM model
config = NeuroRAMConfig(memory_size=65536, slot_dim=256, embedding_dim=768, device="cpu")
converter = NeuroRAMConverter(config=config)
neuro_model = converter.load_model("output.neuroram.pt")

# Retrieve knowledge by original weight key
vec = neuro_model.retrieve("encoder.layer.0.attention.weight")
print(vec.shape)  # (256,)
```

### CLI Conversion

```bash
python -m neuroram.converter --source model.gguf --output model.neuroram.pt --format gguf --strategy hash
```

### Conversion Flow

```
GGUF File
    │
    ▼
_load_gguf()           ← Reads GGUF tensors, maps data types
    │
    ▼
_convert_weight_dict() ← Filters by min_dim, applies mapping strategy
    │                   ├─ hash: key = original_weight_name
    │                   ├─ layer_based: key = "layer_N"
    │                   └─ embedding_based: key from embedding projection
    │
    ▼
store() in NeuroRAM    ← Each weight vector → addressable memory slot
    │
    ▼
save_model()           ← torch.save with allocator state + memory + config
    │
    ▼
output.neuroram.pt     ← Loadable NeuroRAM model
```

---

## Converting Other Formats

### PyTorch (.pt, .pth)

```python
model, report = converter.convert_model_to_neuroram(
    source_path="model.pt",
    source_format="pytorch",
    output_path="output.neuroram.pt"
)
```

### SafeTensors (.safetensors)

```python
model, report = converter.convert_model_to_neuroram(
    source_path="model.safetensors",
    source_format="safetensors",
    output_path="output.neuroram.pt"
)
```

### HuggingFace Models

```python
model, report = converter.convert_model_to_neuroram(
    source_path="bert-base-uncased",  # HuggingFace model ID
    source_format="huggingface",
    output_path="output.neuroram.pt"
)
```

### NumPy (.npy, .npz)

```python
model, report = converter.convert_model_to_neuroram(
    source_path="weights.npy",
    source_format="numpy",
    output_path="output.neuroram.pt"
)
```

---

## Converting Text Pairs to NeuroRAM

Store arbitrary knowledge as text pairs:

```python
pairs = [
    ("paris", "capital of France"),
    ("london", "capital of UK"),
    ("tokyo", "capital of Japan"),
]
model = converter.convert_from_text_pairs(pairs, "knowledge.neuroram.pt")

# Retrieve
vec = model.retrieve("paris")
```

---

## Project Structure

```
neuroram/
├── __init__.py           # Package exports
├── addressing.py         # Knowledge hashing & address generation
├── architecture.py       # NeuroRAM core (NeuroRAM, NeuroRAMConfig)
├── converter.py          # Weight converter (GGUF, PyTorch, safetensors)
├── full_weight.py        # FullWeight — addressable memory store
├── index_weight.py       # IndexWeight — lightweight router
├── inference.py          # Inference utilities (similarity search)
├── memory_unit.py        # MemoryAllocator with eviction policies
├── trainer.py            # Training pipeline
└── example.py            # Usage example
```

---

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

---

## License

MIT — Free for any use.
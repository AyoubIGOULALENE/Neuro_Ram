"""NeuroRAM Example - Demonstrates usage of the NeuroRAM system."""
import numpy as np
from neuroram.architecture import NeuroRAM, NeuroRAMConfig

def main():
    # Create NeuroRAM config
    config = NeuroRAMConfig(
        memory_size=2**16,
        slot_dim=256,
        embedding_dim=768,
        use_index_memory=True,
        device="cpu"
    )
    
    # Initialize NeuroRAM
    model = NeuroRAM(config)
    print(f"NeuroRAM initialized with {config.memory_size} memory slots")
    print(f"Memory usage: {model.memory_stats()}")
    
    # Create sample embeddings
    keys = ["cat", "dog", "apple", "car", "house"]
    vectors = {key: np.random.randn(768).astype(np.float32) for key in keys}
    
    # Store vectors in memory
    print("\n--- Storing vectors in memory ---")
    for key, vector in vectors.items():
        addr = model.store(key, vector)
        print(f"Stored '{key}' at address {addr}")
    
    # Retrieve vectors by key
    print("\n--- Retrieving vectors by key ---")
    for key in keys:
        retrieved = model.retrieve(key)
        if retrieved is not None:
            print(f"Retrieved '{key}': shape={retrieved.shape}")
    
    # Store more vectors to demonstrate similarity search
    print("\n--- Demonstrating similarity search ---")
    similar_vectors = {
        "feline": np.random.randn(768).astype(np.float32) * 0.1 + vectors["cat"],
        "canine": np.random.randn(768).astype(np.float32) * 0.1 + vectors["dog"],
    }
    for key, vector in similar_vectors.items():
        model.store(key, vector)
    
    # Test forward pass
    print("\n--- Testing forward pass ---")
    retrieved_batch = model.forward(["cat", "dog"])
    print(f"Batch retrieval shape: {retrieved_batch.shape}")
    
    # Memory statistics
    print("\n--- Memory statistics ---")
    stats = model.memory_stats()
    for k, v in stats.items():
        print(f"{k}: {v}")
    
    print("\nNeuroRAM example completed successfully!")

if __name__ == "__main__":
    main()
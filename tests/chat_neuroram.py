"""NeuroRAM Chat Interface - Simple text response.

Just retrieves and displays stored knowledge from NeuroRAM architecture.
"""
import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import json
from neuroram.architecture import NeuroRAMConfig
from neuroram.converter import NeuroRAMConverter
import torch
def load_model(model_path: str, embedding_dim: int = 1024):
    config = NeuroRAMConfig(
        memory_size=65536,
        slot_dim=256,
        embedding_dim=embedding_dim,
        device="cpu"
    )
    converter = NeuroRAMConverter(config=config)
    model = converter.load_model(model_path)

    decoder_path = os.path.join(os.path.dirname(model_path), "decoder_v2.pt")
    if os.path.exists(decoder_path):
        checkpoint = torch.load(decoder_path, map_location="cpu", weights_only=True)
        local_to_token = {int(k): v for k, v in checkpoint["local_to_token"].items()}
        local_vocab_size = len(local_to_token)

        decoder = torch.nn.Sequential(
            torch.nn.Linear(256, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, local_vocab_size)
        )
        decoder.load_state_dict(checkpoint["decoder"])
        model.retrieve_proj.load_state_dict(checkpoint["retrieve_proj"])
        model.decoder_v2 = decoder
        model.local_to_token = local_to_token

        if checkpoint.get("has_tokenizer"):
            from transformers import AutoTokenizer
            model.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        else:
            model.tokenizer = None

        print(f"Decoder v2 loaded — vocab: {local_vocab_size} tokens")
    else:
        model.decoder_v2 = None
        model.tokenizer = None

    return model


def vec_to_text(vec) -> str:
    chars = []
    for v in vec[:50]:
        code = int(abs(v) * 1000) % 95 + 32
        chars.append(chr(code))
    return "".join(chars)

def simple_embedding(text: str, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for i, c in enumerate(text):
        vec[i % dim] += ord(c) / 255.0
    norm = np.linalg.norm(vec)
    if norm > 1e-8:
        vec = vec / norm
    return vec


def find_relevant_vectors(model, query: str, top_k: int = 5) -> list:
    query_vec = simple_embedding(query, 256)
    keys = list(model.allocator._key_to_addr.keys())
    scores = []
    for key in keys:
        retrieved = model.retrieve(key)
        if retrieved is not None:
            similarity = np.dot(query_vec, retrieved)
            scores.append((key, similarity, retrieved))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def generate_response(model, query: str, top_k: int = 5) -> str:
    relevant = find_relevant_vectors(model, query, top_k)
    if not relevant:
        return "No relevant knowledge found."

    if model.decoder_v2 is None:
        return "Decoder not loaded."

    words = []
    for key, score, vec in relevant:
        v = torch.tensor(vec, dtype=torch.float32)
        v = model.retrieve_proj(v)
        logits = model.decoder_v2(v)
        top3 = torch.topk(logits, 3).indices.tolist()
        for idx in top3:
            token_id = model.local_to_token[idx]
            if model.tokenizer:
                word = model.tokenizer.decode([token_id]).strip()
            else:
                word = str(token_id)
            if word:
                words.append(word)

    return " ".join(words)

def chat_loop(model):
    """Interactive chat loop."""
    print("=" * 60)
    print("  NeuroRAM Chat — Qwen3 Converted Model")
    print("=" * 60)
    print()
    print(f"Loaded model with {len(model.allocator._key_to_addr)} knowledge slots")
    print()
    print("Available keys (first 20):")
    all_keys = list(model.allocator._key_to_addr.keys())
    for i, key in enumerate(all_keys[:20]):
        print(f"  {i+1}. {key}")
    if len(all_keys) > 20:
        print(f"  ... and {len(all_keys) - 20} more")
    print()
    print("Type 'quit' or 'exit' to stop")
    print("Type 'list' to see available knowledge")
    print("Type 'keys' to list all stored keys")
    print("Type 'search <term>' to search for specific keys")
    print("-" * 60)

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ('quit', 'exit', 'q'):
            print("Goodbye!")
            break

        if query.lower() == 'list':
            print("\nKnowledge slots:")
            keys = list(model.allocator._key_to_addr.keys())
            for i, key in enumerate(keys):
                addr = model.allocator._key_to_addr[key]
                print(f"  {i+1}. {key} (address: {addr})")
            print(f"\nTotal: {len(keys)} slots")
            continue

        if query.lower() == 'keys':
            keys = list(model.allocator._key_to_addr.keys())
            print(f"\nAll {len(keys)} keys:")
            for i, key in enumerate(keys):
                print(f"  {i+1}. {key}")
            continue

        if query.lower().startswith('search '):
            term = query[7:].strip().lower()
            keys = list(model.allocator._key_to_addr.keys())
            matching = [k for k in keys if term in k.lower()]
            print(f"\nFound {len(matching)} keys matching '{term}':")
            for i, key in enumerate(matching[:50]):
                print(f"  {i+1}. {key}")
            if len(matching) > 50:
                print(f"  ... and {len(matching) - 50} more")
            continue

        # Default: treat as query
        print("\nNeuroRAM: ", end="", flush=True)
        response = generate_response(model, query)
        print(response)


def main():
    """Main entry point."""
    # Default paths
    model_path = os.path.join(os.path.dirname(__file__), "output.neuroram.pt")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please run conver.py first to convert the GGUF model.")
        sys.exit(1)

    print("Loading NeuroRAM model...")
    model = load_model(model_path)
    print("Model loaded successfully!")
    print()

    chat_loop(model)


if __name__ == "__main__":
    main()
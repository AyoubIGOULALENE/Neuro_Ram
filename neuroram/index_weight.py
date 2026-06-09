"""
NeuroRAM Index Weight - The Router Network

A lightweight transformer-based router that maps input text to
memory addresses in the Full Weight (Neural RAM).

This is the ONLY component that does full computation on every token.
The Full Weight is retrieved, not computed through.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional, NamedTuple
import numpy as np

from neuroram.addressing import KnowledgeHasher, ADDRESS_BITS


class RouteResult(NamedTuple):
    """Decoded result from the router."""
    addresses: List[int]
    confidence: List[float]
    weight_vectors: List[np.ndarray]
    raw_bits: torch.Tensor


class RoutingHead(nn.Module):
    """A single routing head predicting (address, confidence, weight_vector)."""

    def __init__(self, input_dim: int, num_addresses: int = 3):
        super().__init__()
        self.num_addresses = num_addresses
        self.input_dim = input_dim
        hidden = input_dim // 2
        self.address_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, num_addresses * ADDRESS_BITS),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, num_addresses), nn.Sigmoid(),
        )
        self.weight_head = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, num_addresses * input_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dim() == 3:
            x = x.mean(dim=1)
        addresses = self.address_mlp(x)
        confidence = self.confidence_head(x)
        weight_vectors = self.weight_head(x)
        return addresses, confidence, weight_vectors


def bits_to_int(bits: torch.Tensor) -> int:
    """Convert a tensor of bits to an integer address."""
    bits = bits.clamp(min=0, max=1)
    n = len(bits)
    value = 0
    for i, b in enumerate(bits):
        value += int(b.item()) * (2 ** (n - 1 - i))
    return value


class IndexWeight(nn.Module):
    """
    Index Weight (Router) - maps input text to memory addresses.
    
    This is the ONLY component that does computation per token.
    The Full Weight (Neural RAM) is retrieved via address lookup,
    not computed through backprop.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        num_addresses: int = 3,
        max_length: int = 512,
        num_routing_heads: int = 2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_addresses = num_addresses
        self.num_routing_heads = num_routing_heads
        self.hasher = KnowledgeHasher()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(max_length, embed_dim)
        # Transformer encoder blocks
        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads)
            for _ in range(num_layers)
        ])
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # Routing heads
        self.routing_heads = nn.ModuleList([
            RoutingHead(embed_dim, num_addresses)
            for _ in range(num_routing_heads)
        ])

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token ids + positional encoding."""
        B, L = input_ids.shape
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.pos_embedding(torch.arange(L, device=input_ids.device))
        return tok_emb + pos_emb

    def encode(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode tokens via transformer encoder -> pooled representation."""
        if input_ids is not None:
            hidden = self.embed_tokens(input_ids)
        elif inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            raise ValueError("Provide input_ids or inputs_embeds")
        for block in self.encoder_blocks:
            hidden = block(hidden)
        return self.encoder_norm(hidden.mean(dim=1))  # [B, embed_dim]

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> RouteResult:
        """
        Route input to memory addresses.

        Args:
            input_ids: [B, L] token ids
            inputs_embeds: [B, L, D] pre-computed embeddings

        Returns:
            RouteResult with addresses, confidence, weight_vectors, raw_bits
        """
        pooled = self.encode(input_ids, inputs_embeds)
        all_addresses: List[int] = []
        all_confidence: List[float] = []
        all_weight_vectors: List[np.ndarray] = []
        all_raw_bits_list: List[torch.Tensor] = []

        for head in self.routing_heads:
            raw_bits, conf, wv = head(pooled)
            for i in range(raw_bits.shape[0]):
                addr_ints = [bits_to_int(raw_bits[i, j]) for j in range(self.num_addresses)]
                all_addresses.extend(addr_ints)
                all_confidence.extend(conf[i].tolist())
                all_weight_vectors.extend([wv[i, j].cpu().numpy() for j in range(self.num_addresses)])
                all_raw_bits_list.append(raw_bits[i])

        return RouteResult(
            addresses=all_addresses,
            confidence=all_confidence,
            weight_vectors=all_weight_vectors,
            raw_bits=torch.stack(all_raw_bits_list, dim=0),
        )

    @torch.no_grad()
    def hash_text(self, text: str) -> int:
        """Hash raw text to a single memory address (no model needed)."""
        return self.hasher.hash_text(text)

    def save_checkpoint(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path: str) -> None:
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))


class TransformerEncoderBlock(nn.Module):
    """A single transformer encoder block with MHA + FFN + residuals + norms."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_attn, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + x_attn
        x = x + self.ffn(self.norm2(x))
        return x

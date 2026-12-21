"""Gemma configuration for PI0 model (simplified, no JAX dependency)."""

from typing import Literal
from dataclasses import dataclass


@dataclass
class GemmaConfig:
    """Gemma model configuration."""

    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


Variant = Literal["gemma_300m", "gemma_2b"]


def get_config(variant: Variant) -> GemmaConfig:
    """Returns config for specified gemma variant."""
    if variant == "gemma_300m":
        # 311M params
        return GemmaConfig(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    elif variant == "gemma_2b":
        return GemmaConfig(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    else:
        raise ValueError(f"Unknown gemma variant: {variant}")

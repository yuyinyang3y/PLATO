"""Layer-wise latent transformer with parameters independent from VGGT-Omega."""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


Context = Dict[str, List[torch.Tensor]]


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_value)))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.gamma


class SeparateCrossAttention(nn.Module):
    """Cross-attention with explicit, separately learned Q/K/V matrices."""

    def __init__(
        self,
        query_dim: int,
        memory_dim: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if query_dim % num_heads:
            raise ValueError(
                f"query_dim={query_dim} must be divisible by heads={num_heads}"
            )
        self.query_dim = int(query_dim)
        self.memory_dim = int(memory_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.query_dim // self.num_heads
        self.dropout = float(dropout)

        self.query_norm = nn.LayerNorm(query_dim)
        self.memory_norm = nn.LayerNorm(memory_dim)
        self.q_proj = nn.Linear(query_dim, query_dim)
        self.k_proj = nn.Linear(memory_dim, query_dim)
        self.v_proj = nn.Linear(memory_dim, query_dim)
        self.out_proj = nn.Linear(query_dim, query_dim)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        memory_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, query_count, _ = query.shape
        memory_count = memory.shape[1]
        q = self.q_proj(self.query_norm(query))
        normalized_memory = self.memory_norm(memory)
        k = self.k_proj(normalized_memory)
        v = self.v_proj(normalized_memory)
        q = q.view(batch, query_count, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, memory_count, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, memory_count, self.num_heads, self.head_dim).transpose(1, 2)
        attention_mask = None
        if memory_valid is not None:
            if memory_valid.shape != (batch, memory_count):
                raise ValueError(
                    f"memory_valid must be {(batch, memory_count)}, "
                    f"got {tuple(memory_valid.shape)}"
                )
            # SDPA boolean masks use True for elements that participate.
            attention_mask = memory_valid[:, None, None, :].to(torch.bool)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, query_count, self.query_dim)
        return self.out_proj(attended)


class SeparateSelfAttention(nn.Module):
    """Self-attention using three explicit projection matrices."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.dropout = float(dropout)
        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, count, _ = value.shape
        x = self.norm(value)
        q = (
            self.q_proj(x)
            .view(batch, count, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(batch, count, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(batch, count, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, count, self.dim)
        return self.out_proj(attended)


class LatentDistillationBlock(nn.Module):
    """Cross-attend to one VGGT layer, then self-attend and apply an FFN."""

    def __init__(
        self,
        latent_dim: int,
        teacher_dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        dropout: float = 0.0,
        layer_scale_init: float = 1e-5,
    ) -> None:
        super().__init__()
        hidden_dim = int(latent_dim * ffn_ratio)
        self.cross_attn = SeparateCrossAttention(
            latent_dim, teacher_dim, num_heads, dropout
        )
        self.self_attn = SeparateSelfAttention(latent_dim, num_heads, dropout)
        self.ffn_norm = nn.LayerNorm(latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.cross_scale = LayerScale(latent_dim, layer_scale_init)
        self.self_scale = LayerScale(latent_dim, layer_scale_init)
        self.ffn_scale = LayerScale(latent_dim, layer_scale_init)

    def forward(
        self,
        latent: torch.Tensor,
        teacher_memory: torch.Tensor,
        memory_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        latent = latent + self.cross_scale(
            self.cross_attn(latent, teacher_memory, memory_valid)
        )
        latent = latent + self.self_scale(self.self_attn(latent))
        latent = latent + self.ffn_scale(self.ffn(self.ffn_norm(latent)))
        return latent


class LayerwiseSceneEncoder(nn.Module):
    """Distill every frozen VGGT layer into a small set of global scene tokens."""

    def __init__(
        self,
        num_scene_queries: int,
        teacher_dim: int = 2048,
        latent_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        ffn_ratio: float = 4.0,
        dropout: float = 0.0,
        layer_scale_init: float = 1e-5,
        backbone_input_dim: int | None = None,
    ) -> None:
        super().__init__()
        if num_scene_queries <= 0:
            raise ValueError("num_scene_queries must be positive")
        self.num_scene_queries = int(num_scene_queries)
        self.teacher_dim = int(teacher_dim)
        self.latent_dim = int(latent_dim)
        self.depth = int(depth)
        self.scene_queries = nn.Parameter(
            torch.randn(self.num_scene_queries, self.latent_dim)
            / math.sqrt(self.latent_dim)
        )
        self.blocks = nn.ModuleList(
            [
                LatentDistillationBlock(
                    latent_dim=self.latent_dim,
                    teacher_dim=self.teacher_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    dropout=dropout,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(self.depth)
            ]
        )
        self.out_norm = nn.LayerNorm(self.latent_dim)
        self.input_adapter = nn.Identity()
        if backbone_input_dim is not None and backbone_input_dim != self.teacher_dim:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(10240)
                self.input_adapter = nn.Sequential(
                    nn.LayerNorm(backbone_input_dim),
                    nn.Linear(backbone_input_dim, self.teacher_dim),
                )

    def forward(self, context: Context) -> Dict[str, torch.Tensor]:
        layer_features = context.get("layer_features")
        if (
            not isinstance(layer_features, (list, tuple))
            or len(layer_features) != self.depth
        ):
            raise ValueError(
                f"context.layer_features must contain exactly {self.depth} layers"
            )
        first = layer_features[0]
        if first.dim() != 4:
            raise ValueError(
                f"teacher layer must be [B,V,N,D], got {tuple(first.shape)}"
            )
        batch = first.shape[0]
        memory_valid = context.get("memory_valid")
        latent = self.scene_queries.unsqueeze(0).expand(batch, -1, -1)
        for layer_index, (block, feature) in enumerate(
            zip(self.blocks, layer_features)
        ):
            feature = self.input_adapter(feature)
            if feature.dim() != 4 or feature.shape[-1] != self.teacher_dim:
                raise ValueError(
                    f"teacher layer {layer_index} must be [B,V,N,{self.teacher_dim}], "
                    f"got {tuple(feature.shape)}"
                )
            memory = feature.reshape(feature.shape[0], -1, feature.shape[-1])
            layer_valid = None
            if memory_valid is not None:
                if memory_valid.shape != feature.shape[:-1]:
                    raise ValueError(
                        "context.memory_valid must match teacher [B,V,N], got "
                        f"{tuple(memory_valid.shape)} for {tuple(feature.shape)}"
                    )
                layer_valid = memory_valid.reshape(feature.shape[0], -1)
            latent = block(latent, memory, layer_valid)
        final = self.out_norm(latent)
        return {"final": final}

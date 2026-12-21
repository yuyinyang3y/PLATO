from __future__ import annotations

from math import log2
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from vector_quantize_pytorch import VectorQuantize

from .attention import make_transformer


class TokenTransformer(nn.Module):
    """Contextualize a fixed-length scene-token sequence."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_layers: int,
        max_tokens: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_tokens = int(max_tokens)
        self.position = nn.Parameter(torch.randn(max_tokens, dim) * 0.02)
        self.transformer = make_transformer(dim, num_heads, num_layers, dropout)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.dim() != 3:
            raise ValueError(f"scene tokens must be [B,N,D], got {tuple(value.shape)}")
        count = value.shape[1]
        if count > self.max_tokens:
            raise ValueError(
                f"token count {count} exceeds max_tokens={self.max_tokens}"
            )
        return self.out_norm(self.transformer(value + self.position[:count]))


class LearnedHeadMixingProjection(nn.Module):
    """Mix the concatenated attention heads before vector quantization."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mixing_dim: int,
        output_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        if mixing_dim <= 0 or output_dim <= 0:
            raise ValueError("learned head-mixing dimensions must be positive")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.mixing_dim = int(mixing_dim)
        self.output_dim = int(output_dim)
        self.dropout = float(dropout)
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.head_mix = nn.Sequential(
            nn.Linear(dim, self.mixing_dim),
            nn.GELU(),
            nn.Linear(self.mixing_dim, self.output_dim),
        )
        self.skip = nn.Linear(dim, self.output_dim)
        self.out_norm = nn.LayerNorm(self.output_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, count, _ = value.shape
        normalized = self.norm(value)
        qkv = self.qkv(normalized).reshape(
            batch, count, 3, self.num_heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended_full = attended.transpose(1, 2).reshape(batch, count, self.dim)
        return self.out_norm(self.head_mix(attended_full) + self.skip(normalized))


class TiTokStyleLatentDecoder(nn.Module):
    """Decode compact tokens with learned output queries, as in TiTok's ViT decoder."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_tokens: int,
        width: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if width % num_heads:
            raise ValueError(f"decoder width={width} must divide heads={num_heads}")
        self.num_tokens = int(num_tokens)
        self.input_embed = nn.Linear(input_dim, width)
        scale = width**-0.5
        self.output_queries = nn.Parameter(scale * torch.randn(self.num_tokens, width))
        self.output_position = nn.Parameter(scale * torch.randn(self.num_tokens, width))
        self.input_position = nn.Parameter(scale * torch.randn(self.num_tokens, width))
        self.in_norm = nn.LayerNorm(width)
        self.transformer = make_transformer(width, num_heads, num_layers, dropout)
        self.out_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, output_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.dim() != 3 or value.shape[1] != self.num_tokens:
            raise ValueError(
                f"decoder input must be [B,{self.num_tokens},D], got {tuple(value.shape)}"
            )
        batch = value.shape[0]
        source = self.input_embed(value) + self.input_position.unsqueeze(0)
        queries = (
            (self.output_queries + self.output_position)
            .unsqueeze(0)
            .expand(batch, -1, -1)
        )
        decoded = self.transformer(self.in_norm(torch.cat((queries, source), dim=1)))
        return self.output_projection(self.out_norm(decoded[:, : self.num_tokens]))


class FunctionalLearnedVQAutoencoder(nn.Module):
    """TiTok-like single-code learned VQ for PLATO scene tokens."""

    def __init__(
        self,
        latent_dim: int = 1024,
        num_scene_queries: int = 128,
        num_heads: int = 16,
        pre_layers: int = 12,
        post_layers: int = 12,
        codebook_size: int = 16384,
        codebook_dim: int = 16,
        head_mixing_dim: int = 256,
        projection_dim: int = 128,
        expansion_dim: int = 256,
        use_cosine_sim: bool = True,
        rotation_trick: bool = False,
        commitment_weight: float = 0.25,
        codebook_diversity_loss_weight: float = 0.0,
        codebook_diversity_temperature: float = 10.0,
        ema_decay: float = 0.99,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        threshold_ema_dead_code: float = 0.0,
        decoder_style: str = "token_transformer",
        decoder_width: int = 1024,
        decoder_heads: int = 16,
        decoder_layers: int = 12,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.num_scene_queries = int(num_scene_queries)
        self.num_quantizers = 1
        self.codebook_size = int(codebook_size)
        self.codebook_dim = int(codebook_dim)
        if self.codebook_size < 2 or self.codebook_size > 65536:
            raise ValueError("learned VQ codebook_size must be in [2,65536]")
        bits_per_token = int(round(log2(self.codebook_size)))
        if 2**bits_per_token != self.codebook_size:
            raise ValueError("learned VQ codebook_size must be a power of two")
        if self.codebook_dim <= 0:
            raise ValueError("learned VQ codebook_dim must be positive")
        self.nominal_bits_per_scene = self.num_scene_queries * bits_per_token
        self.storage_bits_per_scene = self.num_scene_queries * 16
        self.decoder_style = str(decoder_style).lower()
        if self.decoder_style not in {"token_transformer", "titok_query"}:
            raise ValueError(
                "learned VQ decoder_style must be token_transformer or "
                f"titok_query, got {decoder_style!r}"
            )

        self.pre_quant = TokenTransformer(
            self.latent_dim,
            num_heads,
            pre_layers,
            self.num_scene_queries,
            dropout,
        )
        self.attention_projection = LearnedHeadMixingProjection(
            self.latent_dim,
            num_heads,
            head_mixing_dim,
            projection_dim,
            dropout,
        )
        self.to_vq = nn.Linear(projection_dim, self.codebook_dim)
        self.vq = VectorQuantize(
            dim=self.codebook_dim,
            codebook_size=self.codebook_size,
            codebook_dim=self.codebook_dim,
            decay=float(ema_decay),
            kmeans_init=bool(kmeans_init),
            kmeans_iters=int(kmeans_iters),
            sync_kmeans=True,
            use_cosine_sim=bool(use_cosine_sim),
            rotation_trick=bool(rotation_trick),
            threshold_ema_dead_code=float(threshold_ema_dead_code),
            commitment_weight=float(commitment_weight),
            codebook_diversity_loss_weight=float(codebook_diversity_loss_weight),
            codebook_diversity_temperature=float(codebook_diversity_temperature),
            channel_last=True,
            ema_update=True,
        )
        self.from_vq = nn.Sequential(
            nn.Linear(self.codebook_dim, expansion_dim),
            nn.GELU(),
            nn.Linear(expansion_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )
        if self.decoder_style == "titok_query":
            self.post_quant = TiTokStyleLatentDecoder(
                input_dim=self.latent_dim,
                output_dim=self.latent_dim,
                num_tokens=self.num_scene_queries,
                width=int(decoder_width),
                num_heads=int(decoder_heads),
                num_layers=int(decoder_layers),
                dropout=dropout,
            )
        else:
            self.post_quant = TokenTransformer(
                self.latent_dim,
                num_heads,
                post_layers,
                self.num_scene_queries,
                dropout,
            )

    @property
    def codebook(self) -> torch.Tensor:
        return self.vq.codebook

    def _restore(self, quantized_low: torch.Tensor) -> Dict[str, torch.Tensor]:
        quantized = self.from_vq(quantized_low)
        return {
            "quantized": quantized,
            "recovered_final": self.post_quant(quantized),
        }

    def forward(self, continuous: torch.Tensor) -> Dict[str, torch.Tensor]:
        if continuous.shape[1:] != (self.num_scene_queries, self.latent_dim):
            raise ValueError(
                "continuous tokens must be "
                f"[B,{self.num_scene_queries},{self.latent_dim}], "
                f"got {tuple(continuous.shape)}"
            )
        encoded = self.pre_quant(continuous)
        pre_vq = self.to_vq(self.attention_projection(encoded))
        quantized_low, indices, vq_loss, breakdown = self.vq(
            pre_vq, return_loss_breakdown=True
        )
        restored = self._restore(quantized_low)
        return {
            "pre_quant": encoded,
            "pre_vq": pre_vq,
            "quantized_low": quantized_low,
            "indices": indices.unsqueeze(-1).long(),
            "commitment_loss": vq_loss,
            "vq_commitment_raw": breakdown.commitment.detach(),
            "vq_diversity_raw": breakdown.codebook_diversity.detach(),
            **restored,
        }

    def decode_indices(self, indices: torch.Tensor) -> Dict[str, torch.Tensor]:
        if indices.dim() == 2:
            squeezed = indices
        elif indices.dim() == 3 and indices.shape[-1] == 1:
            squeezed = indices.squeeze(-1)
        else:
            raise ValueError(
                "learned VQ indices must be [B,N] or [B,N,1], got "
                f"{tuple(indices.shape)}"
            )
        if squeezed.shape[1] != self.num_scene_queries:
            raise ValueError(
                f"expected {self.num_scene_queries} scene IDs, got {squeezed.shape[1]}"
            )
        if torch.any(squeezed < 0) or torch.any(squeezed >= self.codebook_size):
            raise ValueError(
                f"learned VQ indices must be in [0,{self.codebook_size - 1}]"
            )
        quantized_low = self.vq.get_output_from_indices(squeezed.long())
        return {"quantized_low": quantized_low, **self._restore(quantized_low)}

    def pack_indices(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.dim() == 3 and indices.shape[-1] == 1:
            indices = indices.squeeze(-1)
        if indices.dim() != 2 or indices.shape[1] != self.num_scene_queries:
            raise ValueError(f"indices must be [B,{self.num_scene_queries}]")
        if torch.any(indices < 0) or torch.any(indices >= self.codebook_size):
            raise ValueError("cannot pack out-of-range learned VQ indices")
        return indices.to(torch.uint16)

    def unpack_indices(self, packed: torch.Tensor) -> torch.Tensor:
        if packed.dim() != 2 or packed.shape[1] != self.num_scene_queries:
            raise ValueError(f"packed indices must be [B,{self.num_scene_queries}]")
        values = packed.to(torch.int64)
        if torch.any(values >= self.codebook_size):
            raise ValueError("packed tensor contains an out-of-range VQ ID")
        return values.unsqueeze(-1)


def build_quantization_autoencoder(
    config: Dict[str, Any],
    latent_dim: int,
    num_scene_queries: int,
) -> nn.Module:
    cfg = dict(config["model"]["quantizer"])
    kind = str(cfg.pop("type", "ifsq")).lower()
    if kind == "learned_vq":
        return FunctionalLearnedVQAutoencoder(
            latent_dim=latent_dim,
            num_scene_queries=num_scene_queries,
            num_heads=int(cfg.get("num_heads", 16)),
            pre_layers=int(cfg.get("pre_layers", 12)),
            post_layers=int(cfg.get("post_layers", 12)),
            codebook_size=int(cfg.get("codebook_size", 4096)),
            codebook_dim=int(cfg.get("codebook_dim", 12)),
            head_mixing_dim=int(cfg.get("head_mixing_dim", 256)),
            projection_dim=int(cfg.get("projection_dim", 128)),
            expansion_dim=int(cfg.get("expansion_dim", 256)),
            use_cosine_sim=bool(cfg.get("use_cosine_sim", True)),
            rotation_trick=bool(cfg.get("rotation_trick", False)),
            commitment_weight=float(cfg.get("commitment_weight", 0.25)),
            codebook_diversity_loss_weight=float(
                cfg.get("codebook_diversity_loss_weight", 0.0)
            ),
            codebook_diversity_temperature=float(
                cfg.get("codebook_diversity_temperature", 10.0)
            ),
            ema_decay=float(cfg.get("ema_decay", 0.99)),
            kmeans_init=bool(cfg.get("kmeans_init", True)),
            kmeans_iters=int(cfg.get("kmeans_iters", 10)),
            threshold_ema_dead_code=float(cfg.get("threshold_ema_dead_code", 0.0)),
            decoder_style=str(cfg.get("decoder_style", "token_transformer")),
            decoder_width=int(cfg.get("decoder_width", 1024)),
            decoder_heads=int(cfg.get("decoder_heads", 16)),
            decoder_layers=int(cfg.get("decoder_layers", 12)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    raise ValueError("Expected learned_vq")

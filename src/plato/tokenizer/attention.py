"""Small attention blocks shared by the v1.5 encoder and decoders."""

import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, dropout: float = 0.0, ffn_ratio: int = 4
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_ratio * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_ratio * dim, dim),
        )

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(query)
        kv = self.norm_kv(context)
        attended, _ = self.attn(q, kv, kv, need_weights=False)
        x = query + attended
        return x + self.ffn(self.norm_ffn(x))


def make_transformer(
    dim: int, heads: int, layers: int, dropout: float = 0.0
) -> nn.Module:
    layer = nn.TransformerEncoderLayer(
        d_model=dim,
        nhead=heads,
        dim_feedforward=4 * dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)

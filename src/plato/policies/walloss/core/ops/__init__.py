"""Operator proxy layer with runtime fallback backends."""

from plato.policies.walloss.core.ops.norm import (
    rmsnorm,
    layernorm,
    add_rmsnorm,
    gated_rmsnorm,
)
from plato.policies.walloss.core.ops.adarmsnorm import adarmsnorm
from plato.policies.walloss.core.ops.activation import silu_and_mul
from plato.policies.walloss.core.ops.position import pos_embed_interp
from plato.policies.walloss.core.ops.rope import rope, m_rope, rot_pos_emb
from plato.policies.walloss.core.ops.moe import (
    permute,
    unpermute,
    two_expert_pack,
    two_expert_unpack,
)
from plato.policies.walloss.core.ops.index import get_rope_index, get_window_index
from plato.policies.walloss.core.ops.qwen35_index import qwen35_get_rope_index

__all__ = [
    "rmsnorm",
    "layernorm",
    "adarmsnorm",
    "add_rmsnorm",
    "gated_rmsnorm",
    "silu_and_mul",
    "pos_embed_interp",
    "rope",
    "m_rope",
    "rot_pos_emb",
    "permute",
    "unpermute",
    "two_expert_pack",
    "two_expert_unpack",
    "get_rope_index",
    "qwen35_get_rope_index",
    "get_window_index",
]

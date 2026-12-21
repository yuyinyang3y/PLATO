"""Opt-in accelerators. Select before importing the model backend."""

import os
import sys
import torch


def use_xcompute():
    return os.environ.get("PLATO_XCOMPUTE", "0") == "1"


def configure(attention, xcompute):
    if attention not in ("sdpa", "flash_mask"):
        raise ValueError(f"Unsupported attention implementation {attention}")
    if xcompute != use_xcompute() and "plato.policies.walloss.core.ops" in sys.modules:
        raise RuntimeError("Configure XCompute before importing the model")
    os.environ["PLATO_XCOMPUTE"] = "1" if xcompute else "0"
    if xcompute:
        import xcompute as xc

        missing = [
            name for name in ("rmsnorm", "adarmsnorm", "rope") if not hasattr(xc, name)
        ]
        if missing:
            raise RuntimeError(f"Missing XCompute kernels: {missing}")
    if attention == "flash_mask":
        from flash_mask.flash_mask_interface import flash_mask_attn_func

        if not callable(flash_mask_attn_func):
            raise RuntimeError("FlashMask is unavailable")


def prefix_bounds(visible):
    """Compress a pi0.5 prefix/causal suffix into FlashMask column bounds.

    A valid key is visible from its first permitted query through the last
    valid query. Padded queries are unused and padded keys are always masked.
    """
    size = visible.shape[-1]
    if visible.ndim != 3 or visible.shape[-2] != size:
        raise ValueError("Expected square [B,S,S] attention visibility")
    first = visible.to(torch.int32).argmax(dim=1).to(torch.int32)
    active = visible.any(dim=1)
    lower = torch.where(active, size, 0).int()
    upper = torch.where(active, first, size).int()
    return torch.stack((lower, upper), -1).unsqueeze(1)


def flash_attention(query, key, value, bounds):
    """BHSD -> BSHD. Expand grouped keys on older GQA backward builds."""
    from flash_mask.flash_mask_interface import flash_mask_attn_func

    if (
        query.shape[1] != key.shape[1]
        and os.environ.get("PLATO_FLASH_NATIVE_GQA", "1") != "1"
    ):
        groups = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(groups, 1)
        value = value.repeat_interleave(groups, 1)
    dtype = (
        query.dtype
        if query.dtype in (torch.float16, torch.bfloat16)
        else torch.bfloat16
    )
    q, k, v = (t.transpose(1, 2).to(dtype).contiguous() for t in (query, key, value))
    if bounds is not None:
        bounds = bounds.expand(-1, key.shape[1], -1, -1).contiguous()
    return flash_mask_attn_func(q, k, v, startend_row_indices=bounds, causal=False).to(
        query.dtype
    )

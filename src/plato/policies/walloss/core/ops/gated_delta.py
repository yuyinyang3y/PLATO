"""GatedDeltaNet post-conv qkv pack / preprocess with backend dispatch.

Model code calls :func:`pack_gated_delta_qkv` / :func:`preprocess_gated_delta_inputs`
and stays oblivious to which backend runs. Backend selection is capability-based
and lives entirely here: the fused xcompute kernels are used when the loaded
build provides them (and inputs are CUDA), otherwise the pure-PyTorch
``*_pytorch`` fallbacks in this module run (also what the open-source export
ships and what the bitexact test exercises).

Note on qk L2 norm: the fused *preprocess* kernel applies the query/key L2 norm
itself and reports ``use_qk_l2norm_in_kernel=False`` so the downstream delta-rule
kernel skips it; the PyTorch path defers the L2 norm to the delta-rule kernel and
reports ``True``. So for equal downstream results,
``l2norm(pytorch_query) == kernel_query`` (and likewise for key).
"""

import os

import torch
import torch.nn.functional as F

try:
    from plato.training.kernels import use_xcompute

    if not use_xcompute():
        raise ImportError
    from xcompute import gated_delta_post_conv_pack as _xcompute_pack
except Exception:
    _xcompute_pack = None

try:
    from plato.training.kernels import use_xcompute

    if not use_xcompute():
        raise ImportError
    from xcompute import (
        gated_delta_post_conv_pack_preprocess as _xcompute_preprocess,
    )
except Exception:
    _xcompute_preprocess = None


def gated_delta_pack_available(reference_tensor: torch.Tensor) -> bool:
    """True iff the fused pack kernel can run for tensors like *reference_tensor*."""
    return _xcompute_pack is not None and reference_tensor.is_cuda


def gated_delta_preprocess_available(reference_tensor: torch.Tensor) -> bool:
    """True iff the fused preprocess kernel can run for *reference_tensor*."""
    return _xcompute_preprocess is not None and reference_tensor.is_cuda


def _gated_delta_preprocess_backend() -> str:
    """Return the requested post-conv preprocessing backend.

    ``auto`` preserves the training/default path.  ``pytorch`` is an explicit
    inference-parity/debug path which performs the same unpacking and gate math
    as the upstream Qwen3.5 implementation before calling the FLA delta-rule
    kernels.  Keeping this as an environment switch lets us A/B an existing
    checkpoint without changing its saved configuration or weights.
    """
    backend = os.environ.get("WALLX_GATED_DELTA_PREPROCESS", "auto").lower()
    if backend not in {"auto", "pytorch", "xcompute"}:
        raise ValueError(
            "WALLX_GATED_DELTA_PREPROCESS must be auto, pytorch, or xcompute; "
            f"got {backend!r}"
        )
    return backend


def pack_gated_delta_qkv_pytorch(
    module,
    mixed_qkv: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch split of post-conv mixed_qkv into per-head q/k/v."""
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv,
        [
            module.key_dim,
            module.key_dim,
            module.value_dim,
        ],
        dim=-1,
    )

    query = query.reshape(batch_size, seq_len, -1, module.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, module.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, module.head_v_dim)
    if module.num_v_heads // module.num_k_heads > 1:
        query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
        key = key.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
    return query, key, value


def preprocess_gated_delta_inputs_pytorch(
    module,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Pure-PyTorch pack + beta/g gates; defers qk L2 norm (returns ``True``)."""
    query, key, value = pack_gated_delta_qkv_pytorch(
        module, mixed_qkv, batch_size, seq_len
    )
    beta = b.sigmoid()
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    return query, key, value, beta, g, True


def pack_gated_delta_qkv(
    module,
    mixed_qkv: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split post-conv mixed_qkv into per-head q/k/v (fused kernel or PyTorch)."""
    if _xcompute_pack is not None and mixed_qkv.is_cuda:
        return _xcompute_pack(
            mixed_qkv,
            module.num_k_heads,
            module.num_v_heads,
            module.head_k_dim,
            module.head_v_dim,
        )
    return pack_gated_delta_qkv_pytorch(module, mixed_qkv, batch_size, seq_len)


def preprocess_gated_delta_inputs(
    module,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Pack q/k/v and compute beta/g gates (fused kernel or PyTorch).

    Returns ``(query, key, value, beta, g, use_qk_l2norm_in_kernel)``: the fused
    kernel already applies the qk L2 norm, so downstream must skip it
    (``use_qk_l2norm_in_kernel=False``); the PyTorch path leaves it to the
    delta-rule kernel (``True``).
    """
    backend = _gated_delta_preprocess_backend()
    if backend == "xcompute" and (
        _xcompute_preprocess is None or not mixed_qkv.is_cuda
    ):
        raise RuntimeError(
            "WALLX_GATED_DELTA_PREPROCESS=xcompute was requested but the "
            "xcompute preprocess kernel is unavailable for this tensor"
        )
    if backend != "pytorch" and _xcompute_preprocess is not None and mixed_qkv.is_cuda:
        query, key, value, beta, g = _xcompute_preprocess(
            mixed_qkv,
            b,
            a,
            module.A_log.float().contiguous(),
            module.dt_bias.float().contiguous(),
            module.num_k_heads,
            module.num_v_heads,
            module.head_k_dim,
            module.head_v_dim,
        )
        return query, key, value, beta, g, False

    return preprocess_gated_delta_inputs_pytorch(
        module, mixed_qkv, b, a, batch_size, seq_len
    )

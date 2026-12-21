"""Small loss reductions shared by VLA model variants."""

from __future__ import annotations

import torch


def reduce_isolated_branch_ce(
    token_losses: torch.Tensor,
    valid_mask: torch.Tensor,
    ar_mask: torch.Tensor,
    scene_mask: torch.Tensor,
    *,
    ar_weight: float,
    scene_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean-reduce AR and Scene independently, then apply their weights."""
    valid_mask = valid_mask.to(token_losses.device, dtype=torch.bool)
    ar_mask = ar_mask.to(token_losses.device, dtype=torch.bool) & valid_mask
    scene_mask = scene_mask.to(token_losses.device, dtype=torch.bool) & valid_mask
    if bool((ar_mask & scene_mask).any()):
        raise ValueError("AR and Scene loss masks must be disjoint")
    if bool((valid_mask & ~(ar_mask | scene_mask)).any()):
        raise ValueError("explicit AR/Scene loss masks do not cover every CE token")
    zero = token_losses.new_zeros(())
    ar_loss = token_losses[ar_mask].mean() if ar_mask.any() else zero
    scene_loss = token_losses[scene_mask].mean() if scene_mask.any() else zero
    weighted = ar_loss * float(ar_weight) + scene_loss * float(scene_weight)
    return weighted, ar_loss, scene_loss


__all__ = ["reduce_isolated_branch_ce"]

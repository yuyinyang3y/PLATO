"""Stage-aware representation, dynamics, and functional quantization losses."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = weight.to(value.dtype)
    while weight.dim() < value.dim():
        weight = weight.unsqueeze(-1)
    weight = weight.expand_as(value)
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def weighted_mean_per_sample(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = weight.to(value.dtype)
    while weight.dim() < value.dim():
        weight = weight.unsqueeze(-1)
    weight = weight.expand_as(value)
    return (value * weight).flatten(1).sum(1) / weight.flatten(1).sum(1).clamp_min(1.0)


def cosine_distance_per_sample(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    value = 1.0 - F.cosine_similarity(prediction, target, dim=-1)
    return value.flatten(1).mean(1)


def latent_distance(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    target = target.detach()
    l1 = F.smooth_l1_loss(prediction, target, reduction="none").flatten(1).mean(1)
    return l1, cosine_distance_per_sample(prediction, target)


class ReconstructionLoss(nn.Module):
    def __init__(self, config: Dict[str, Any], stage: str) -> None:
        super().__init__()
        self.stage = stage.lower()
        self.weights = dict(config["training"]["loss_weights"])

    @staticmethod
    def _confidence_and_masks(
        depth_target: torch.Tensor,
        confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if confidence.dim() == depth_target.dim() - 1:
            confidence = confidence.unsqueeze(-1)
        confidence = confidence.to(depth_target.dtype)
        valid_depth = torch.isfinite(depth_target) & (depth_target > 0)
        confidence = torch.where(
            torch.isfinite(confidence),
            confidence,
            torch.zeros_like(confidence),
        )
        confidence = confidence / confidence.mean(
            dim=(-3, -2),
            keepdim=True,
        ).clamp_min(1e-6)
        confidence = confidence.clamp(0.0, 10.0) * valid_depth.to(confidence.dtype)
        return confidence, valid_depth

    def _dense_losses(
        self,
        prediction: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        depth_pred = prediction["depth_pred"]
        depth_target = targets["depth_target"].to(depth_pred.dtype)
        confidence, _ = self._confidence_and_masks(
            depth_target,
            targets["depth_confidence"].to(depth_pred.dtype),
        )
        safe_depth = torch.nan_to_num(depth_target, nan=1e-5, posinf=1e5, neginf=1e-5)
        depth_error = F.smooth_l1_loss(
            torch.log(depth_pred.clamp_min(1e-5)),
            torch.log(safe_depth.clamp_min(1e-5)),
            reduction="none",
        )

        point_pred = prediction["pointmap_pred"]
        point_target = targets["pointmap_target"].to(point_pred.dtype)
        valid_point = torch.isfinite(point_target).all(dim=-1, keepdim=True)
        point_error = F.smooth_l1_loss(
            point_pred,
            torch.nan_to_num(point_target),
            reduction="none",
        )
        point_weight = confidence * valid_point.to(confidence.dtype)

        dino_pred = prediction["dino_pred"]
        dino_target = F.normalize(targets["dino_target"].to(dino_pred.dtype), dim=-1)
        view_valid = targets.get("view_valid")
        if view_valid is None:
            view_valid = torch.ones(
                depth_pred.shape[:2], device=depth_pred.device, dtype=torch.bool
            )
        view_weight = view_valid.to(depth_pred.dtype)[:, :, None, None, None]
        confidence = confidence * view_weight
        point_weight = point_weight * view_weight
        dino_error = 1.0 - F.cosine_similarity(dino_pred, dino_target, dim=-1)
        return {
            "depth": weighted_mean_per_sample(depth_error, confidence),
            "pointmap": weighted_mean_per_sample(point_error, point_weight),
            "dino": weighted_mean_per_sample(
                dino_error,
                view_valid[:, :, None, None],
            ),
        }

"""Frozen VGGT-Omega exposing all 24 layers plus dense distillation targets."""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


_DEFAULT_CONFIG = {
    "repo_path": None,
    "checkpoint_path": None,
    "image_resolution": 256,
    "dtype": "bfloat16",
    "depth": 24,
    "freeze": True,
    "preprocess_mode": "balanced",
    "patch_size": 16,
}


def _import_vggt(repo_path: Optional[str]):
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera

    return VGGTOmega, encoding_to_camera


def unproject_depth_to_world(
    depth: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
) -> torch.Tensor:
    depth_scalar = depth[..., 0] if depth.shape[-1] == 1 else depth
    batch, views, height, width = depth_scalar.shape
    ys = torch.arange(height, device=depth.device, dtype=depth.dtype)
    xs = torch.arange(width, device=depth.device, dtype=depth.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.view(1, 1, height, width).expand(batch, views, -1, -1)
    yy = yy.view(1, 1, height, width).expand(batch, views, -1, -1)

    fx = intrinsics[..., 0, 0, None, None]
    fy = intrinsics[..., 1, 1, None, None]
    cx = intrinsics[..., 0, 2, None, None]
    cy = intrinsics[..., 1, 2, None, None]
    camera_points = torch.stack(
        [
            (xx - cx) / fx * depth_scalar,
            (yy - cy) / fy * depth_scalar,
            depth_scalar,
        ],
        dim=-1,
    )
    rotation = extrinsics[..., :3, :3]
    translation = extrinsics[..., :3, 3]
    return torch.einsum(
        "bvij,bvhwj->bvhwi",
        rotation.transpose(-1, -2),
        camera_points - translation[:, :, None, None, :],
    )


class VGGTOmegaTeacherV3(nn.Module):
    """Run frozen VGGT once and expose a detached feature memory for every layer."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        cfg = {**_DEFAULT_CONFIG, **(config or {})}
        self.image_resolution = int(cfg["image_resolution"])
        self.depth = int(cfg.get("depth", 24))
        self.freeze = bool(cfg.get("freeze", True))
        self.preprocess_mode = str(cfg.get("preprocess_mode", "legacy_square"))
        self.patch_size = int(cfg.get("patch_size", 16))
        if self.preprocess_mode not in {"legacy_square", "balanced", "max_size"}:
            raise ValueError(
                "preprocess_mode must be one of legacy_square, balanced, max_size; "
                f"got {self.preprocess_mode!r}"
            )
        self.checkpoint_path = cfg.get("checkpoint_path")

        VGGTOmega, encoding_to_camera = _import_vggt(cfg.get("repo_path"))
        self._encoding_to_camera = encoding_to_camera
        self.vggt = VGGTOmega(
            enable_camera=True, enable_depth=True, enable_alignment=False
        )
        if self.vggt.aggregator.depth != self.depth:
            raise ValueError(
                f"configured VGGT depth={self.depth}, actual={self.vggt.aggregator.depth}"
            )
        # The upstream module already supports arbitrary cached layers. Asking it
        # to retain all layers avoids modifying the external VGGT repository.
        self.vggt.aggregator.cached_layer_indices = set(range(self.depth))

        if not self.checkpoint_path or not os.path.isfile(self.checkpoint_path):
            raise FileNotFoundError(
                f"VGGT-Omega checkpoint not found: {self.checkpoint_path!r}"
            )
        state = torch.load(
            self.checkpoint_path, map_location="cpu", mmap=True, weights_only=True
        )
        if (
            isinstance(state, dict)
            and "model" in state
            and not any(str(key).startswith("aggregator") for key in list(state)[:8])
        ):
            state = state["model"]
        missing, _unexpected = self.vggt.load_state_dict(state, strict=False)
        missing_enabled = [
            key
            for key in missing
            if key.startswith(("aggregator", "camera_head", "dense_head"))
        ]
        if missing_enabled:
            raise RuntimeError(f"enabled VGGT weights missing: {missing_enabled[:8]}")

        dtype_name = str(cfg.get("dtype", "bfloat16"))
        if dtype_name not in ("bfloat16", "float16"):
            raise ValueError(
                f"VGGT autocast dtype must be bfloat16 or float16, got {dtype_name!r}"
            )
        self.amp_dtype = getattr(torch, dtype_name)
        self._dino_cache = None
        self._dino_hook = self.vggt.aggregator.patch_embed.register_forward_hook(
            self._capture_dino
        )
        if self.freeze:
            self.vggt.eval()
            for parameter in self.vggt.parameters():
                parameter.requires_grad_(False)

    def _capture_dino(self, _module, _inputs, output):
        self._dino_cache = (
            output.get("x_norm_patchtokens") if isinstance(output, dict) else output
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.vggt.eval()
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor, with_labels: bool = True) -> Dict[str, Any]:
        if images.dim() == 4:
            images = images.unsqueeze(0)
        if images.dim() != 5:
            raise ValueError(f"images must be [B,V,3,H,W], got {tuple(images.shape)}")
        batch, views, _, height, width = images.shape
        if self.preprocess_mode == "legacy_square" and (
            height,
            width,
        ) != (self.image_resolution, self.image_resolution):
            raise ValueError(
                f"teacher expects {self.image_resolution}x{self.image_resolution}, "
                f"got {height}x{width}"
            )
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"teacher input {height}x{width} must be divisible by "
                f"patch_size={self.patch_size}"
            )
        device = next(self.vggt.parameters()).device
        images = images.to(device)
        self._dino_cache = None
        amp_dtype = self.amp_dtype
        if (
            device.type == "cuda"
            and amp_dtype == torch.bfloat16
            and not torch.cuda.is_bf16_supported()
        ):
            amp_dtype = torch.float16
        amp_context = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if device.type == "cuda"
            else nullcontext()
        )
        with amp_context:
            aggregated, patch_start = self.vggt.aggregator(images)
        if len(aggregated) != self.depth or any(value is None for value in aggregated):
            raise RuntimeError("VGGT did not return all configured layers")
        layer_features = [value.float().detach() for value in aggregated]
        patch_grid_shape = (height // self.patch_size, width // self.patch_size)
        output: Dict[str, Any] = {
            "context": {
                "layer_features": layer_features,
                "image_shape": (height, width),
                "patch_grid_shape": patch_grid_shape,
            }
        }
        if not with_labels:
            return output
        if self._dino_cache is None:
            raise RuntimeError("VGGT DINO hook did not capture patch features")

        autocast_off = (
            torch.autocast(device_type="cuda", enabled=False)
            if device.type == "cuda"
            else nullcontext()
        )
        with autocast_off:
            pose_encoding = self.vggt.camera_head(
                aggregated,
                patch_token_start=patch_start,
            )
            depth, confidence = self.vggt.dense_head(
                aggregated,
                images=images,
                patch_token_start=patch_start,
            )
        depth = depth.float()
        confidence = confidence.float()
        extrinsics, intrinsics = self._encoding_to_camera(
            pose_encoding.float(),
            (height, width),
        )
        pointmap = unproject_depth_to_world(
            depth,
            extrinsics.float(),
            intrinsics.float(),
        )
        dino = self._dino_cache.float().reshape(
            batch,
            views,
            -1,
            self._dino_cache.shape[-1],
        )
        grid_height, grid_width = patch_grid_shape
        if grid_height * grid_width != dino.shape[2]:
            raise RuntimeError(
                f"DINO patch count {dino.shape[2]} does not match "
                f"input patch grid {patch_grid_shape}"
            )
        output.update(
            {
                "depth_target": depth.detach(),
                "depth_confidence": confidence.detach(),
                "pointmap_target": pointmap.detach(),
                "dino_target": F.normalize(
                    dino.reshape(batch, views, grid_height, grid_width, -1),
                    dim=-1,
                ).detach(),
                "extrinsics": extrinsics.detach(),
                "intrinsics": intrinsics.detach(),
            }
        )
        return output

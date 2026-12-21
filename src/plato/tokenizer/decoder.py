"""DPT-style dense heads whose only context is the final student M tokens."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import SeparateCrossAttention


def _as_hw(value: int | Sequence[int], name: str) -> Tuple[int, int]:
    if isinstance(value, int):
        result = (int(value), int(value))
    else:
        if len(value) != 2:
            raise ValueError(f"{name} must contain (height, width), got {value!r}")
        result = (int(value[0]), int(value[1]))
    if result[0] <= 0 or result[1] <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _coordinate_features(
    grid_shape: Tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    grid_height, grid_width = grid_shape
    ys = torch.linspace(-1.0, 1.0, grid_height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, grid_width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
    pieces = [base]
    for frequency in (1.0, 2.0, 4.0, 8.0):
        angle = math.pi * frequency * base
        pieces.extend([torch.sin(angle), torch.cos(angle)])
    return torch.cat(pieces, dim=-1)


@dataclass
class CameraCondition:
    """Explicit fixed-slot camera condition used to construct decoder queries."""

    role_ids: torch.Tensor
    intrinsics: torch.Tensor
    extrinsics: torch.Tensor
    pose_valid: torch.Tensor
    view_valid: torch.Tensor
    reference_role_ids: torch.Tensor | None = None

    def to(self, device: torch.device) -> "CameraCondition":
        return CameraCondition(
            role_ids=self.role_ids.to(device),
            intrinsics=self.intrinsics.to(device),
            extrinsics=self.extrinsics.to(device),
            pose_valid=self.pose_valid.to(device),
            view_valid=self.view_valid.to(device),
            reference_role_ids=(
                None
                if self.reference_role_ids is None
                else self.reference_role_ids.to(device)
            ),
        )


class SpatialQueryAdapter(nn.Module):
    """Build spatial queries from role semantics and explicit camera geometry."""

    def __init__(
        self,
        latent_dim: int,
        grid_size: int,
        max_views: int,
        num_heads: int,
        num_camera_roles: int = 4,
        camera_pose_dropout: float = 0.8,
        ffn_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.grid_size = int(grid_size)
        self.max_views = int(max_views)
        self.base_query = nn.Parameter(
            torch.randn(grid_size * grid_size, latent_dim) * 0.02
        )
        self.query_embed = nn.Parameter(torch.randn(1, latent_dim) * 0.02)
        self.role_embed = nn.Embedding(num_camera_roles, latent_dim)
        self.camera_pose_dropout = float(camera_pose_dropout)
        if not 0.0 <= self.camera_pose_dropout <= 1.0:
            raise ValueError("camera_pose_dropout must be in [0,1]")
        self.geometry_mlp = nn.Sequential(
            nn.Linear(13, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.null_pose_embed = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.coord_proj = nn.Sequential(
            nn.Linear(18, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.cross_attn = SeparateCrossAttention(latent_dim, latent_dim, num_heads)
        self.ffn_norm = nn.LayerNorm(latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, int(latent_dim * ffn_ratio)),
            nn.GELU(),
            nn.Linear(int(latent_dim * ffn_ratio), latent_dim),
        )
        self.out_norm = nn.LayerNorm(latent_dim)

    def _resized_base_query(self, grid_shape: Tuple[int, int]) -> torch.Tensor:
        if grid_shape == (self.grid_size, self.grid_size):
            return self.base_query
        query = (
            self.base_query.reshape(self.grid_size, self.grid_size, self.latent_dim)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        query = F.interpolate(
            query,
            size=grid_shape,
            mode="bicubic",
            align_corners=False,
        )
        return query.squeeze(0).permute(1, 2, 0).reshape(-1, self.latent_dim)

    @staticmethod
    def _geometry_features(
        cameras: CameraCondition,
        image_shape: Tuple[int, int],
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        extrinsics = cameras.extrinsics.to(dtype)
        intrinsics = cameras.intrinsics.to(dtype)
        rotation_wc = extrinsics[..., :3, :3]
        translation_wc = extrinsics[..., :3, 3]
        rotation_cw = rotation_wc.transpose(-1, -2)
        center_world = -torch.einsum("bvij,bvj->bvi", rotation_cw, translation_wc)
        row6d = rotation_cw[..., :2, :].reshape(*rotation_cw.shape[:2], 6)

        reference_mask = (
            cameras.view_valid & cameras.pose_valid & cameras.role_ids.eq(0)
        )
        reference_index = reference_mask.to(torch.int64).argmax(dim=1)
        batch_index = torch.arange(center_world.shape[0], device=center_world.device)
        reference_center = center_world[batch_index, reference_index]
        relative_translation = center_world - reference_center[:, None, :]
        baseline = torch.linalg.vector_norm(relative_translation, dim=-1)
        non_reference = cameras.view_valid & cameras.pose_valid & ~reference_mask
        baseline = torch.where(
            non_reference, baseline, torch.full_like(baseline, float("nan"))
        )
        baseline_scale = torch.nanmedian(baseline, dim=1).values
        baseline_scale = torch.nan_to_num(baseline_scale, nan=1.0).clamp_min(1e-4)
        relative_translation = relative_translation / baseline_scale[:, None, None]

        height, width = image_shape
        normalized_intrinsics = torch.stack(
            [
                intrinsics[..., 0, 0] / float(width),
                intrinsics[..., 1, 1] / float(height),
                intrinsics[..., 0, 2] / float(width),
                intrinsics[..., 1, 2] / float(height),
            ],
            dim=-1,
        )
        geometry = torch.cat(
            [row6d, relative_translation, normalized_intrinsics], dim=-1
        )
        finite = torch.isfinite(geometry).all(dim=-1)
        valid = (
            cameras.view_valid
            & cameras.pose_valid
            & finite
            & reference_mask.any(dim=1, keepdim=True)
        )
        return torch.nan_to_num(geometry), valid

    def forward(
        self,
        scene_tokens: torch.Tensor,
        cameras: CameraCondition,
        image_shape: Tuple[int, int],
        grid_shape: Tuple[int, int] | None = None,
    ) -> torch.Tensor:
        batch = scene_tokens.shape[0]
        views = cameras.role_ids.shape[1]
        if cameras.role_ids.shape[0] != batch or not 1 <= views <= self.max_views:
            raise ValueError(
                f"camera role_ids must have at most [{self.max_views}], "
                f"got {tuple(cameras.role_ids.shape)}"
            )
        grid_shape = grid_shape or (self.grid_size, self.grid_size)
        coords = self.coord_proj(
            _coordinate_features(
                grid_shape,
                scene_tokens.device,
                scene_tokens.dtype,
            )
        )
        base = self._resized_base_query(grid_shape) + coords + self.query_embed
        geometry, pose_valid = self._geometry_features(
            cameras, image_shape, scene_tokens.dtype
        )
        if self.training and self.camera_pose_dropout > 0:
            keep = (
                torch.rand_like(pose_valid, dtype=torch.float32)
                >= self.camera_pose_dropout
            )
            pose_valid = pose_valid & keep
        geometry_embed = self.geometry_mlp(geometry)
        geometry_embed = torch.where(
            pose_valid[..., None],
            geometry_embed,
            self.null_pose_embed.to(geometry_embed.dtype),
        )
        all_views = []
        for view_index in range(views):
            query = (
                base
                + self.role_embed(cameras.role_ids[:, view_index])[:, None, :]
                + geometry_embed[:, view_index, None, :]
            )
            query = query.expand(batch, -1, -1)
            query = query + self.cross_attn(query, scene_tokens)
            query = query + self.ffn(self.ffn_norm(query))
            all_views.append(self.out_norm(query))
        output = torch.stack(all_views, dim=1)
        return output.reshape(
            batch,
            views,
            grid_shape[0],
            grid_shape[1],
            self.latent_dim,
        )


class ResidualConvUnit(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = self.conv1(F.gelu(value))
        residual = self.conv2(F.gelu(residual))
        return value + residual


class SingleScaleLatentDPTHead(nn.Module):
    """Expand the final scene tokens once, then refine a single spatial scale."""

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        output_resolution: int | Sequence[int],
        patch_grid_size: int = 16,
        max_views: int = 4,
        num_heads: int = 16,
        features: int = 256,
        upsample_factor: int = 1,
        num_refinement_blocks: int = 2,
        output_activation: str = "none",
        build_adapter: bool = True,
        camera_pose_dropout: float = 0.8,
        num_camera_roles: int = 4,
    ) -> None:
        super().__init__()
        if upsample_factor <= 0:
            raise ValueError("upsample_factor must be positive")
        if num_refinement_blocks <= 0:
            raise ValueError("num_refinement_blocks must be positive")
        self.output_dim = int(output_dim)
        self.output_resolution = _as_hw(output_resolution, "output_resolution")
        self.output_activation = str(output_activation)
        self.adapter = (
            SpatialQueryAdapter(
                latent_dim=latent_dim,
                grid_size=patch_grid_size,
                max_views=max_views,
                num_heads=num_heads,
                camera_pose_dropout=camera_pose_dropout,
                num_camera_roles=num_camera_roles,
            )
            if build_adapter
            else None
        )
        self.input_proj = nn.Conv2d(latent_dim, features, 1)
        self.upsample = (
            nn.Identity()
            if upsample_factor == 1
            else nn.ConvTranspose2d(
                features,
                features,
                kernel_size=upsample_factor,
                stride=upsample_factor,
            )
        )
        self.refine = nn.Sequential(
            *[ResidualConvUnit(features) for _ in range(num_refinement_blocks)]
        )
        self.output_proj = nn.Sequential(
            nn.Conv2d(features, features, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(features, self.output_dim, 1),
        )

    def forward(
        self,
        final: torch.Tensor,
        cameras: CameraCondition | None = None,
        patch_grid_shape: Tuple[int, int] | None = None,
        output_shape: Tuple[int, int] | None = None,
        spatial_grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if final.dim() != 3:
            raise ValueError(f"final latent must be [B,M,D], got {tuple(final.shape)}")
        batch = final.shape[0]
        if spatial_grid is None:
            if self.adapter is None or cameras is None or output_shape is None:
                raise ValueError(
                    "head requires shared spatial_grid or cameras and output_shape"
                )
            spatial_grid = self.adapter(final, cameras, output_shape, patch_grid_shape)
        grid = spatial_grid
        num_views = grid.shape[1]
        feature = grid.permute(0, 1, 4, 2, 3).reshape(
            batch * num_views,
            grid.shape[-1],
            grid.shape[2],
            grid.shape[3],
        )
        feature = self.refine(self.upsample(self.input_proj(feature)))
        output = self.output_proj(feature)
        output_shape = output_shape or self.output_resolution
        if tuple(output.shape[-2:]) != tuple(output_shape):
            output = F.interpolate(
                output,
                size=output_shape,
                mode="bilinear",
                align_corners=True,
            )
        output = output.permute(0, 2, 3, 1).reshape(
            batch,
            num_views,
            output_shape[0],
            output_shape[1],
            self.output_dim,
        )
        if self.output_activation == "positive":
            output = F.softplus(output) + 1e-4
        elif self.output_activation == "normalize":
            output = F.normalize(output, dim=-1)
        elif self.output_activation != "none":
            raise ValueError(f"unknown output_activation={self.output_activation!r}")
        return output


class MultiTaskFinalLatentDecoder(nn.Module):
    """Three independent single-scale heads that read only the final latent."""

    def __init__(
        self,
        latent_dim: int = 1024,
        patch_grid_size: int = 16,
        max_views: int = 4,
        num_heads: int = 16,
        features: int = 256,
        geometry_upsample_factor: int = 4,
        num_refinement_blocks: int = 2,
        geometry_resolution: int = 256,
        semantic_grid_size: int = 16,
        dino_dim: int = 1024,
        camera_pose_dropout: float = 0.8,
        num_camera_roles: int = 4,
    ) -> None:
        super().__init__()
        common = dict(
            latent_dim=latent_dim,
            patch_grid_size=patch_grid_size,
            max_views=max_views,
            num_heads=num_heads,
            features=features,
            num_refinement_blocks=num_refinement_blocks,
            build_adapter=False,
        )
        self.adapter = SpatialQueryAdapter(
            latent_dim=latent_dim,
            grid_size=patch_grid_size,
            max_views=max_views,
            num_heads=num_heads,
            camera_pose_dropout=camera_pose_dropout,
            num_camera_roles=num_camera_roles,
        )
        self.depth_head = SingleScaleLatentDPTHead(
            output_dim=1,
            output_resolution=geometry_resolution,
            upsample_factor=geometry_upsample_factor,
            output_activation="positive",
            **common,
        )
        self.pointmap_head = SingleScaleLatentDPTHead(
            output_dim=3,
            output_resolution=geometry_resolution,
            upsample_factor=geometry_upsample_factor,
            **common,
        )
        self.dino_head = SingleScaleLatentDPTHead(
            output_dim=dino_dim,
            output_resolution=semantic_grid_size,
            upsample_factor=1,
            output_activation="normalize",
            **common,
        )

    def forward(
        self,
        final: torch.Tensor,
        cameras: CameraCondition,
        image_shape: Tuple[int, int] | None = None,
        patch_grid_shape: Tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        if patch_grid_shape is None and image_shape is not None:
            patch_grid_shape = (
                max(
                    1,
                    round(
                        image_shape[0]
                        * self.dino_head.output_resolution[0]
                        / self.depth_head.output_resolution[0]
                    ),
                ),
                max(
                    1,
                    round(
                        image_shape[1]
                        * self.dino_head.output_resolution[1]
                        / self.depth_head.output_resolution[1]
                    ),
                ),
            )
        geometry_shape = image_shape
        semantic_shape = patch_grid_shape
        if image_shape is None:
            image_shape = self.depth_head.output_resolution
            geometry_shape = image_shape
        shared_grid = self.adapter(
            final,
            cameras,
            image_shape=image_shape,
            grid_shape=patch_grid_shape,
        )
        return {
            "depth_pred": self.depth_head(
                final,
                cameras,
                patch_grid_shape,
                geometry_shape,
                spatial_grid=shared_grid,
            ),
            "pointmap_pred": self.pointmap_head(
                final,
                cameras,
                patch_grid_shape,
                geometry_shape,
                spatial_grid=shared_grid,
            ),
            "dino_pred": self.dino_head(
                final,
                cameras,
                patch_grid_shape,
                semantic_shape,
                spatial_grid=shared_grid,
            ),
        }

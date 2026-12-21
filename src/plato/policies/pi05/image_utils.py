"""Image utilities for PI0 (no JAX dependency)."""

import torch
import torch.nn.functional as F


def resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Resize images to target height and width without distortion by padding.

    Args:
        images: Tensor of shape [B, H, W, C] or [B, C, H, W]
        height: Target height
        width: Target width

    Returns:
        Resized and padded images
    """
    # Handle both [B, H, W, C] and [B, C, H, W] formats
    is_channels_first = images.ndim == 4 and images.shape[1] == 3

    if is_channels_first:
        # Convert to [B, H, W, C] for processing
        images = images.permute(0, 2, 3, 1)

    cur_height, cur_width = images.shape[1:3]

    # Calculate resize ratio
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    # Resize
    images_permuted = images.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
    resized = F.interpolate(
        images_permuted,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    )
    resized = resized.permute(0, 2, 3, 1)  # [B, C, H, W] -> [B, H, W, C]

    # Calculate padding
    pad_h = height - resized_height
    pad_w = width - resized_width
    pad_h0 = pad_h // 2
    pad_h1 = pad_h - pad_h0
    pad_w0 = pad_w // 2
    pad_w1 = pad_w - pad_w0

    # Pad (pad format: (left, right, top, bottom))
    padded = F.pad(
        resized,
        (0, 0, pad_w0, pad_w1, pad_h0, pad_h1),
        mode="constant",
        value=-1.0 if images.dtype == torch.float32 else 0,
    )

    # Convert back if needed
    if is_channels_first:
        padded = padded.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]

    return padded

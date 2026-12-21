"""Training transforms shared by LeRobot and the original vision processors."""

from __future__ import annotations
import math
import random
from typing import Callable, Dict, Any, Tuple, Optional
import torch
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from PIL import Image
import numpy as np


class _SeededCompose:
    """Compose that seeds torch RNG before applying transforms for reproducibility."""

    def __init__(self, transforms):
        self._transforms = T.Compose(transforms)
        self._seed = None

    def set_seed(self, seed: int):
        self._seed = seed

    def __call__(self, img):
        if self._seed is not None:
            torch.random.default_generator.manual_seed(self._seed)
        return self._transforms(img)


class VisionProcessorMixin:
    """Mixin providing shared resize/transform helpers for vision processors.

    Expects the using class to define ``image_factor``, ``min_pixels``,
    ``max_pixels``, ``resolution``, and ``cam_augmentation_args`` attributes.
    """

    image_factor: int
    min_pixels: int
    max_pixels: int
    resolution: Dict[str, int]
    cam_augmentation_args: Dict[str, Any]

    def _compute_resize_dims(
        self, orig_height: int, orig_width: int, cam_type: Any
    ) -> Tuple[int, int]:
        """Compute target (resized_height, resized_width) for a camera."""
        target_size = self.resolution.get(str(cam_type), -1)
        if target_size != -1:
            if orig_width > orig_height:
                new_width = target_size
                new_height = int(target_size * orig_height / orig_width)
            else:
                new_height = target_size
                new_width = int(target_size * orig_width / orig_height)
        else:
            new_width, new_height = orig_width, orig_height

        return smart_resize(
            new_height,
            new_width,
            factor=self.image_factor,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

    def _build_transform(
        self, resized_height: int, resized_width: int, is_train: bool
    ) -> Callable:
        """Build a torchvision transform pipeline."""
        if is_train and self.cam_augmentation_args:
            resized_ratio = resized_width / max(resized_height, 1)
            rel_ratio = self.cam_augmentation_args.get(
                "random_resized_crop_relative_ratio", (0.9, 1.1)
            )
            crop_ratio = [resized_ratio * rel_ratio[0], resized_ratio * rel_ratio[1]]
            rotation_deg = self.cam_augmentation_args.get("rotation_degrees", 5)
            crop_scale = self.cam_augmentation_args.get(
                "random_resized_crop_scale", (0.9, 1.0)
            )

            transforms_list = [
                T.RandomRotation(degrees=(-rotation_deg, rotation_deg)),
                T.RandomResizedCrop(
                    (resized_height, resized_width),
                    scale=crop_scale,
                    ratio=crop_ratio,
                    interpolation=InterpolationMode.BICUBIC,
                ),
                T.ColorJitter(
                    brightness=self.cam_augmentation_args.get(
                        "color_jitter_brightness", 0.1
                    ),
                    contrast=self.cam_augmentation_args.get(
                        "color_jitter_contrast", 0.1
                    ),
                    saturation=self.cam_augmentation_args.get(
                        "color_jitter_saturation", 0.1
                    ),
                    hue=self.cam_augmentation_args.get("color_jitter_hue", 0.05),
                ),
            ]
        else:
            transforms_list = [
                T.Resize(
                    (resized_height, resized_width),
                    interpolation=InterpolationMode.BICUBIC,
                ),
            ]

        if is_train and self.cam_augmentation_args:
            return _SeededCompose(transforms_list)
        return T.Compose(transforms_list)


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 56 * 56,
    max_pixels: int = 1280 * 28 * 28,
) -> Tuple[int, int]:
    """Qwen-style smart resize: find the closest ``(h, w)`` that are multiples
    of *factor* while keeping pixel count within ``[min_pixels, max_pixels]``.

    Standalone re-implementation so we do not depend on ``qwen_vl_utils``.
    """
    if height < 1 or width < 1:
        return factor, factor

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)

    if h_bar * w_bar > max_pixels:
        scale = math.sqrt(max_pixels / (height * width))
        h_bar = max(factor, round(height * scale / factor) * factor)
        w_bar = max(factor, round(width * scale / factor) * factor)

    if h_bar * w_bar < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, round(height * scale / factor) * factor)
        w_bar = max(factor, round(width * scale / factor) * factor)

    return h_bar, w_bar


class RGBTransform(VisionProcessorMixin):
    def __init__(self, augmentation=None, *, factor=28):
        self.resolution = {"rgb": 224}
        self.image_factor = factor
        self.min_pixels = 4 * factor**2
        self.max_pixels = (1280 if factor == 28 else 16384) * factor**2
        self.cam_augmentation_args = augmentation

    def __call__(self, views, training=True, seed=None):
        seed = random.getrandbits(32) if seed is None else seed
        result = {}
        with torch.random.fork_rng(devices=[]):
            for role, frame in views.items():
                image = (
                    frame.convert("RGB")
                    if isinstance(frame, Image.Image)
                    else Image.fromarray(np.asarray(frame)).convert("RGB")
                )
                h, w = self._compute_resize_dims(image.height, image.width, "rgb")
                transform = self._build_transform(h, w, training)
                if hasattr(transform, "set_seed"):
                    transform.set_seed(seed)
                result[role] = transform(image)
        return result

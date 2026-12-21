"""LIBERO-Plus-inspired image augmentation for DatasetV2 training.

The official LIBERO-Plus camera variants are rendered from modified MuJoCo
camera poses.  Offline RGB training data cannot recover newly visible content,
so this module deliberately implements an image-space projective proxy.  The
sensor corruptions preserve the official five families and ten severity
levels, but use vectorized Torch/NumPy operators suitable for data workers.

The processor is opt-in.  Existing ``qwen3_5`` configurations never import it
through their YAML type and therefore retain their previous behavior.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

_CATEGORIES = ("base", "camera", "noise")
_CAMERA_FAMILIES = (
    "orbit_horizontal",
    "orbit_horizontal_vertical",
    "distance",
    "look_direction",
)
_NOISE_FAMILIES = (
    "motion_blur",
    "gaussian_blur",
    "zoom_blur",
    "fog",
    "glass_blur",
)

_DEFAULT_ARGS: Dict[str, Any] = {
    "enabled": False,
    "category_probabilities": {"base": 0.34, "camera": 0.33, "noise": 0.33},
    "target_camera_types": ["face_view"],
    "camera": {
        "families": {name: 0.25 for name in _CAMERA_FAMILIES},
        "horizontal_degrees": [-75.0, 75.0],
        "vertical_degrees": 15.0,
        "distance_scale": [1.15, 2.0],
        "look_degrees": [2.0, 4.0, 6.0, 8.0, 10.0],
        "padding_mode": "reflection",
    },
    "noise": {
        "families": {name: 0.2 for name in _NOISE_FAMILIES},
        "severity": [1, 10],
    },
}

_MOTION_PARAMETERS = (
    (5, 2),
    (8, 3),
    (10, 4),
    (12, 5),
    (15, 6),
    (18, 8),
    (20, 10),
    (25, 12),
    (30, 15),
    (35, 20),
)
_FOG_PARAMETERS = (
    (0.5, 3.0),
    (1.0, 2.8),
    (1.5, 2.5),
    (2.0, 2.2),
    (2.5, 2.0),
    (3.0, 1.8),
    (3.5, 1.6),
    (4.0, 1.5),
    (4.5, 1.4),
    (5.0, 1.3),
)
_GLASS_PARAMETERS = (
    (0.5, 1, 3),
    (0.7, 1, 3),
    (0.9, 2, 3),
    (1.0, 2, 2),
    (1.1, 3, 2),
    (1.3, 3, 2),
    (1.5, 4, 2),
    (1.8, 4, 2),
    (2.2, 5, 1),
    (2.5, 5, 1),
)
_ZOOM_PARAMETERS = (
    (1.11, 0.01),
    (1.16, 0.01),
    (1.21, 0.02),
    (1.26, 0.02),
    (1.31, 0.03),
    (1.36, 0.01),
    (1.41, 0.01),
    (1.46, 0.02),
    (1.51, 0.02),
    (1.56, 0.03),
)


@dataclass(frozen=True)
class LiberoPlusAugmentationSpec:
    """One sample-level augmentation decision."""

    category: str
    family: Optional[str] = None
    severity: Optional[int] = None
    parameters: tuple[float, ...] = ()


def _strict_keys(value: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"{label} contains unknown keys: {sorted(unknown)}")


def _validate_weights(
    value: Mapping[str, Any], names: tuple[str, ...], label: str
) -> Dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(names):
        raise ValueError(f"{label} must contain exactly {list(names)}")
    result = {name: float(value[name]) for name in names}
    if any(weight < 0.0 for weight in result.values()):
        raise ValueError(f"{label} weights must be non-negative")
    if not math.isclose(sum(result.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"{label} weights must sum to 1.0")
    return result


def _two_numbers(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must contain exactly two numbers")
    return float(value[0]), float(value[1])


def _merge_and_validate_args(value: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    args = copy.deepcopy(_DEFAULT_ARGS)
    if value is None:
        return args
    if not isinstance(value, Mapping):
        raise TypeError("liberoplus_augmentation_args must be a mapping")
    _strict_keys(
        value,
        {"enabled", "category_probabilities", "target_camera_types", "camera", "noise"},
        "liberoplus_augmentation_args",
    )
    for key, item in value.items():
        if key in {"camera", "noise"} and isinstance(item, Mapping):
            args[key].update(item)
        else:
            args[key] = copy.deepcopy(item)

    if not isinstance(args["enabled"], bool):
        raise TypeError("liberoplus_augmentation_args.enabled must be boolean")
    args["category_probabilities"] = _validate_weights(
        args["category_probabilities"], _CATEGORIES, "category_probabilities"
    )
    cameras = args["target_camera_types"]
    if not isinstance(cameras, (list, tuple)) or not cameras:
        raise ValueError("target_camera_types must be a non-empty list")
    if not all(isinstance(camera, str) and camera for camera in cameras):
        raise ValueError("target_camera_types entries must be non-empty strings")
    args["target_camera_types"] = tuple(cameras)

    camera = args["camera"]
    _strict_keys(
        camera,
        {
            "families",
            "horizontal_degrees",
            "vertical_degrees",
            "distance_scale",
            "look_degrees",
            "padding_mode",
        },
        "camera augmentation",
    )
    camera["families"] = _validate_weights(
        camera["families"], _CAMERA_FAMILIES, "camera.families"
    )
    horizontal = _two_numbers(camera["horizontal_degrees"], "horizontal_degrees")
    if not horizontal[0] < 0.0 < horizontal[1]:
        raise ValueError("horizontal_degrees must straddle zero")
    camera["horizontal_degrees"] = horizontal
    camera["vertical_degrees"] = float(camera["vertical_degrees"])
    if camera["vertical_degrees"] <= 0.0:
        raise ValueError("vertical_degrees must be positive")
    distance = _two_numbers(camera["distance_scale"], "distance_scale")
    if not 1.0 < distance[0] <= distance[1]:
        raise ValueError("distance_scale must satisfy 1 < min <= max")
    camera["distance_scale"] = distance
    look = camera["look_degrees"]
    if not isinstance(look, (list, tuple)) or not look:
        raise ValueError("look_degrees must be a non-empty list")
    camera["look_degrees"] = tuple(float(item) for item in look)
    if any(item <= 0.0 for item in camera["look_degrees"]):
        raise ValueError("look_degrees values must be positive")
    if camera["padding_mode"] != "reflection":
        raise ValueError("camera.padding_mode must be reflection")

    noise = args["noise"]
    _strict_keys(noise, {"families", "severity"}, "noise augmentation")
    noise["families"] = _validate_weights(
        noise["families"], _NOISE_FAMILIES, "noise.families"
    )
    severity_values = _two_numbers(noise["severity"], "noise.severity")
    if any(not float(value).is_integer() for value in severity_values):
        raise ValueError("noise.severity endpoints must be integers")
    severity = int(severity_values[0]), int(severity_values[1])
    if not 1 <= severity[0] <= severity[1] <= 10:
        raise ValueError("noise.severity must lie within [1, 10]")
    noise["severity"] = severity
    return args


def _weighted_choice(rng: random.Random, weights: Mapping[str, float]) -> str:
    point = rng.random()
    cumulative = 0.0
    last = next(reversed(weights))
    for name, weight in weights.items():
        cumulative += float(weight)
        if point < cumulative:
            return name
    return last


def _frame_to_tensor(frame: Any) -> torch.Tensor:
    if isinstance(frame, Image.Image):
        array = np.asarray(frame.convert("RGB"), dtype=np.uint8)
    else:
        array = np.asarray(frame)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        if array.shape[-1] > 3:
            array = array[..., :3]
        if array.dtype != np.uint8:
            scale = 255.0 if array.size and float(np.nanmax(array)) <= 1.0 else 1.0
            array = np.clip(array * scale, 0.0, 255.0).astype(np.uint8)
    return torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).float() / 255.0


def _tensor_to_frame(tensor: torch.Tensor) -> np.ndarray:
    return (
        tensor.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )


def _gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    height, width = image.shape[-2:]
    max_kernel = min(height, width)
    if max_kernel % 2 == 0:
        max_kernel -= 1
    kernel = min(max_kernel, 2 * int(math.ceil(3.0 * sigma)) + 1)
    kernel = max(3, kernel | 1)
    return TF.gaussian_blur(image, [kernel, kernel], [float(sigma), float(sigma)])


def _motion_blur(
    image: torch.Tensor, severity: int, rng: np.random.Generator
) -> torch.Tensor:
    radius, sigma = _MOTION_PARAMETERS[severity - 1]
    height, width = image.shape[-2:]
    radius = min(radius, max(1, min(height, width) - 1))
    angle = math.radians(float(rng.uniform(-45.0, 45.0)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    parallel = xx * math.cos(angle) + yy * math.sin(angle)
    perpendicular = -xx * math.sin(angle) + yy * math.cos(angle)
    line_width = max(0.5, float(sigma) / 3.0)
    kernel = torch.exp(-0.5 * (perpendicular / line_width).square())
    kernel = kernel * (parallel.abs() <= float(radius))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    kernel = kernel.expand(image.shape[0], 1, -1, -1)
    padded = F.pad(
        image.unsqueeze(0),
        (radius, radius, radius, radius),
        mode="reflect",
    )
    return F.conv2d(padded, kernel, groups=image.shape[0]).squeeze(0)


def _zoom_blur(image: torch.Tensor, severity: int) -> torch.Tensor:
    stop, step = _ZOOM_PARAMETERS[severity - 1]
    factors = np.arange(1.0, stop, step, dtype=np.float32)
    height, width = image.shape[-2:]
    result = image.clone()
    for factor in factors:
        new_height = max(height, int(math.ceil(height * float(factor))))
        new_width = max(width, int(math.ceil(width * float(factor))))
        enlarged = F.interpolate(
            image.unsqueeze(0),
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        top = (new_height - height) // 2
        left = (new_width - width) // 2
        result += enlarged[:, top : top + height, left : left + width]
    return result / float(len(factors) + 1)


def _fractal_noise(
    height: int, width: int, decay: float, rng: np.random.Generator
) -> torch.Tensor:
    size = 1 << int(math.ceil(math.log2(max(height, width, 2))))
    result = torch.zeros((1, 1, height, width), dtype=torch.float32)
    amplitude = 1.0
    total = 0.0
    grid_size = 2
    while grid_size <= size:
        coarse = torch.from_numpy(
            rng.uniform(0.0, 1.0, size=(1, 1, grid_size, grid_size)).astype(np.float32)
        )
        layer = F.interpolate(
            coarse,
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        )
        result += amplitude * layer
        total += amplitude
        amplitude /= float(decay)
        grid_size *= 2
    result = result / max(total, 1e-12)
    result -= result.amin()
    result /= result.amax().clamp_min(1e-12)
    return result.squeeze(0)


def _fog(image: torch.Tensor, severity: int, rng: np.random.Generator) -> torch.Tensor:
    strength, decay = _FOG_PARAMETERS[severity - 1]
    maximum = float(image.max())
    noise = _fractal_noise(image.shape[-2], image.shape[-1], decay, rng)
    fogged = image + float(strength) * noise
    return fogged * maximum / max(maximum + float(strength), 1e-12)


def _glass_blur(
    image: torch.Tensor, severity: int, rng: np.random.Generator
) -> torch.Tensor:
    sigma, max_delta, iterations = _GLASS_PARAMETERS[severity - 1]
    result = _gaussian_blur(image, float(sigma))
    height, width = result.shape[-2:]
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    for _ in range(int(iterations)):
        dx = rng.integers(-max_delta, max_delta + 1, size=(height, width))
        dy = rng.integers(-max_delta, max_delta + 1, size=(height, width))
        src_x = torch.from_numpy(np.clip(xx + dx, 0, width - 1)).long()
        src_y = torch.from_numpy(np.clip(yy + dy, 0, height - 1)).long()
        result = result[:, src_y, src_x]
    return _gaussian_blur(result, float(sigma))


def _apply_noise(frame: Any, family: str, severity: int, seed: int) -> np.ndarray:
    image = _frame_to_tensor(frame)
    rng = np.random.default_rng(int(seed) & ((1 << 63) - 1))
    if family == "motion_blur":
        result = _motion_blur(image, severity, rng)
    elif family == "gaussian_blur":
        result = _gaussian_blur(image, float(severity))
    elif family == "zoom_blur":
        result = _zoom_blur(image, severity)
    elif family == "fog":
        result = _fog(image, severity, rng)
    elif family == "glass_blur":
        result = _glass_blur(image, severity, rng)
    else:
        raise ValueError(f"unknown noise family: {family}")
    return _tensor_to_frame(result)


def _apply_camera_proxy(frame: Any, spec: LiberoPlusAugmentationSpec) -> np.ndarray:
    image = _frame_to_tensor(frame)
    height, width = image.shape[-2:]
    ys = torch.linspace(-1.0, 1.0, height)
    xs = torch.linspace(-1.0, 1.0, width)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    if spec.family == "orbit_horizontal":
        (angle,) = spec.parameters
        u = float(angle) / 75.0
        denominator = 1.0 + 0.15 * u * xx
        sample_x = (xx + 0.20 * u + 0.15 * u * yy) / denominator
        sample_y = yy / denominator
    elif spec.family == "orbit_horizontal_vertical":
        angle, vertical = spec.parameters
        u = float(angle) / 75.0
        v = float(vertical) / 15.0
        denominator = 1.0 + 0.15 * u * xx + 0.10 * v * yy
        sample_x = (xx + 0.20 * u + 0.15 * u * yy) / denominator
        sample_y = (yy + 0.10 * v + 0.10 * v * xx) / denominator
    elif spec.family == "distance":
        (scale,) = spec.parameters
        sample_x = xx * float(scale)
        sample_y = yy * float(scale)
    elif spec.family == "look_direction":
        yaw, pitch = spec.parameters
        u = float(yaw) / 10.0
        v = float(pitch) / 10.0
        denominator = 1.0 + 0.08 * u * xx + 0.08 * v * yy
        sample_x = (xx + 0.15 * u + 0.08 * u * yy) / denominator
        sample_y = (yy + 0.15 * v + 0.08 * v * xx) / denominator
    else:
        raise ValueError(f"unknown camera family: {spec.family}")

    grid = torch.stack((sample_x, sample_y), dim=-1).unsqueeze(0)
    warped = F.grid_sample(
        image.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=True,
    ).squeeze(0)
    return _tensor_to_frame(warped)


def _derived_seed(seed: int, camera_index: int, frame_index: int) -> int:
    value = int(seed) & ((1 << 64) - 1)
    value ^= (camera_index + 1) * 0x9E3779B185EBCA87
    value ^= (frame_index + 1) * 0xC2B2AE3D27D4EB4F
    value ^= value >> 30
    value *= 0xBF58476D1CE4E5B9
    value ^= value >> 27
    return value & ((1 << 63) - 1)


class LiberoAugmentation:
    def __init__(self):
        self.liberoplus_augmentation_args = _merge_and_validate_args({"enabled": True})

    def __call__(self, frame, seed):
        spec = self.sample_liberoplus_spec(seed)
        if spec.category == "base":
            return frame
        if spec.category == "camera":
            return _apply_camera_proxy(frame, spec)
        return _apply_noise(
            frame, str(spec.family), int(spec.severity), _derived_seed(seed, 0, 0)
        )

    def sample_liberoplus_spec(self, seed: int) -> LiberoPlusAugmentationSpec:
        """Return the deterministic sample-level decision for ``seed``."""
        if not self.liberoplus_augmentation_args["enabled"]:
            return LiberoPlusAugmentationSpec("base")
        rng = random.Random(int(seed))
        category = _weighted_choice(
            rng, self.liberoplus_augmentation_args["category_probabilities"]
        )
        if category == "base":
            return LiberoPlusAugmentationSpec(category)
        if category == "noise":
            noise = self.liberoplus_augmentation_args["noise"]
            family = _weighted_choice(rng, noise["families"])
            low, high = noise["severity"]
            return LiberoPlusAugmentationSpec(
                category, family=family, severity=rng.randint(low, high)
            )

        camera = self.liberoplus_augmentation_args["camera"]
        family = _weighted_choice(rng, camera["families"])
        if family in {"orbit_horizontal", "orbit_horizontal_vertical"}:
            low, high = camera["horizontal_degrees"]
            angle = rng.uniform(low, high)
            if abs(angle) < 1.0:
                angle = math.copysign(1.0, angle if angle else 1.0)
            parameters = (angle,)
            if family == "orbit_horizontal_vertical":
                parameters += (camera["vertical_degrees"],)
        elif family == "distance":
            low, high = camera["distance_scale"]
            parameters = (rng.uniform(low, high),)
        else:
            choices = camera["look_degrees"]
            yaw = rng.choice(choices) * rng.choice((-1.0, 1.0))
            pitch = rng.choice(choices) * rng.choice((-1.0, 1.0))
            parameters = (yaw, pitch)
        return LiberoPlusAugmentationSpec(
            category, family=family, parameters=tuple(parameters)
        )

"""Preprocessing for PI0 model (adapted from openpi, no JAX dependency).

Camera augmentation runs in the input pipeline before resizing and masking.
"""

from collections.abc import Sequence
import logging

import torch

from plato.policies.pi05.image_utils import resize_with_pad_torch

logger = logging.getLogger(__name__)

# Constants
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)

IMAGE_RESOLUTION = (224, 224)


def preprocess_observation_pytorch(
    observation,
    *,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
):
    """Preprocess observation for PI0 model.

    Resizes each image to ``image_resolution`` (a no-op when already at the
    target size), constructs image masks, and repackages the observation.
    Camera augmentation runs before this step.

    Args:
        observation: Observation object with images, image_masks, state,
            tokenized_prompt, etc.
        image_keys: Keys for images to process
        image_resolution: Target image resolution

    Returns:
        Processed observation with same structure
    """
    if not set(image_keys).issubset(observation.images):
        raise ValueError(
            f"images dict missing keys: expected {image_keys}, got {list(observation.images)}"
        )

    batch_shape = observation.state.shape[:-1]

    out_images = {}
    for key in image_keys:
        image = observation.images[key]

        # Handle both [B, C, H, W] and [B, H, W, C] formats
        is_channels_first = image.ndim == 4 and image.shape[1] == 3

        if is_channels_first:
            # Convert [B, C, H, W] to [B, H, W, C] for processing
            image = image.permute(0, 2, 3, 1)

        if image.shape[1:3] != image_resolution:
            logger.info(
                f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}"
            )
            image = resize_with_pad_torch(image, *image_resolution)

        # Convert back to [B, C, H, W] format if it was originally channels-first
        if is_channels_first:
            image = image.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]

        out_images[key] = image

    # obtain mask
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            # do not mask by default
            out_masks[key] = torch.ones(
                batch_shape, dtype=torch.bool, device=observation.state.device
            )
        else:
            out_masks[key] = observation.image_masks[key]

    # Create a simple object with the required attributes
    class SimpleProcessedObservation:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    return SimpleProcessedObservation(
        images=out_images,
        image_masks=out_masks,
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=getattr(observation, "token_ar_mask", None),
        token_loss_mask=getattr(observation, "token_loss_mask", None),
    )

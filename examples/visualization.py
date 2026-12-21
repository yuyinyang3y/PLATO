"""Color the decoded tensors with one scale and one PCA basis per scene."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def scale(values):
    """Clip outliers for display only, independently for each channel."""
    pixels = values.reshape(-1, values.shape[-1])
    lo, hi = np.percentile(pixels, [2, 98], axis=0)
    return np.clip((values - lo) / np.maximum(hi - lo, 1e-8), 0, 1)


def pca_rgb(features):
    # Flatten views together so a similar patch has a similar color in every view.
    pixels = features.reshape(-1, features.shape[-1]).astype(np.float32)
    centered = pixels - pixels.mean(axis=0)
    basis = np.linalg.svd(centered, full_matrices=False)[2][:3]
    # Resolve the arbitrary sign of each component for repeatable previews.
    dominant = basis[np.arange(len(basis)), np.abs(basis).argmax(axis=1)]
    basis *= np.where(dominant < 0, -1, 1)[:, None]
    return scale((centered @ basis.T).reshape(*features.shape[:-1], 3))


def preview(rgb, names, depth, pointmap, dino):
    """Render one row per view from an unbatched V x H x W x C scene."""
    if not all(np.isfinite(array).all() for array in (depth, pointmap, dino)):
        raise ValueError("Non-finite reconstruction. Inspect the raw .npz tensors.")
    palette = (
        np.array(
            [
                [255, 241, 139],
                [250, 145, 64],
                [195, 57, 100],
                [103, 37, 129],
                [20, 17, 61],
            ]
        )
        / 255
    )
    z = scale(depth)[..., 0]
    stops = np.linspace(0, 1, len(palette))
    heat = np.stack([np.interp(z, stops, channel) for channel in palette.T], axis=-1)
    columns = [
        ("Input RGB", rgb),
        ("Depth   /   near to far", heat),
        ("Point map   /   XYZ", scale(pointmap)),
        ("DINO   /   PCA", pca_rgb(dino)),
    ]
    width = 336
    height = round(width * rgb.shape[1] / rgb.shape[2])
    gap, left, top = 10, 120, 54
    canvas = Image.new(
        "RGB",
        (left + len(columns) * (width + gap), top + len(names) * (height + gap)),
        "#121923",
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=17)
    except TypeError:  # Pillow 10.0
        font = ImageFont.load_default()
    for row, name in enumerate(names):
        y = top + row * (height + gap)
        draw.text(
            (12, y + height // 2),
            name.replace("_", " ").title(),
            font=font,
            fill="#dce4ec",
            anchor="lm",
        )
    for col, (label, values) in enumerate(columns):
        x = left + col * (width + gap)
        draw.text((x, 16), label, font=font, fill="white")
        if col == 1:
            for i in range(width):
                color = tuple(
                    round(255 * np.interp(i / (width - 1), stops, channel))
                    for channel in palette.T
                )
                draw.line((x + i, 40, x + i, 44), fill=color)
        for row, view in enumerate(values):
            image = Image.fromarray(np.rint(255 * np.clip(view, 0, 1)).astype(np.uint8))
            canvas.paste(
                image.resize((width, height), Image.Resampling.BILINEAR),
                (x, top + row * (height + gap)),
            )
    return canvas

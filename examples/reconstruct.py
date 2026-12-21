"""Zero-shot PLATO reconstruction from a head image and optional wrist views."""

from pathlib import Path

import numpy as np
from images import parse
from PIL import Image
from visualization import preview

from plato import PLATOTokenizer
from plato.tokenizer.modeling import ROLES
from plato.tokenizer.processing import preprocess_vggt_images


def main():
    args, images = parse()
    path = Path(args.output)
    if path.suffix != ".npz":
        path = Path(str(path) + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    tok = PLATOTokenizer.from_pretrained(args.checkpoint, device=args.device)
    cfg = tok.config["vggt"]
    inputs = preprocess_vggt_images(
        images.values(),
        cfg["image_resolution"],
        cfg["preprocess_mode"],
        cfg["patch_size"],
    )
    # Keep the exact RGB crop and padding used for encoding in the preview.
    roles = [ROLES.index(name) for name in images]
    out = tok.encode(inputs, roles=roles, estimate_pose=True)
    rec = tok.decode(out.ids, out.cameras, image_shape=out.image_shape)
    arrays = {k: v.detach().float().cpu().numpy() for k, v in vars(rec).items()}
    np.savez_compressed(path, ids=out.ids.cpu().numpy(), views=list(images), **arrays)
    print(f"Raw predictions and {out.ids.shape[1]} scene IDs saved to {path}")

    grid = preview(
        inputs.permute(0, 2, 3, 1).numpy(),
        list(images),
        **{name: array[0] for name, array in arrays.items()},
    )
    summary = path.with_suffix(".preview.png")
    grid.save(summary)
    print(f"Open {summary} to compare RGB, depth, XYZ and DINO features.")

    # Preserve the original per-view grayscale exports.
    for key, depth in zip(images, arrays["depth"][0]):
        lo, hi = np.percentile(depth, [2, 98])
        gray = np.clip(255 * (depth[..., 0] - lo) / max(hi - lo, 1.0e-6), 0, 255)
        Image.fromarray(gray.astype("uint8")).save(path.with_suffix(f".{key}.png"))


if __name__ == "__main__":
    main()

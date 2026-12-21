import argparse
from PIL import Image


def parse(policy=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--left-wrist")
    parser.add_argument("--right-wrist")
    parser.add_argument("--device", default="cuda")
    if policy:
        parser.add_argument("--instruction", required=True)
        parser.add_argument(
            "--state",
            required=True,
            help="Comma-separated numbers in the task's state layout",
        )
        parser.add_argument("--tokenizer")
    else:
        parser.add_argument("--output", default="reconstruction.npz")
    args = parser.parse_args()
    images = {
        role: Image.open(getattr(args, role)).convert("RGB")
        for role in ["head", "left_wrist", "right_wrist"]
        if getattr(args, role)
    }
    return args, images

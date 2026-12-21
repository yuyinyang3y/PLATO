"""Select local LeRobot, legacy NumPy windows, or a user-provided Dataset."""

import importlib
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


class Windows(Dataset):
    def __init__(self, root):
        self.paths = sorted(Path(root).rglob("*.npz"))
        if not self.paths:
            raise ValueError(f"No .npz training windows under {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with np.load(self.paths[index], allow_pickle=False) as row:
            return {k: row[k].item() if row[k].ndim == 0 else row[k] for k in row.files}


def load_dataset(root=None, factory=None, *, config=None, recipe=None):
    """Explicit factory wins. Otherwise use YAML or detect a local dataset."""
    options = {}
    if config:
        import yaml

        options = yaml.safe_load(Path(config).read_text())
        options = options.get("dataset", options)
        if options.get("root") and not root:
            root = Path(config).parent / Path(options["root"]).expanduser()
        norm = options.get("policy_normalization")
        if norm and norm != "estimate":
            options["policy_normalization"] = str(
                Path(config).parent / Path(norm).expanduser()
            )

    if factory:
        module, name = factory.split(":")
        return getattr(importlib.import_module(module), name)(root)
    if not root and options.get("repo_id"):
        from huggingface_hub import snapshot_download

        root = snapshot_download(
            options["repo_id"], repo_type="dataset", revision=options.get("revision")
        )
    if not root:
        raise ValueError(
            "Supply --data-root or set dataset.root / dataset.repo_id in --dataset"
        )
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(root)
    kind = options.get(
        "format", "lerobot" if (root / "meta/info.json").is_file() else "npz"
    )
    if kind == "npz":
        return Windows(root)
    if kind != "lerobot":
        raise ValueError(f"Unsupported dataset format {kind!r}")
    from .lerobot_dataset import LeRobotWindows

    if not config and recipe and recipe.get("benchmark") == "libero":
        # pi-style LIBERO stores both finger measurements, but the controller uses the first.
        options["state"] = {
            "key": ["observation.state", "state"],
            "indices": list(range(7)),
        }
    return LeRobotWindows(root, options, recipe or {"stage": "stage1"})


def cameras(sample, future=False):
    images = sample["future_rgb" if future else "rgb"]
    n = len(images)
    default = (
        ["head", "right_wrist"] if n == 2 else ["head", "left_wrist", "right_wrist"][:n]
    )
    roles = list(sample.get("cameras", default))
    if len(roles) != n or len(set(roles)) != n or not 1 <= n <= 3:
        raise ValueError("Supply one to three distinct camera names")
    return dict(zip(roles, images))

import os
from pathlib import Path


def resolve(source, *, revision=None, patterns=None):
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    if path.is_absolute() or str(source).startswith("."):
        raise FileNotFoundError(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(str(source), revision=revision, allow_patterns=patterns)
    )


def backbone_path(weights=None):
    weights = weights or os.getenv("PLATO_VGGT")
    if weights:
        return str(Path(weights).expanduser())
    from huggingface_hub import hf_hub_download

    return hf_hub_download("facebook/VGGT-Omega", "vggt_omega_1b_256_text.pt")

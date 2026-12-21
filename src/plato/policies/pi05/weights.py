"""Load PyTorch OpenPI, Wall-X and standalone PLATO pi0.5 safetensors."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from ...loading import resolve

PREFIX = "paligemma_with_expert.paligemma."
EMBED = PREFIX + "model.language_model.embed_tokens.weight"
AUX = ("scene_embedding.", "scene_lm_head.", "scene_projector.")
ALIAS = "paligemma_with_expert._dmuon_joint_layer_boundaries."


def locate(source):
    if not source:
        raise ValueError("Supply a PyTorch pi0.5 model with --pretrained")
    path = Path(source).expanduser()
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError("Expected a PyTorch safetensors file or directory")
        return path.resolve()
    return resolve(
        source,
        patterns=["*.safetensors", "*.json", "*.model", "assets/*/norm_stats.json"],
    ).resolve()


def weight_files(path):
    if path.is_file():
        return [path]
    index = path / "model.safetensors.index.json"
    if index.exists():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if any(
            Path(name).name != name or not name.endswith(".safetensors")
            for name in files
        ):
            raise ValueError("Invalid shard in checkpoint index")
        return [path / name for name in files]
    if (path / "model.safetensors").is_file():
        return [path / "model.safetensors"]
    raise FileNotFoundError(
        f"No model.safetensors or shard index in {path}. Convert JAX/Orbax weights to OpenPI PyTorch first."
    )


def canonical(key):
    key = key.removeprefix("module.").removeprefix("_orig_mod.").removeprefix("model.")
    if key.startswith(PREFIX):
        tail = key[len(PREFIX) :]
        if tail.startswith(("vision_tower.", "multi_modal_projector.")):
            tail = "model." + tail
        tail = tail.replace("language_model.model.", "model.language_model.")
        if tail.endswith("language_model.lm_head.weight"):
            tail = "lm_head.weight"
        key = PREFIX + tail
    return key


def load_base(model, path):
    weights = {}
    for file in weight_files(path):
        for raw, value in load_file(str(file)).items():
            k = canonical(raw)
            if k.startswith(ALIAS):
                continue
            if k in weights:
                raise ValueError(f"Duplicate weight {k}")
            weights[k] = value
    head = weights.pop(PREFIX + "lm_head.weight", None)
    if head is not None and EMBED not in weights:
        weights[EMBED] = head
    weights.pop("paligemma_with_expert.gemma_expert.lm_head.weight", None)
    # The Flow policy never calls the language vocabulary output heads.
    model.paligemma_with_expert.paligemma.lm_head = None
    model.paligemma_with_expert.gemma_expert.lm_head = None
    target = model.state_dict()
    has_scene = any(k.startswith(AUX) for k in weights)
    merged = {}
    for k, expected in target.items():
        if k.startswith(ALIAS):
            continue
        if k not in weights:
            for fused, parts in (
                ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
                ("gate_up_proj", ("gate_proj", "up_proj")),
            ):
                if f".{fused}." in k:
                    keys = [k.replace(f".{fused}.", f".{part}.") for part in parts]
                    if all(n in weights for n in keys):
                        weights[k] = torch.cat([weights.pop(n) for n in keys])
        if not has_scene and k.startswith(AUX):
            continue
        if k not in weights:
            raise ValueError(f"Missing required pi0.5 parameter {k}")
        tensor = weights.pop(k)
        if tensor.shape != expected.shape:
            raise ValueError(
                f"Shape mismatch for {k}: expected {tuple(expected.shape)}, got {tuple(tensor.shape)}"
            )
        merged[k] = tensor.to(dtype=expected.dtype)
    if weights:
        raise ValueError(f"Unexpected pi0.5 keys {list(weights)[:8]}")
    missing, extra = model.load_state_dict(merged, strict=False, assign=True)
    if extra or any(
        not (k.startswith(ALIAS) or (k.startswith(AUX) and not has_scene))
        for k in missing
    ):
        raise RuntimeError(f"Incomplete checkpoint: {missing[:4]}, {extra[:4]}")
    if any(t.is_meta for t in model.parameters()):
        raise RuntimeError("Uninitialized model tensors")
    return len(merged)


def create_model(path, config):
    from accelerate import init_empty_weights
    from .pi0_pytorch import PI0Pytorch

    # Construct the large backbone on meta, keeping small adaptive heads on CPU.
    from dataclasses import replace

    base = replace(config, scene_loss_weight=0.0, scene_token_config=None)
    with init_empty_weights(include_buffers=False):
        model = PI0Pytorch(base)
    model.config = config
    model.init_scene(config)
    count = load_base(model, path)
    print(
        f"pi0.5 loaded {count} tensors, {sum(p.numel() for p in model.parameters()):,} parameters",
        flush=True,
    )
    return model

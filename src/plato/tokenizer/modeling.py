"""Standalone PLATO inference. Training-only copies are never allocated."""

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn
from safetensors.torch import load_file

from ..loading import resolve, backbone_path
from .backbone import VGGTOmegaTeacherV3
from .encoder import LayerwiseSceneEncoder
from .decoder import MultiTaskFinalLatentDecoder, CameraCondition
from .quantizer import build_quantization_autoencoder
from .processing import preprocess_vggt_images
from .dynamics import ForwardDynamicsPredictor, InverseDynamicsPredictor

ROLES = ("head", "left_wrist", "right_wrist")


@dataclass
class Encoding:
    ids: torch.Tensor
    pre_vq: torch.Tensor
    features: torch.Tensor
    cameras: CameraCondition
    image_shape: tuple
    recovered: torch.Tensor | None


@dataclass
class Reconstruction:
    depth: torch.Tensor
    pointmap: torch.Tensor
    dino: torch.Tensor


def make_context(teacher, images, roles, valid, with_labels):
    if images.ndim != 5 or images.shape[2] != 3 or not 1 <= images.shape[1] <= 3:
        raise ValueError("Expected [batch, views=1..3, 3, height, width]")
    if (
        not valid.any(1).all()
        or roles.shape != images.shape[:2]
        or valid.shape != roles.shape
    ):
        raise ValueError(
            "Each sample needs at least one valid camera and matching role IDs"
        )
    out = teacher(images.float(), with_labels=with_labels)
    ctx = out["context"]
    ctx["memory_valid"] = valid[..., None].expand(
        -1, -1, ctx["layer_features"][0].shape[2]
    )
    out["view_valid"] = valid
    if with_labels:
        intr, extr = out["intrinsics"], out["extrinsics"]
        pose = (
            valid
            & torch.isfinite(intr).all((-1, -2))
            & torch.isfinite(extr).all((-1, -2))
        )
    else:
        intr = torch.eye(3, device=images.device).expand(*valid.shape, 3, 3)
        extr = torch.eye(4, device=images.device)[:3].expand(*valid.shape, 3, 4)
        pose = torch.zeros_like(valid)
    ctx["camera_condition"] = CameraCondition(roles, intr, extr, pose, valid)
    return out


def build_quantizer(model):
    return build_quantization_autoencoder(
        {"model": model},
        model["encoder"]["latent_dim"],
        model["encoder"]["num_scene_queries"],
    )


def make_dynamics(model):
    args = dict(model["dynamics"], latent_dim=model["encoder"]["latent_dim"])
    return nn.ModuleDict(
        {
            "fdm": ForwardDynamicsPredictor(**args),
            "idm": InverseDynamicsPredictor(**args),
        }
    )


class PLATOTokenizer(nn.Module):
    def __init__(self, model, decoder=True, dynamics=False):
        super().__init__()
        self.config = model
        self.student_encoder = LayerwiseSceneEncoder(**model["encoder"])
        self.quantizer = build_quantizer(model)
        if decoder:
            params = {**model["decoder"], **model["discrete_decoder"]}
            self.discrete_decoder = MultiTaskFinalLatentDecoder(
                latent_dim=model["encoder"]["latent_dim"], **params
            )
        else:
            del self.quantizer.from_vq, self.quantizer.post_quant
        if dynamics:
            if not decoder:
                raise ValueError("Dynamics require the recovery decoder")
            self.dynamics = make_dynamics(model)

    @classmethod
    def from_pretrained(
        cls,
        source,
        *,
        device="cpu",
        vggt_path=None,
        decoder=True,
        dynamics=False,
        revision=None,
    ):
        names = (
            ["encoder"]
            + (["decoder"] if decoder else [])
            + (["dynamics"] if dynamics else [])
        )
        files = ["config.json"] + [f"{n}.safetensors" for n in names]
        path = resolve(source, revision=revision, patterns=files)
        config = json.loads((path / "config.json").read_text())["model"]
        net = cls(config, decoder=decoder, dynamics=dynamics)
        weights = {}
        for name in names:
            weights.update(load_file(str(path / f"{name}.safetensors")))
        net.load_state_dict(weights, strict=True)
        backbone = backbone_path(vggt_path)
        net.encoding_files = {
            "tokenizer/config.json": path / "config.json",
            "tokenizer/encoder.safetensors": path / "encoder.safetensors",
            "tokenizer/vggt.pt": Path(backbone),
        }
        net.backbone = VGGTOmegaTeacherV3(
            dict(config["vggt"], checkpoint_path=backbone)
        )
        return net.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, images, *, roles=None, view_valid=None, estimate_pose=False):
        """Use named RGB images or batched preprocessed tensors in [0, 1]."""
        device = next(self.parameters()).device
        if isinstance(images, Mapping):
            if not images or set(images).difference(ROLES):
                raise ValueError(f"Provide a nonempty subset of {ROLES}")
            roles = [i for i, k in enumerate(ROLES) if k in images]
            cfg = self.config["vggt"]
            images = preprocess_vggt_images(
                [images[ROLES[i]] for i in roles],
                cfg["image_resolution"],
                cfg["preprocess_mode"],
                cfg["patch_size"],
            )
        if images.ndim == 4:
            images = images[None]
        images = images.to(device)
        if roles is None:
            roles = (0, 2) if images.shape[1] == 2 else range(images.shape[1])
        roles = torch.as_tensor(roles, device=device, dtype=torch.long).expand(
            images.shape[:2]
        )
        valid = (
            torch.ones_like(roles, dtype=torch.bool)
            if view_valid is None
            else torch.as_tensor(view_valid, device=device, dtype=torch.bool).expand_as(
                roles
            )
        )
        with torch.autocast(device.type, enabled=False):
            ctx = make_context(self.backbone, images, roles, valid, estimate_pose)[
                "context"
            ]
            z = self.student_encoder(ctx)["final"]
            q = self.quantizer
            features = q.pre_quant(z)
            u = q.to_vq(q.attention_projection(features))
            low, ids, _ = q.vq(u)
            recovered = (
                q._restore(low)["recovered_final"]
                if hasattr(self, "discrete_decoder")
                else None
            )
        return Encoding(
            ids.long(),
            u,
            features,
            ctx["camera_condition"],
            tuple(images.shape[-2:]),
            recovered,
        )

    @torch.no_grad()
    def decode(self, ids, cameras, image_shape=None):
        if not hasattr(self, "discrete_decoder"):
            raise RuntimeError("Load with decoder=True for reconstruction")
        device = next(self.parameters()).device
        size = image_shape or (256, 256)
        patch = self.config["vggt"]["patch_size"]
        z = self.quantizer.decode_indices(ids.to(device))["recovered_final"]
        out = self.discrete_decoder(
            z,
            cameras.to(device),
            image_shape=size,
            patch_grid_shape=tuple(d // patch for d in size),
        )
        return Reconstruction(out["depth_pred"], out["pointmap_pred"], out["dino_pred"])

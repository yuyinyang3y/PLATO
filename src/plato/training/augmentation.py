"""Paired camera sampling and clean-reference losses from the PLATO training run."""

from __future__ import annotations
import math
from typing import Any, Dict
import torch
import torch.distributed as dist
from torch.nn import functional as F
from ..tokenizer.decoder import CameraCondition


class SceneAugmentation:
    def __init__(self, model, step, device):
        self.model = model
        self.teacher = model.backbone
        self.global_step = step
        self.device = device
        self.config = {
            "training": {
                "robust_input_augmentation": model.cfg.get(
                    "robust_input_augmentation", {"enabled": False}
                )
            }
        }

    def _base_model(self):
        return self.model

    def _teacher_masked(
        self,
        images: torch.Tensor,
        view_valid: torch.Tensor,
        role_ids: torch.Tensor,
    ) -> tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
        """Run VGGT only on real views and scatter results into three slots."""
        batch_size, slots = images.shape[:2]
        if slots != 3 or view_valid.shape != (batch_size, slots):
            raise ValueError("V3 teacher expects fixed [B,3] view slots and validity")
        layer_features = None
        targets: Dict[str, torch.Tensor] = {}
        extrinsics = None
        intrinsics = None
        image_shape = None
        patch_grid_shape = None
        patterns = torch.unique(view_valid.to(torch.int8), dim=0)
        for pattern in patterns:
            pattern_bool = pattern.to(torch.bool)
            if not pattern_bool[0]:
                raise ValueError(
                    "every sample must have a valid HEAD/third-party first slot"
                )
            sample_indices = torch.nonzero(
                (view_valid == pattern_bool).all(dim=1), as_tuple=False
            ).flatten()
            valid_indices = torch.nonzero(pattern_bool, as_tuple=False).flatten()
            compact = images[sample_indices][:, valid_indices]
            output = self.teacher(compact, with_labels=True)
            compact_context = output["context"]
            if layer_features is None:
                layer_features = [
                    value.new_zeros(batch_size, slots, value.shape[2], value.shape[3])
                    for value in compact_context["layer_features"]
                ]
                for key in (
                    "depth_target",
                    "depth_confidence",
                    "pointmap_target",
                    "dino_target",
                ):
                    value = output[key]
                    targets[key] = value.new_zeros(batch_size, slots, *value.shape[2:])
                extrinsics = output["extrinsics"].new_zeros(batch_size, slots, 3, 4)
                intrinsics = output["intrinsics"].new_zeros(batch_size, slots, 3, 3)
                image_shape = compact_context["image_shape"]
                patch_grid_shape = compact_context["patch_grid_shape"]
            assert (
                layer_features is not None
                and extrinsics is not None
                and intrinsics is not None
            )
            row = sample_indices[:, None]
            column = valid_indices[None, :]
            for destination, value in zip(
                layer_features, compact_context["layer_features"]
            ):
                destination[row, column] = value
            for key in targets:
                targets[key][row, column] = output[key]
            extrinsics[row, column] = output["extrinsics"]
            intrinsics[row, column] = output["intrinsics"]
        assert (
            layer_features is not None
            and extrinsics is not None
            and intrinsics is not None
        )
        token_count = layer_features[0].shape[2]
        pose_valid = view_valid & torch.isfinite(extrinsics).all(dim=(-1, -2))
        cameras = CameraCondition(
            role_ids=role_ids,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            pose_valid=pose_valid,
            view_valid=view_valid,
            reference_role_ids=torch.zeros(
                batch_size, device=images.device, dtype=torch.long
            ),
        )
        context = {
            "layer_features": layer_features,
            "memory_valid": view_valid[:, :, None].expand(-1, -1, token_count),
            "image_shape": image_shape,
            "patch_grid_shape": patch_grid_shape,
            "camera_condition": cameras,
        }
        targets["view_valid"] = view_valid
        return context, targets

    def _robust_augmentation_config(self) -> Dict[str, Any]:
        return dict(self.config["training"].get("robust_input_augmentation", {}))

    def _augmentation_ramp(self) -> float:
        cfg = self._robust_augmentation_config()
        if not bool(cfg.get("enabled", False)) or not self.model.training:
            return 0.0
        start = int(cfg.get("start_step", 1000))
        end = int(cfg.get("ramp_end_step", 5000))
        if self.global_step < start:
            return 0.0
        if end <= start:
            return 1.0
        return min(1.0, (self.global_step - start) / float(end - start))

    def _consistency_selection_mask(
        self,
        augmentation_stats: Dict[str, torch.Tensor],
        every_sample_gaussian: bool,
    ) -> torch.Tensor:
        """Select samples whose augmented codes should match clean codes."""
        selected = augmentation_stats["noise_mask"] & (
            torch.ones_like(augmentation_stats["view_dropped"])
            if every_sample_gaussian
            else ~augmentation_stats["view_dropped"]
        )
        consistency = dict(self._robust_augmentation_config().get("consistency", {}))
        if bool(consistency.get("include_view_dropout", False)):
            selected = selected | augmentation_stats["view_dropped"]
        return selected

    def _augmentation_generator(self) -> torch.Generator:
        cfg = self._robust_augmentation_config()
        base_seed = int(cfg.get("seed", 23082026))
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )
        generator = torch.Generator(device=self.device)
        generator.manual_seed(base_seed + self.global_step * world + rank)
        return generator

    def _sample_augmented_inputs(
        self,
        current_images: torch.Tensor,
        future_images: torch.Tensor,
        original_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Sample reproducible view dropout and Gaussian noise on VGGT tensors."""
        cfg = self._robust_augmentation_config()
        ramp = self._augmentation_ramp()
        batch_size = int(original_valid.shape[0])
        generator = self._augmentation_generator()
        input_valid = original_valid.clone()
        view_draw = torch.rand(batch_size, device=self.device, generator=generator)
        view_enabled = (
            torch.rand(batch_size, device=self.device, generator=generator) < ramp
        )
        view_dropped = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        if ramp > 0.0:
            dropout_cfg = dict(cfg.get("view_dropout", {}))
            full_probability = float(dropout_cfg.get("full_probability", 0.6))
            two_probability = float(dropout_cfg.get("two_view_probability", 0.2))
            if (
                abs(
                    full_probability
                    + two_probability
                    + float(dropout_cfg.get("head_only_probability", 0.2))
                    - 1.0
                )
                > 1e-6
            ):
                raise ValueError("view dropout probabilities must sum to one")
            for index in range(batch_size):
                if not bool(view_enabled[index]):
                    continue
                valid_optional = (
                    torch.nonzero(original_valid[index, 1:], as_tuple=False).flatten()
                    + 1
                )
                optional_count = int(valid_optional.numel())
                if optional_count == 0:
                    continue
                draw = float(view_draw[index])
                if optional_count >= 2 and draw < full_probability + two_probability:
                    if draw >= full_probability:
                        choice = int(
                            torch.randint(
                                optional_count,
                                (),
                                device=self.device,
                                generator=generator,
                            )
                        )
                        input_valid[index, 1:] = False
                        input_valid[index, int(valid_optional[choice])] = True
                elif draw >= full_probability:
                    input_valid[index, 1:] = False
                view_dropped[index] = not torch.equal(
                    input_valid[index], original_valid[index]
                )

        gaussian_cfg = dict(cfg.get("gaussian_noise", {}))
        every_sample_gaussian = bool(
            dict(cfg.get("consistency", {}) or {}).get("every_sample_gaussian", False)
        )
        apply_noise_to_reconstruction = bool(
            gaussian_cfg.get("apply_to_reconstruction", True)
        )
        noise_probability = float(gaussian_cfg.get("probability", 0.3)) * (
            1.0
            if every_sample_gaussian
            and self.global_step >= int(cfg.get("start_step", 1000))
            else ramp
        )
        noise_mask = (
            torch.rand(batch_size, device=self.device, generator=generator)
            < noise_probability
        )
        sigma_values = torch.tensor(
            gaussian_cfg.get("sigmas", (0.002, 0.005, 0.01, 0.02)),
            device=self.device,
            dtype=current_images.dtype,
        )
        sigma_weights = torch.tensor(
            gaussian_cfg.get("weights", (0.50, 0.30, 0.15, 0.05)),
            device=self.device,
            dtype=torch.float32,
        )
        if sigma_values.numel() == 0 or sigma_values.numel() != sigma_weights.numel():
            raise ValueError(
                "Gaussian sigmas and weights must be non-empty and aligned"
            )
        sigma_weights = sigma_weights / sigma_weights.sum().clamp_min(1e-12)
        sampled_sigma = torch.zeros(
            batch_size, device=self.device, dtype=current_images.dtype
        )
        if bool(noise_mask.any()):
            sampled = torch.multinomial(
                sigma_weights,
                batch_size,
                replacement=True,
                generator=generator,
            )
            sampled_sigma[noise_mask] = sigma_values[sampled[noise_mask]]

        current_augmented = current_images.clone()
        future_augmented = future_images.clone()
        current_noisy_full = current_images.clone()
        future_noisy_full = future_images.clone()
        if bool(noise_mask.any()):
            scale = sampled_sigma[:, None, None, None, None]
            full_valid_scale = original_valid[:, :, None, None, None].to(scale.dtype)
            current_noise = torch.randn(
                current_augmented.shape,
                device=self.device,
                dtype=current_augmented.dtype,
                generator=generator,
            )
            future_noise = torch.randn(
                future_augmented.shape,
                device=self.device,
                dtype=future_augmented.dtype,
                generator=generator,
            )
            current_noisy_full = (
                current_noisy_full + current_noise * scale * full_valid_scale
            ).clamp(0.0, 1.0)
            future_noisy_full = (
                future_noisy_full + future_noise * scale * full_valid_scale
            ).clamp(0.0, 1.0)
            if apply_noise_to_reconstruction:
                current_augmented = current_noisy_full
                future_augmented = future_noisy_full
        stats = {
            "view_dropped": view_dropped,
            "noise_mask": noise_mask,
            "sampled_sigma": sampled_sigma,
            "ramp": current_images.new_tensor(ramp),
            "supervised_view_fraction": (
                input_valid.float().sum() / original_valid.float().sum().clamp_min(1.0)
            ),
            "current_noisy_full": current_noisy_full,
            "future_noisy_full": future_noisy_full,
            "reconstruction_noise_fraction": (
                noise_mask.float().mean()
                if apply_noise_to_reconstruction
                else current_images.new_zeros(())
            ),
        }
        return current_augmented, future_augmented, input_valid, stats

    def _teacher_context_only(
        self,
        images: torch.Tensor,
        input_valid: torch.Tensor,
        template: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run only the VGGT aggregator under the augmented input-view mask."""
        batch_size, slots = images.shape[:2]
        layer_features = None
        patterns = torch.unique(input_valid.to(torch.int8), dim=0)
        for pattern in patterns:
            pattern_bool = pattern.bool()
            if not bool(pattern_bool[0]):
                raise ValueError("robust augmentation must preserve the head view")
            sample_indices = torch.nonzero(
                (input_valid == pattern_bool).all(dim=1), as_tuple=False
            ).flatten()
            valid_indices = torch.nonzero(pattern_bool, as_tuple=False).flatten()
            output = self.teacher(
                images[sample_indices][:, valid_indices], with_labels=False
            )["context"]
            if layer_features is None:
                layer_features = [
                    value.new_zeros(batch_size, slots, value.shape[2], value.shape[3])
                    for value in output["layer_features"]
                ]
            row = sample_indices[:, None]
            column = valid_indices[None, :]
            for destination, value in zip(layer_features, output["layer_features"]):
                destination[row, column] = value
        if layer_features is None:
            raise RuntimeError("context-only VGGT produced no layer features")
        token_count = layer_features[0].shape[2]
        cameras = template["camera_condition"]
        masked_cameras = CameraCondition(
            role_ids=cameras.role_ids,
            intrinsics=cameras.intrinsics,
            extrinsics=cameras.extrinsics,
            pose_valid=cameras.pose_valid & input_valid,
            view_valid=cameras.view_valid & input_valid,
            reference_role_ids=cameras.reference_role_ids,
        )
        return {
            "layer_features": layer_features,
            "memory_valid": input_valid[:, :, None].expand(-1, -1, token_count),
            "image_shape": template["image_shape"],
            "patch_grid_shape": template["patch_grid_shape"],
            "camera_condition": masked_cameras,
        }

    @staticmethod
    def _mask_reconstruction_targets(
        targets: Dict[str, torch.Tensor],
        input_valid: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Restrict dense supervision to views actually given to the encoder."""
        original_valid = targets.get("view_valid")
        if original_valid is None:
            raise KeyError("dense reconstruction targets require view_valid")
        if original_valid.shape != input_valid.shape:
            raise ValueError(
                "target/input view masks must align, got "
                f"{tuple(original_valid.shape)} and {tuple(input_valid.shape)}"
            )
        masked = dict(targets)
        masked["view_valid"] = original_valid.bool() & input_valid.bool()
        return masked

    @staticmethod
    def _slice_context(
        context: Dict[str, Any], indices: torch.Tensor
    ) -> Dict[str, Any]:
        return {
            "layer_features": [value[indices] for value in context["layer_features"]],
            "memory_valid": context["memory_valid"][indices],
            "image_shape": context.get("image_shape"),
            "patch_grid_shape": context.get("patch_grid_shape"),
        }

    @torch.no_grad()
    def _clean_vq_reference(
        self,
        context: Dict[str, Any],
        selected: torch.Tensor,
    ) -> Dict[str, torch.Tensor] | None:
        model = self._base_model()
        if not bool(selected.any()) or not hasattr(model, "student_encoder"):
            return None
        indices = torch.nonzero(selected, as_tuple=False).flatten()
        student = model.student_encoder(self._slice_context(context, indices))["final"]
        quantizer = model.quantizer
        encoded = quantizer.pre_quant(student)
        pre_vq = quantizer.to_vq(quantizer.attention_projection(encoded))
        _, clean_ids, _ = quantizer.vq(pre_vq, freeze_codebook=True)
        return {
            "batch_indices": indices,
            "pre_vq": pre_vq.detach(),
            "indices": clean_ids.detach().long(),
        }

    def _robustness_losses(
        self,
        outputs: Dict[str, Any],
        current_reference: Dict[str, torch.Tensor] | None,
        future_reference: Dict[str, torch.Tensor] | None,
    ) -> Dict[str, torch.Tensor]:
        cfg = dict(self._robust_augmentation_config().get("consistency", {}))
        reference = next(iter(outputs["quantized_current"].values()))
        zero = reference.new_zeros(())
        result = {
            "robust_code_ce": zero,
            "robust_pre_vq_cosine": zero,
            "robust_code_agreement": zero.detach(),
            "robust_code_flip_rate": zero.detach(),
        }
        if current_reference is None or future_reference is None:
            return result
        model = self._base_model()
        codebook = model.quantizer.codebook
        if codebook.dim() == 3 and codebook.shape[0] == 1:
            codebook = codebook[0]
        codebook = F.normalize(codebook.float(), dim=-1)
        temperature = float(cfg.get("temperature", 0.1))
        ce_values = []
        cosine_values = []
        agreements = []
        for branch, clean in (
            (outputs["quantized_current"], current_reference),
            (outputs["quantized_future"], future_reference),
        ):
            augmented = branch["pre_vq"][clean["batch_indices"]]
            normalized = F.normalize(augmented.float(), dim=-1)
            logits = normalized @ codebook.transpose(0, 1) / temperature
            target = clean["indices"]
            ce_values.append(
                F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), target.reshape(-1)
                )
                / math.log(max(2, logits.shape[-1]))
            )
            cosine_values.append(
                (
                    1.0
                    - F.cosine_similarity(
                        augmented.float(), clean["pre_vq"].float(), dim=-1
                    )
                ).mean()
            )
            agreements.append(
                (branch["indices"][clean["batch_indices"]].squeeze(-1) == target)
                .float()
                .mean()
            )
        result["robust_code_ce"] = torch.stack(ce_values).mean()
        result["robust_pre_vq_cosine"] = torch.stack(cosine_values).mean()
        agreement = torch.stack(agreements).mean().detach()
        result["robust_code_agreement"] = agreement
        result["robust_code_flip_rate"] = 1.0 - agreement
        return result

"""Continuous reconstruction and learned-VQ training from RGB windows."""

import copy

import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file

from ..data.dataset import cameras
from .augmentation import SceneAugmentation
from ..tokenizer.modeling import (
    ROLES,
    build_quantizer,
    make_dynamics,
    LayerwiseSceneEncoder,
    MultiTaskFinalLatentDecoder,
    VGGTOmegaTeacherV3,
    backbone_path,
)
from ..tokenizer.processing import preprocess_vggt_images
from .tokenizer_losses import (
    ReconstructionLoss,
    latent_distance,
    weighted_mean,
    weighted_mean_per_sample,
)


def ramp(step, start, end):
    return min(1.0, max(0.0, (step - start) / max(1, end - start)))


def pack(rows, future, device):
    views = [cameras(r, future) for r in rows]
    if len({tuple(v) for v in views}) != 1:
        raise ValueError("Group tokenizer batches by camera layout")
    images = torch.stack(
        [preprocess_vggt_images(v.values(), 256, "balanced", 16) for v in views]
    ).to(device)
    roles = torch.tensor([ROLES.index(k) for k in views[0]], device=device).expand(
        len(rows), -1
    )
    valid = (
        torch.stack(
            [
                torch.as_tensor(r.get("view_valid", [True] * len(v)))
                for r, v in zip(rows, views)
            ]
        )
        .bool()
        .to(device)
    )
    if not bool((roles[:, 0].eq(0) & valid[:, 0]).all()):
        raise ValueError("The training recipe requires a valid head camera")
    # VGGT sees only valid views. The dense heads use three canonical role slots.
    slots = images.new_zeros(len(rows), 3, *images.shape[2:])
    mask = valid.new_zeros(len(rows), 3)
    slots[:, roles[0]] = images
    mask[:, roles[0]] = valid
    return slots, torch.arange(3, device=device).expand(len(rows), -1), mask


class TokenizerTrainer(nn.Module):
    def __init__(self, config, init=None, teacher=None):
        super().__init__()
        self.cfg = config
        model = config["model"]
        self.stage2 = config["stage"] == "stage2"
        self.backbone = (
            teacher
            if teacher is not None
            else VGGTOmegaTeacherV3(
                dict(model["vggt"], checkpoint_path=backbone_path())
            )
        )
        self.student_encoder = LayerwiseSceneEncoder(**model["encoder"])
        self.discrete_decoder = MultiTaskFinalLatentDecoder(
            latent_dim=model["encoder"]["latent_dim"], **model["decoder"]
        )
        self.criterion = ReconstructionLoss(
            {"training": {"loss_weights": {}}}, config["stage"]
        )
        if self.stage2:
            if init:
                state = load_file(str(init))
                expected = {
                    k
                    for k in self.state_dict()
                    if k.startswith(("student_encoder.", "discrete_decoder."))
                }
                if set(state) != expected:
                    raise ValueError(
                        "Stage 1 must contain exactly the encoder and dense decoder"
                    )
                self.load_state_dict(state, strict=False)
            self.reference = copy.deepcopy(self.student_encoder).requires_grad_(False)
            self.discrete_decoder.adapter.camera_pose_dropout = model[
                "discrete_decoder"
            ]["camera_pose_dropout"]
            self.quantizer = build_quantizer(model)
            self.dynamics = make_dynamics(model)
            self.register_buffer("loss_ema", torch.zeros(3))

    @torch.no_grad()
    def initialize_codebook(self, batches):
        # Accumulate untouched current states before EMA training.
        q = self.quantizer
        bank = []
        for rows in batches:
            for future in (False, True):
                x, roles, valid = pack(rows, future, self.loss_ema.device)
                ctx, _ = SceneAugmentation(self, 0, x.device)._teacher_masked(
                    x, valid, roles
                )
                z = self.reference.eval()(ctx)["final"]
                bank.append(
                    q.to_vq(q.attention_projection(q.pre_quant(z)))
                    .flatten(0, 1)
                    .float()
                )
        q.vq._codebook.init_embed_(torch.cat(bank).unsqueeze(0))
        if not bool(q.vq._codebook.initted):
            raise RuntimeError("VQ initialization failed")

    def frame(self, ctx, targets, step):
        with torch.set_grad_enabled(not self.stage2 or step >= 1000):
            z = self.student_encoder(ctx)["final"]
        extra = 0.0
        out = None
        if self.stage2:
            out = self.quantizer(z)
            z = out["recovered_final"]
            extra = 0.1 * out["commitment_loss"]
            if step < 1000:
                ref = self.reference.eval()(ctx)["final"]
                extra = (
                    extra + 0.05 * sum(latent_distance(out["quantized"], ref)).mean()
                )
        decoded = self.discrete_decoder(
            z,
            ctx["camera_condition"],
            image_shape=ctx["image_shape"],
            patch_grid_shape=ctx["patch_grid_shape"],
        )
        losses = self.criterion._dense_losses(decoded, targets)
        return (
            z,
            torch.stack([losses[k].mean() for k in ("depth", "pointmap", "dino")]),
            extra,
            out,
        )

    def forward(self, rows, step):
        device = next(self.student_encoder.parameters()).device
        helper = SceneAugmentation(self, step, device)
        x, roles, valid = pack(rows, False, device)
        clean, targets = helper._teacher_masked(x, valid, roles)
        if not self.stage2:
            return self.frame(clean, targets, step)[1].sum()
        y, _, _ = pack(rows, True, device)
        future, future_targets = helper._teacher_masked(y, valid, roles)
        now_ref = later_ref = None
        if helper._augmentation_ramp() > 0:
            x, y, visible, stats = helper._sample_augmented_inputs(x, y, valid)
            selected = helper._consistency_selection_mask(stats, False)
            now_ref = helper._clean_vq_reference(clean, selected)
            later_ref = helper._clean_vq_reference(future, selected)
            targets = helper._mask_reconstruction_targets(targets, visible)
            future_targets = helper._mask_reconstruction_targets(
                future_targets, visible
            )
            clean = helper._teacher_context_only(x, visible, clean)
            future = helper._teacher_context_only(y, visible, future)
        z, rec, extra, cur_vq = self.frame(clean, targets, step)
        zf, recf, extraf, next_vq = self.frame(future, future_targets, step)
        terms = helper._robustness_losses(
            {"quantized_current": cur_vq, "quantized_future": next_vq},
            now_ref,
            later_ref,
        )
        cc = helper._robust_augmentation_config().get("consistency", {})
        extra = (
            extra
            + cc.get("code_ce_weight", 0.0) * terms["robust_code_ce"]
            + cc.get("pre_vq_cosine_weight", 0.0) * terms["robust_pre_vq_cosine"]
        )
        losses = (rec + recf) * 0.5
        with torch.no_grad():
            observed = losses.detach().clone()
            if dist.is_initialized():
                dist.all_reduce(observed)
                observed /= dist.get_world_size()
            self.loss_ema.copy_(
                torch.where(
                    self.loss_ema == 0, observed, self.loss_ema * 0.99 + observed * 0.01
                )
            )
        loss = (losses / self.loss_ema.clamp_min(1e-6) * 0.05).sum() + extra + extraf
        if step < 2000:
            return loss

        def state(key):
            a = (
                torch.stack(
                    [torch.as_tensor(r.get(key, [float("nan")] * 20)) for r in rows]
                )
                .to(z)
                .reshape(len(rows), 20)
            )
            mask = (
                torch.stack(
                    [torch.as_tensor(r.get(key + "_mask", [1] * 20)) for r in rows]
                )
                .to(z.device)
                .bool()
            )
            return torch.nan_to_num(a), mask & torch.isfinite(a)

        cur, mc = state("robot_state")
        fut, mf = state("future_robot_state")
        ok = mc.any(1) & mf.any(1)
        h = torch.tensor([r.get("horizon", 32) for r in rows], device=z.device)
        pred = self.dynamics["fdm"](z, cur, fut, h, mc, mf)
        inverse = self.dynamics["idm"](z, zf, cur, h, mc)
        fdm = weighted_mean(sum(latent_distance(pred, zf)), ok)
        idm = weighted_mean(
            weighted_mean_per_sample(
                F.smooth_l1_loss(inverse, fut, reduction="none"), mf
            ),
            ok,
        )
        return loss + 0.05 * ramp(step, 2000, 4000) * (fdm + idm)

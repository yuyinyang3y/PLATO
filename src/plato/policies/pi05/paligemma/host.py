"""pi0.5 host for the PyTorch PaliGemma-with-action-expert interface."""

import torch
from torch import nn


class PaliGemmaHost(nn.Module):
    """Wrap a pi0.5 module with embed_prefix, embed_suffix, and action_out_proj.

    A user-provided preprocess callable implements the robot's camera, language,
    action padding and normalization conventions.
    """

    def __init__(self, policy, preprocess, steps=10):
        super().__init__()
        self.policy = policy
        self.preprocess = preprocess
        self.steps = steps

    def prepare_window(self, row, device):
        return self.preprocess(row, device)

    def embed_observation(self, batch):
        emb, pad, _ = self.policy.embed_prefix(
            batch["vision"],
            batch["image_masks"],
            batch["language_ids"],
            batch["language_mask"],
        )
        return emb, pad.bool()

    def run_prefix_lm(self, x, visible, positions):
        (hidden, _), _ = self.policy.paligemma_with_expert(
            attention_mask=self.policy._prepare_attention_masks_4d(visible),
            position_ids=positions,
            past_key_values=None,
            inputs_embeds=[x, None],
            use_cache=False,
            adarms_cond=[None, None],
        )
        return hidden

    def velocity(self, batch, prefix, valid, noisy, time):
        suffix, pad, att, cond = self.policy.embed_suffix(batch["state"], noisy, time)
        active = torch.cat((valid, pad.bool()), dim=1)
        blocks = torch.cat((torch.zeros_like(valid), att.bool()), 1).long().cumsum(-1)
        mask = (
            (blocks[:, None, :] <= blocks[:, :, None])
            & active[:, :, None]
            & active[:, None, :]
        )
        (_, out), _ = self.policy.paligemma_with_expert(
            attention_mask=self.policy._prepare_attention_masks_4d(mask),
            position_ids=active.long().cumsum(-1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix, suffix],
            use_cache=False,
            adarms_cond=[None, cond],
        )
        return self.policy.action_out_proj(out[:, -noisy.shape[1] :].float())

    def flow_loss(self, batch, prefix, valid):
        actions = batch["actions"]
        noise = torch.randn_like(actions)
        t = self.policy.sample_time(actions.shape[0], actions.device)
        noisy = actions + t[:, None, None] * (noise - actions)
        error = (
            self.velocity(batch, prefix, valid, noisy, t) - (noise - actions)
        ).square()
        if "action_mask" in batch:
            weights = batch["action_mask"].expand_as(error)
            return (error * weights).sum() / weights.sum().clamp_min(1)
        return error.mean()

    def sample_actions(self, batch, prefix, valid):
        cfg = self.policy.config
        x = torch.randn(
            len(prefix), cfg.action_horizon, cfg.action_dim, device=prefix.device
        )
        for i in range(self.steps):
            t = x.new_full((len(prefix),), 1 - i / self.steps)
            x = x - self.velocity(batch, prefix, valid, x, t) / self.steps
        return x

"""Apply PLATO to an existing pi0.5 policy without importing Wall-OSS."""

import torch
from torch import nn
from ...integration.supervision import SceneSupervision
from ...integration.context import ContinuousContext


class Pi05PLATO(nn.Module):
    """The host supplies the action objective, prompt embedding and PaliGemma."""

    def __init__(self, host, tokenizer, width=2048, context="continuous", weight=0.01):
        super().__init__()
        self.host = host
        self.scene = SceneSupervision(width)
        self.use_context = context
        if self.use_context not in (False, None, "continuous"):
            raise ValueError("context must be continuous or None")
        if self.use_context == "continuous":
            self.scene.projector = ContinuousContext(width)
        self.weight = weight
        self.tokenizer = tokenizer.eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.tokenizer.eval()
        return self

    def prefix(self, batch):
        prefix, valid = self.host.embed_observation(batch)
        if self.use_context:
            current = self.tokenizer.encode(batch["images"])
            emb = self.scene.projector(current.pre_vq).to(prefix)
            prefix = torch.cat([prefix, emb], 1)
            valid = torch.nn.functional.pad(valid, (0, emb.shape[1]), value=True)
        return prefix, valid

    def forward(self, batch):
        # Future frames never reach the host's action path.
        obs = {k: v for k, v in batch.items() if not k.startswith("future")}
        prefix, valid = self.prefix(obs)
        action = self.host.flow_loss(obs, prefix, valid)
        if not self.weight:
            return action.mean()
        targets = self.tokenizer.encode(batch["future_images"]).ids
        scene = self.scene.loss(self.host.run_prefix_lm, prefix, valid, targets)
        return action.mean() + self.weight * scene

    @torch.no_grad()
    def predict_action(self, obs):
        return self.host.sample_actions(obs, *self.prefix(obs))

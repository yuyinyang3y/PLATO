"""Verify the pi0.5 integration contract with a small CPU host and synthetic inputs."""

from types import SimpleNamespace
import torch
from torch import nn
from plato.policies.pi05.adapter import Pi05PLATO


class DummyTokenizer(nn.Module):
    def encode(self, x):
        return SimpleNamespace(pre_vq=x) if x.ndim == 3 else SimpleNamespace(ids=x)


class ExampleHost(nn.Module):
    def embed_observation(self, batch):
        tokens = batch["prefix"]
        return tokens, torch.ones(tokens.shape[:2], dtype=torch.bool)

    def run_prefix_lm(self, x, visible, positions):
        return nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=visible)

    def flow_loss(self, obs, prefix, valid):
        assert "future_images" not in obs
        return (prefix.mean(1) - obs["velocity"]).square()

    def sample_actions(self, obs, prefix, valid):
        return prefix.mean(1)


if __name__ == "__main__":
    model = Pi05PLATO(ExampleHost(), DummyTokenizer(), width=32)
    batch = dict(
        prefix=torch.randn(2, 8, 32),
        velocity=torch.randn(2, 32),
        images=torch.randn(2, 128, 16),
        future_images=torch.randint(16384, (2, 128)),
    )
    loss = model(batch)
    loss.backward()
    print(
        "Example joint loss",
        loss.item(),
        "scene gradient",
        model.scene.embedding.weight.grad.norm().item(),
    )

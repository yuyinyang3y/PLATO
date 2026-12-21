"""Adapters are learned by the policy. The scene tokenizer stays frozen."""

import torch
from torch import nn


class ContinuousContext(nn.Module):
    def __init__(self, hidden_size, dim=16, *, init_seed=None):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, hidden_size)
        # Wall-OSS seeds Xavier after constructing the modules. A local
        # generator reproduces those weights without resetting the training RNG.
        generator = None
        if init_seed is not None:
            generator = torch.Generator(device=self.proj.weight.device).manual_seed(
                int(init_seed)
            )
        nn.init.xavier_uniform_(self.proj.weight, generator=generator)
        nn.init.zeros_(self.proj.bias)

    def forward(self, features):
        return self.proj(self.norm(features.to(self.norm.weight)))

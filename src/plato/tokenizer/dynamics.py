"""Robot-state-conditioned forward and inverse scene dynamics."""

import torch
import torch.nn as nn

from .attention import make_transformer


class _StateEncoder(nn.Module):
    def __init__(self, state_dim: int, latent_dim: int):
        super().__init__()
        self.state_dim = int(state_dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(
        self, state: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if state.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected state_dim={self.state_dim}, got {state.shape[-1]}"
            )
        if mask is not None:
            state = state * mask.to(state.dtype)
        return self.net(state)


class ForwardDynamicsPredictor(nn.Module):
    """``(Z_t, s_t, s_t+k, k) -> Z_t+k`` for arbitrary scene token count."""

    def __init__(
        self,
        latent_dim: int = 512,
        state_dim: int = 7,
        num_heads: int = 8,
        num_layers: int = 4,
        max_horizon: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.current_state_encoder = _StateEncoder(state_dim, latent_dim)
        self.future_state_encoder = _StateEncoder(state_dim, latent_dim)
        self.horizon_embed = nn.Embedding(max_horizon + 1, latent_dim)
        self.type_embed = nn.Embedding(4, latent_dim)
        self.transformer = make_transformer(latent_dim, num_heads, num_layers, dropout)
        self.out_norm = nn.LayerNorm(latent_dim)

    def forward(
        self,
        z_current: torch.Tensor,
        state_current: torch.Tensor,
        state_future: torch.Tensor,
        horizon: torch.Tensor,
        state_current_mask: torch.Tensor | None = None,
        state_future_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, num_scene_tokens, _ = z_current.shape
        state_t = self.current_state_encoder(
            state_current, state_current_mask
        ).unsqueeze(1)
        state_f = self.future_state_encoder(state_future, state_future_mask).unsqueeze(
            1
        )
        horizon = self.horizon_embed(horizon.long()).unsqueeze(1)
        z = z_current + self.type_embed.weight[0]
        condition = torch.cat(
            [
                state_t + self.type_embed.weight[1],
                state_f + self.type_embed.weight[2],
                horizon + self.type_embed.weight[3],
            ],
            dim=1,
        )
        output = self.transformer(torch.cat([z, condition], dim=1))
        return self.out_norm(output[:, :num_scene_tokens])


class InverseDynamicsPredictor(nn.Module):
    """``(Z_t, Z_t+k, s_t, k) -> s_t+k``; current state is always present."""

    def __init__(
        self,
        latent_dim: int = 512,
        state_dim: int = 7,
        num_heads: int = 8,
        num_layers: int = 4,
        max_horizon: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.current_state_encoder = _StateEncoder(state_dim, latent_dim)
        self.horizon_embed = nn.Embedding(max_horizon + 1, latent_dim)
        self.type_embed = nn.Embedding(5, latent_dim)
        self.output_query = nn.Parameter(torch.randn(1, latent_dim) * 0.02)
        self.transformer = make_transformer(latent_dim, num_heads, num_layers, dropout)
        self.out_norm = nn.LayerNorm(latent_dim)
        self.out_proj = nn.Linear(latent_dim, state_dim)

    def forward(
        self,
        z_current: torch.Tensor,
        z_future: torch.Tensor,
        state_current: torch.Tensor,
        horizon: torch.Tensor,
        state_current_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = z_current.shape[0]
        query = (
            self.output_query.unsqueeze(0).expand(batch, -1, -1)
            + self.type_embed.weight[0]
        )
        state = self.current_state_encoder(state_current, state_current_mask).unsqueeze(
            1
        )
        horizon_token = self.horizon_embed(horizon.long()).unsqueeze(1)
        sequence = torch.cat(
            [
                query,
                z_current + self.type_embed.weight[1],
                z_future + self.type_embed.weight[2],
                state + self.type_embed.weight[3],
                horizon_token + self.type_embed.weight[4],
            ],
            dim=1,
        )
        output = self.transformer(sequence)
        return self.out_proj(self.out_norm(output[:, 0]))

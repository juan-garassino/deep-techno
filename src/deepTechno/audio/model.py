"""Flow-matching Transformer on codec latents (rectified flow).

Training: ``x_t = (1 - t) * noise + t * latents`` and the network predicts the
velocity ``latents - noise`` (:func:`flow_loss`). Sampling integrates that
velocity from noise (``t = 0``) to data (``t = 1``) with Euler steps
(:meth:`FlowTransformer.sample`).

Conditioning, both optional and both dropped at random in training so that
classifier-free guidance works at sampling time:

- tempo: an embedding of the BPM (learned "no tempo" vector when absent or NaN),
- grid: ``(frames, 6)`` drum/bass/lead/pad activity aligned to the latent
  frames (learned "no grid" vector when absent).

Latents are standardised per channel with statistics stored in the model
(:meth:`FlowTransformer.set_latent_stats`).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def sinusoidal(values: Tensor, dim: int, max_period: float = 10000.0) -> Tensor:
    """``(...,)`` floats -> ``(..., dim)`` sin/cos features."""
    freqs = torch.exp(-math.log(max_period) * torch.arange(dim // 2, device=values.device) / (dim // 2))
    angles = values[..., None].float() * freqs
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class FlowBlock(nn.Module):
    """Pre-norm Transformer block; the global condition scales and shifts both normalised streams."""

    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model))
        self.modulation = nn.Linear(d_model, 4 * d_model)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: Tensor, global_cond: Tensor) -> Tensor:
        scale1, shift1, scale2, shift2 = self.modulation(global_cond)[:, None].chunk(4, dim=-1)
        h = self.norm1(x) * (1 + scale1) + shift1
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ff(self.norm2(x) * (1 + scale2) + shift2)


class FlowTransformer(nn.Module):
    def __init__(self, latent_dim: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 4,
                 dim_ff: int | None = None, grid_channels: int = 6, dropout: float = 0.0):
        super().__init__()
        self.config = {"latent_dim": latent_dim, "d_model": d_model, "n_heads": n_heads, "n_layers": n_layers,
                       "dim_ff": dim_ff, "grid_channels": grid_channels, "dropout": dropout}
        self.latent_dim, self.d_model, self.grid_channels = latent_dim, d_model, grid_channels
        self.in_proj = nn.Linear(latent_dim, d_model)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.bpm_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.null_bpm = nn.Parameter(torch.zeros(d_model))
        self.grid_proj = nn.Linear(grid_channels, d_model)
        self.null_grid = nn.Parameter(torch.zeros(d_model))
        self.blocks = nn.ModuleList(FlowBlock(d_model, n_heads, dim_ff or 4 * d_model, dropout) for _ in range(n_layers))
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.register_buffer("latent_mean", torch.zeros(1, latent_dim, 1))
        self.register_buffer("latent_std", torch.ones(1, latent_dim, 1))

    # ----------------------------------------------------------------- latent scaling

    def set_latent_stats(self, latents: Tensor) -> None:
        """Store per-channel mean/std of ``(N, C, L)`` training latents."""
        self.latent_mean.copy_(latents.mean(dim=(0, 2), keepdim=True))
        self.latent_std.copy_(latents.std(dim=(0, 2), keepdim=True).clamp_min(1e-5))

    def normalise(self, latents: Tensor) -> Tensor:
        return (latents - self.latent_mean) / self.latent_std

    def denormalise(self, x: Tensor) -> Tensor:
        return x * self.latent_std + self.latent_mean

    # ----------------------------------------------------------------- network

    def forward(self, x: Tensor, t: Tensor, bpm: Tensor | None = None, grid: Tensor | None = None,
                drop_bpm: Tensor | None = None, drop_grid: Tensor | None = None) -> Tensor:
        """Velocity for normalised ``x`` ``(B, C, L)`` at times ``t`` ``(B,)`` in [0, 1].

        ``bpm`` ``(B,)`` and ``grid`` ``(B, L, G)`` are optional; ``drop_*`` are
        boolean ``(B,)`` masks that replace a condition by its null embedding.
        """
        batch, _, frames = x.shape
        positions = sinusoidal(torch.arange(frames, device=x.device), self.d_model)
        global_cond = self.time_mlp(sinusoidal(1000.0 * t, self.d_model))

        bpm_emb = self.null_bpm.expand(batch, -1)
        if bpm is not None:
            unknown = torch.isnan(bpm) if drop_bpm is None else torch.isnan(bpm) | drop_bpm
            known = self.bpm_mlp(sinusoidal(4.0 * torch.nan_to_num(bpm, nan=120.0), self.d_model))
            bpm_emb = torch.where(unknown[:, None], bpm_emb, known)
        global_cond = global_cond + bpm_emb

        grid_emb = self.null_grid.expand(batch, frames, -1)
        if grid is not None:
            known = self.grid_proj(grid)
            grid_emb = known if drop_grid is None else torch.where(drop_grid[:, None, None], grid_emb, known)

        h = self.in_proj(x.transpose(1, 2)) + positions + grid_emb
        for block in self.blocks:
            h = block(h, global_cond)
        return self.out_proj(self.out_norm(h)).transpose(1, 2)

    @torch.no_grad()
    def sample(self, batch_size: int, n_frames: int, bpm: Tensor | None = None, grid: Tensor | None = None,
               steps: int = 32, cfg_scale: float = 1.0, generator: torch.Generator | None = None) -> Tensor:
        """Euler sampler. Returns de-normalised latents ``(B, C, n_frames)`` ready for ``codec.decode``.

        With a condition and ``cfg_scale != 1`` each step evaluates the network
        twice: ``v = v_uncond + cfg_scale * (v_cond - v_uncond)``.
        """
        device = self.out_proj.weight.device
        x = torch.randn(batch_size, self.latent_dim, n_frames, generator=generator).to(device)
        guided = cfg_scale != 1.0 and (bpm is not None or grid is not None)
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            v = self(x, t, bpm, grid)
            if guided:
                v_uncond = self(x, t)
                v = v_uncond + cfg_scale * (v - v_uncond)
            x = x + v / steps
        return self.denormalise(x)


def flow_loss(model: FlowTransformer, latents: Tensor, bpm: Tensor | None = None, grid: Tensor | None = None,
              p_drop: float = 0.1, generator: torch.Generator | None = None) -> Tensor:
    """Rectified-flow loss on raw ``latents`` ``(B, C, L)``: MSE between predicted and true velocity.

    ``t`` is logit-normal (more weight on the middle of the path). Each given
    condition is dropped independently with probability ``p_drop``.
    """
    device = latents.device
    batch = len(latents)
    rand = lambda *shape: torch.rand(*shape, generator=generator).to(device)  # noqa: E731
    x1 = model.normalise(latents)
    x0 = torch.randn(x1.shape, generator=generator).to(device)
    t = torch.sigmoid(torch.randn(batch, generator=generator)).to(device)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
    drop_bpm = rand(batch) < p_drop if bpm is not None else None
    drop_grid = rand(batch) < p_drop if grid is not None else None
    return F.mse_loss(model(xt, t, bpm, grid, drop_bpm, drop_grid), x1 - x0)


def save_flow(model: FlowTransformer, codec_spec: dict, path: str, extra: dict | None = None) -> None:
    """One file with the flow model, its latent statistics and the codec it was trained on."""
    torch.save({"config": model.config, "state_dict": model.state_dict(), "codec": codec_spec, **(extra or {})}, path)


def load_flow(path: str, device: str = "cpu") -> tuple[FlowTransformer, dict]:
    """Returns ``(model, checkpoint dict)``; rebuild the codec with ``load_codec(checkpoint["codec"])``."""
    ckpt = torch.load(path, map_location=device)
    model = FlowTransformer(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt

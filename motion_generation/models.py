"""EEG features, motion predictors, and deterministic DDIM sampling."""

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .data import EEG_CHANNELS, EEG_HZ, MOTION_DIM, MOTION_HZ, MOVEMENT_CLASSES


class EEGEncoder(nn.Module):
    """Time-domain EEGNet trained on executed movements, with feature access."""

    def __init__(self):
        super().__init__()
        from braindecode.models import EEGNet

        self.network = EEGNet(
            n_chans=EEG_CHANNELS, n_outputs=len(MOVEMENT_CLASSES), n_times=EEG_HZ, sfreq=EEG_HZ,
            final_layer_with_constraint=True,
        )
        self.feature_dim = self.network.final_layer.linearconstraint.in_features

    def forward(self, eeg):
        return self.network(eeg)

    def encode(self, eeg):
        # In Braindecode 2.0, final_layer flattens and classifies drop_2's output.
        for name, layer in self.network.named_children():
            if name == "final_layer":
                break
            eeg = layer(eeg)
        return eeg.flatten(1)


def motion_loss(prediction, target, velocity_weight=1.0):
    """MSE for pose and frame differences, both in standardized feature units."""
    pose = F.mse_loss(prediction, target)
    velocity = F.mse_loss(prediction.diff(dim=1), target.diff(dim=1))
    return pose + velocity_weight * velocity


class MotionRegressor(nn.Module):
    """Predict a single clip from EEG features using one token per output frame."""

    def __init__(self, condition_dim, frames=MOTION_HZ, motion_dim=MOTION_DIM, width=128, depth=4):
        super().__init__()
        self.condition = nn.Linear(condition_dim, width)
        self.positions = nn.Parameter(torch.randn(1, frames, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=4 * width, batch_first=True,
            activation="gelu", dropout=0.0, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        self.output = nn.Linear(width, motion_dim)

    def forward(self, condition):
        tokens = self.positions + self.condition(condition)[:, None]
        return self.output(self.transformer(tokens))


class AdaptiveBlock(nn.Module):
    """Use timestep and EEG to set each normalization's scale and shift."""

    def __init__(self, width):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.ffn_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 4 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, tokens, context):
        attn_scale, attn_shift, ffn_scale, ffn_shift = self.modulation(context[:, None]).chunk(4, dim=-1)
        query = self.attention_norm(tokens) * (1 + attn_scale) + attn_shift
        tokens = tokens + self.attention(query, query, query, need_weights=False)[0]
        hidden = self.ffn_norm(tokens) * (1 + ffn_scale) + ffn_shift
        return tokens + self.ffn(hidden)


class MotionDenoiser(nn.Module):
    """Predict the clean clip given a noisy clip and an optional EEG condition."""

    def __init__(self, condition_dim, frames=MOTION_HZ, motion_dim=MOTION_DIM, width=128, depth=4):
        super().__init__()
        self.frames = frames
        self.motion_dim = motion_dim
        self.null_condition = nn.Parameter(torch.zeros(condition_dim))
        self.input = nn.Linear(motion_dim, width)
        self.positions = nn.Parameter(torch.randn(1, frames, width) * 0.02)
        self.condition = nn.Linear(condition_dim, width)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        exponents = torch.arange(width // 2) / (width // 2)
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * exponents))
        self.blocks = nn.ModuleList(AdaptiveBlock(width) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, motion_dim))

    def forward(self, noisy, timestep, condition=None):
        if condition is None:
            condition = self.null_condition.expand(noisy.shape[0], -1)
        angles = timestep[:, None] * self.frequencies[None]
        time_embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        context = self.time(time_embedding) + self.condition(condition)

        tokens = self.input(noisy) + self.positions
        for block in self.blocks:
            tokens = block(tokens, context)
        return self.output(tokens)


class MotionDiffusion(nn.Module):
    """Cosine noise schedule indexed from 0 (clean) to `timesteps` (noisiest)."""

    def __init__(self, timesteps=1000):
        super().__init__()
        if timesteps < 1:
            raise ValueError("timesteps must be positive")
        self.timesteps = timesteps
        time = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
        cosine = torch.cos((time + 0.008) / 1.008 * math.pi / 2).square()
        beta = (1 - cosine[1:] / cosine[:-1]).clamp(max=0.999)
        alpha_bar = F.pad((1 - beta).cumprod(0), (1, 0), value=1)
        self.register_buffer("alpha_bar", alpha_bar.float())

    def loss(self, model, clean, condition, velocity_weight=1.0, condition_dropout=0.1, *, generator=None):
        """Sample one noise level per clip and sometimes replace EEG with the null token."""
        batch = len(clean)
        timestep = torch.randint(1, self.timesteps + 1, (batch,), device=clean.device, generator=generator)
        alpha = self.alpha_bar[timestep, None, None]
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
        if condition_dropout:
            drop = torch.rand((batch, 1), device=clean.device, generator=generator) < condition_dropout
            condition = torch.where(drop, model.null_condition, condition)
        prediction = model(noisy, timestep, condition)
        return motion_loss(prediction, clean, velocity_weight)

    @torch.no_grad()
    def sample(self, model, condition, *, steps=50, guidance=1.0, generator=None, unconditional=None):
        """Apply constant or per-step classifier-free guidance to each clean DDIM prediction.

        `unconditional` replaces the all-null condition as the guidance reference, for example a
        condition with only its EEG part nulled.
        """
        if not 1 <= steps <= self.timesteps:
            raise ValueError(f"steps must be between 1 and {self.timesteps}")
        weights = tuple(guidance) if isinstance(guidance, Sequence) else (guidance,) * steps
        if len(weights) != steps or any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("guidance must provide one finite non-negative weight per DDIM step")

        batch = len(condition)
        noisy = torch.randn(
            (batch, model.frames, model.motion_dim),
            device=condition.device, dtype=condition.dtype, generator=generator,
        )
        schedule = torch.linspace(self.timesteps, 0, steps + 1).round().int().tolist()
        for current, previous, weight in zip(schedule[:-1], schedule[1:], weights, strict=True):
            timestep = torch.full((batch,), current, dtype=torch.long, device=noisy.device)
            if weight == 0:
                clean = model(noisy, timestep, unconditional)
            elif weight == 1:
                clean = model(noisy, timestep, condition)
            else:
                unconditioned = model(noisy, timestep, unconditional)
                conditioned = model(noisy, timestep, condition)
                clean = unconditioned + weight * (conditioned - unconditioned)

            if previous == 0:
                return clean
            alpha, prev_alpha = self.alpha_bar[current], self.alpha_bar[previous]
            noise = (noisy - alpha.sqrt() * clean) / (1 - alpha).sqrt()
            noisy = prev_alpha.sqrt() * clean + (1 - prev_alpha).sqrt() * noise

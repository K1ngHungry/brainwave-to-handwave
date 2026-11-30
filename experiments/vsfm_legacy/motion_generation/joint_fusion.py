"""Differentiable EEG feature fusion and continuous-condition motion flow."""

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .conformer_encoder import ConformerEncoder
from .data import CLASS_NAMES, EEG_CHANNELS, EEG_HZ, MOTION_DIM, PROTOCOL_NAME
from .eeg_flow import ActionProbe, CONDITION_DROPOUT, sample_flow
from .joint_learning import check_normalization, cpu_state, make_loader, recognition_scores
from .models import MotionDenoiser


MODES = ("frozen", "joint", "continuous", "continuous_aux")
LATENT_DIM = 32
BANDS = ((8, 13), (13, 18), (18, 23), (23, 31))
FUSION_DIM = 4 * EEG_CHANNELS + 32 + EEG_CHANNELS * (EEG_CHANNELS - 1) // 2
SCHEMA = "joint-fusion-flow-v2"


class EEGDescriptors(nn.Module):
    """Torch equivalent of the existing log-band-power/Fisher-correlation features."""

    def __init__(self):
        super().__init__()
        frequencies = torch.fft.rfftfreq(EEG_HZ, d=1 / EEG_HZ)
        bands = torch.stack([((frequencies >= low) & (frequencies < high)).float() for low, high in BANDS])
        self.register_buffer("band_weights", bands / bands.sum(dim=1, keepdim=True))
        self.register_buffer("upper_triangle", torch.triu_indices(EEG_CHANNELS, EEG_CHANNELS, offset=1))

    def forward(self, eeg):
        power = torch.fft.rfft(eeg, dim=-1).abs().square()
        log_power = torch.log1p(power @ self.band_weights.T).flatten(1)
        centered = eeg - eeg.mean(dim=-1, keepdim=True)
        normalized = centered / centered.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        correlation = normalized @ normalized.transpose(1, 2)
        first, second = self.upper_triangle
        spatial = torch.atanh(correlation[:, first, second].clamp(-0.98, 0.98))
        return log_power, spatial


class FusedMotionFlow(nn.Module):
    """656 fused EEG features -> class probabilities + optional 32D latent.

    All modes use the same 36-column generator condition projection. The last
    32 columns start at zero; this preserves the pretrained generator exactly.
    In frozen/joint categorical controls those condition entries remain zero.
    """

    def __init__(self, mode="joint"):
        super().__init__()
        self.encoder = ConformerEncoder()
        if self.encoder.feature_dim != 32:
            raise ValueError("This fusion layout requires the compact 32D Conformer")
        self.descriptors = EEGDescriptors()
        self.register_buffer("feature_mean", torch.zeros(FUSION_DIM))
        self.register_buffer("feature_scale", torch.ones(FUSION_DIM))
        self.head = nn.Linear(FUSION_DIM, len(CLASS_NAMES))
        self.latent = nn.Sequential(nn.Linear(FUSION_DIM, 128), nn.SiLU(), nn.LayerNorm(128),
                                    nn.Linear(128, LATENT_DIM), nn.LayerNorm(LATENT_DIM))
        self.flow = MotionDenoiser(len(CLASS_NAMES) + LATENT_DIM, width=64, depth=3)
        self.set_mode(mode)

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown fusion mode: {mode}")
        self.mode = mode
        self.use_continuous = mode in ("continuous", "continuous_aux")
        self.encoder.requires_grad_(mode != "frozen")
        self.encoder.network.final_layer.requires_grad_(False)
        self.head.requires_grad_(True)
        self.latent.requires_grad_(self.use_continuous)
        self.flow.requires_grad_(True)
        return self

    def train(self, mode=True):
        super().train(mode)
        # Match the first experiment: fixed pretrained dropout/BN behavior.
        self.encoder.eval()
        return self

    def raw_features(self, eeg):
        power, spatial = self.descriptors(eeg)
        return torch.cat((power, self.encoder.encode(eeg), spatial), dim=-1)

    def forward(self, eeg):
        features = (self.raw_features(eeg) - self.feature_mean) / self.feature_scale
        logits = self.head(features)
        latent = self.latent(features) if self.use_continuous else features.new_zeros((len(eeg), LATENT_DIM))
        return logits, torch.cat((logits.softmax(dim=-1), latent), dim=-1)

    def load_action_flow(self, state):
        expanded = {key: value.clone() for key, value in state.items()}
        original = state["condition.weight"]
        expanded["condition.weight"] = original.new_zeros((original.shape[0], len(CLASS_NAMES) + LATENT_DIM))
        expanded["condition.weight"][:, :len(CLASS_NAMES)] = original
        expanded["null_condition"] = torch.cat((state["null_condition"], original.new_zeros(LATENT_DIM)))
        self.flow.load_state_dict(expanded)


def differentiable_sample(flow, condition, steps, rng):
    """Short midpoint rollout from pure noise; never sees a target motion clip."""
    clips = torch.randn((len(condition), flow.frames, flow.motion_dim),
                         device=condition.device, dtype=condition.dtype, generator=rng)
    dt = 1.0 / steps
    for step in range(steps):
        time = condition.new_full((len(condition),), step * dt * 1000)
        velocity = flow(clips, time, condition)
        midpoint = clips + 0.5 * dt * velocity
        clips = clips + dt * flow(midpoint, time + dt * 500, condition)
    return clips


def log_amplitude(motion):
    # Population temporal variance; finite derivatives even for stationary clips.
    centered = motion - motion.mean(dim=1, keepdim=True)
    return (centered.square().mean(dim=1) + 1e-6).sqrt().clamp_min(1e-3).log()


def training_objective(model, eeg, target, labels, weights, rng, *, ce_weight=0.1,
                       probe=None, amplitude_prototypes=None, aux_weight=0.0,
                       aux_rng=None, aux_steps=4, aux_batch_size=32):
    logits, condition = model(eeg)
    batch = len(eeg)
    time = torch.rand((batch, 1, 1), device=eeg.device, generator=rng)
    noise = torch.randn(target.shape, device=eeg.device, dtype=target.dtype, generator=rng)
    point = noise.lerp(target, time)
    dropped = torch.rand((batch, 1), device=eeg.device, generator=rng) < CONDITION_DROPOUT
    context = torch.where(dropped, model.flow.null_condition, condition)
    velocity = model.flow(point, time[:, 0, 0] * 1000, context)
    mse = (velocity - (target - noise)).square().mean(dim=(1, 2))
    generation = (mse * (0.5 + 0.5 * weights[labels])).mean()
    classification = F.cross_entropy(logits, labels, weight=weights)
    zero = generation.new_zeros(())
    action, amplitude = zero, zero
    if aux_weight > 0:
        if probe is None or amplitude_prototypes is None or aux_rng is None:
            raise ValueError("Auxiliary supervision needs frozen probe, train-only amplitudes and separate RNG")
        count = min(batch, aux_batch_size)
        generated = differentiable_sample(model.flow, condition[:count], aux_steps, aux_rng)
        action = F.cross_entropy(probe(generated), labels[:count], weight=weights)
        amplitude = F.smooth_l1_loss(log_amplitude(generated), amplitude_prototypes[labels[:count]])
    loss = generation + ce_weight * classification + aux_weight * (action + 0.5 * amplitude)
    return loss, {"flow": generation, "ce": classification, "action": action, "amplitude": amplitude}


def fit_motion_probe(train, validation, weights, args, device):
    """Independent differentiable training teacher; evaluator remains logistic regression."""
    probe = ActionProbe().to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    loader = make_loader((train[1], train[2]), args.batch_size, 10000)
    best_rank, best_state, best_epoch = None, None, 0
    history = []
    for epoch in range(1, args.probe_epochs + 1):
        probe.train()
        for motion, label in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(probe(motion), label, weight=weights)
            loss.backward()
            optimizer.step()
        probe.eval()
        with torch.no_grad():
            logits = torch.cat([probe(x) for x in validation[1].split(args.batch_size)])
            ce = F.cross_entropy(logits, validation[2], weight=weights).item()
            scores = recognition_scores(logits.cpu().numpy(), validation[2].cpu().numpy())
        rank = (scores["task_macro_accuracy"], -ce)
        history.append({"epoch": epoch, "ce": ce, **scores})
        if best_rank is None or rank > best_rank:
            best_rank, best_state, best_epoch = rank, cpu_state(probe), epoch
    probe.load_state_dict(best_state)
    probe.eval().requires_grad_(False)
    prototypes = torch.stack([log_amplitude(train[1][train[2] == i]).mean(dim=0)
                              for i in range(len(CLASS_NAMES))])
    return probe, prototypes, {"best_epoch": best_epoch, "validation": history[best_epoch - 1], "history": history}


def load_fusion(path, pairs, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != SCHEMA or saved.get("protocol") != PROTOCOL_NAME:
        raise ValueError("Expected a joint-fusion-flow-v2 midway checkpoint")
    if saved.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Checkpoint class names do not match")
    check_normalization(saved, pairs)
    model = FusedMotionFlow(saved["selection"]["mode"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval(), saved["selection"]

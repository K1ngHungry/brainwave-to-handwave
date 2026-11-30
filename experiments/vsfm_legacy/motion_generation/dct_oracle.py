"""Label-only DCT motion flow and phase-independent motion constraints."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import CLASS_NAMES, JOINT_VALUES, MOTION_DIM, MOTION_HZ, PROTOCOL_NAME
from .joint_learning import check_normalization
from .models import MotionDenoiser


SCHEMA = "dct-oracle-flow-v1"
VARIANTS = ("flow", "spectral_4", "spectral_schedule")


class DCTCodec(nn.Module):
    """Orthonormal DCT-II, with coefficient statistics fitted only on training clips."""

    def __init__(self, components=12):
        super().__init__()
        if not 1 <= components <= MOTION_HZ:
            raise ValueError("DCT components must be between 1 and 30")
        self.components = components
        time = torch.arange(MOTION_HZ, dtype=torch.float64)[:, None] + 0.5
        frequency = torch.arange(components, dtype=torch.float64)[None]
        basis = torch.cos(math.pi * time * frequency / MOTION_HZ) * math.sqrt(2 / MOTION_HZ)
        basis[:, 0] /= math.sqrt(2)
        self.register_buffer("basis", basis.float())
        self.register_buffer("mean", torch.zeros(1, components, MOTION_DIM))
        self.register_buffer("scale", torch.ones(1, components, MOTION_DIM))

    def raw_encode(self, motion):
        return torch.einsum("tk,...td->...kd", self.basis, motion)

    def project(self, motion):
        return torch.einsum("tk,...kd->...td", self.basis, self.raw_encode(motion))

    @torch.no_grad()
    def fit(self, training_motion):
        coefficients = self.raw_encode(training_motion)
        self.mean.copy_(coefficients.mean(dim=0, keepdim=True))
        self.scale.copy_(coefficients.std(dim=0, correction=0, keepdim=True).clamp_min(1e-3))
        return self

    def encode(self, motion):
        return (self.raw_encode(motion) - self.mean) / self.scale

    def decode(self, coefficients):
        return torch.einsum("tk,...kd->...td", self.basis, coefficients * self.scale + self.mean)


class DCTMotionFlow(nn.Module):
    def __init__(self, components=12):
        super().__init__()
        self.codec = DCTCodec(components)
        self.flow = MotionDenoiser(len(CLASS_NAMES), frames=components, width=64, depth=3)
        # Tokens represent frequency bins, not successive physical frames.
        k = torch.arange(components).float()[:, None]
        rates = torch.exp(-math.log(10000) * torch.arange(32).float()[None] / 32)
        positions = torch.cat((torch.sin(k * rates), torch.cos(k * rates)), dim=1) * 0.1
        positions[0] += 0.5  # distinguish the DC pose coefficient
        with torch.no_grad():
            self.flow.positions.copy_(positions[None])

    def initialize_trunk(self, state):
        # Coordinate input/output and token positions have changed semantics.
        transfer = {key: value for key, value in state.items()
                    if not key.startswith(("input.", "output.", "positions"))}
        missing, unexpected = self.flow.load_state_dict(transfer, strict=False)
        if unexpected or any(not key.startswith(("input.", "output.", "positions")) for key in missing):
            raise ValueError("Unexpected pretrained trunk layout")


def frame_flow_weights(path, pairs):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    check_normalization(saved, pairs)
    if saved.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Expected a four-condition midway flow")
    if "state" in saved:
        state = {key.removeprefix("flow."): value for key, value in saved["state"].items() if key.startswith("flow.")}
        state["condition.weight"] = state["condition.weight"][:, :4].clone()
        state["null_condition"] = state["null_condition"][:4].clone()
    else:
        state = saved["flow"]
    return state


def conditions(labels):
    return F.one_hot(labels, num_classes=len(CLASS_NAMES)).float()


def integrate(flow, context, noise, steps):
    """Differentiable midpoint integration shared by training and evaluation."""
    value = noise
    dt = 1 / steps
    for index in range(steps):
        time = value.new_full((len(value),), index * dt * 1000)
        velocity = flow(value, time, context)
        midpoint = value + 0.5 * dt * velocity
        value = value + dt * flow(midpoint, time + 500 * dt, context)
    return value


@torch.no_grad()
def sample_motion(model, labels, *, steps=20, draws=4, batch_size=128, seed=100):
    """Common frame-domain initial noise, projected into the DCT subspace."""
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    results = []
    for batch in labels.repeat_interleave(draws).split(batch_size):
        noise = torch.randn((len(batch), MOTION_HZ, MOTION_DIM), device=device, generator=rng)
        coefficients = model.codec.raw_encode(noise)
        generated = integrate(model.flow, conditions(batch.to(device)), coefficients, steps)
        results.append(model.codec.decode(generated).cpu())
    return torch.cat(results).reshape(len(labels), draws, MOTION_HZ, MOTION_DIM).numpy()


def temporal_statistics(motion, motion_mean, motion_scale):
    physical = motion[..., :JOINT_VALUES] * motion_scale[:JOINT_VALUES] + motion_mean[:JOINT_VALUES]
    centered = physical - physical.mean(dim=-2, keepdim=True)
    amplitude = (centered.square().mean(dim=-2) + 1e-12).sqrt().clamp_min(1e-6).log()
    power = torch.fft.rfft(centered, dim=-2).abs().square().sum(dim=-1)[..., 1:]
    spectrum = (power + 1e-12) / (power.sum(dim=-1, keepdim=True) + 15e-12)
    return amplitude, spectrum


@torch.no_grad()
def fit_temporal_targets(motion, labels, mean, scale):
    amplitude, spectrum = temporal_statistics(motion, mean, scale)
    return {"amplitude": torch.stack([amplitude[labels == i].mean(dim=0) for i in range(4)]),
            "spectrum": torch.stack([spectrum[labels == i].mean(dim=0) for i in range(4)])}


def objective(model, coefficients, labels, weights, rng, *, auxiliary_weight=0.0,
              probe=None, temporal_targets=None, motion_mean=None, motion_scale=None,
              auxiliary_rng=None, auxiliary_steps=4, auxiliary_batch=16):
    context = conditions(labels)
    t = torch.rand((len(labels), 1, 1), device=coefficients.device, generator=rng)
    noise = torch.randn(coefficients.shape, device=coefficients.device, generator=rng)
    point = noise.lerp(coefficients, t)
    drop = torch.rand((len(labels), 1), device=coefficients.device, generator=rng) < 0.1
    context_train = torch.where(drop, model.flow.null_condition, context)
    prediction = model.flow(point, t[:, 0, 0] * 1000, context_train)
    errors = (prediction - (coefficients - noise)).square().mean(dim=(1, 2))
    flow_loss = (errors * (0.5 + 0.5 * weights[labels])).mean()
    zero = flow_loss.new_zeros(())
    parts = {"flow": flow_loss, "action": zero, "amplitude": zero, "spectrum": zero, "quaternion": zero}
    if auxiliary_weight > 0:
        if probe is None or temporal_targets is None or auxiliary_rng is None:
            raise ValueError("Auxiliary loss requires train-only targets and a frozen teacher")
        count = min(len(labels), auxiliary_batch)
        initial = torch.randn((count, model.codec.components, MOTION_DIM), device=coefficients.device, generator=auxiliary_rng)
        generated = model.codec.decode(integrate(model.flow, context[:count], initial, auxiliary_steps))
        selected = labels[:count]
        amplitude, spectrum = temporal_statistics(generated, motion_mean, motion_scale)
        parts["action"] = F.cross_entropy(probe(generated), selected, weight=weights)
        parts["amplitude"] = F.smooth_l1_loss(amplitude, temporal_targets["amplitude"][selected])
        movement = selected != 0
        if movement.any():
            target = temporal_targets["spectrum"][selected[movement]]
            parts["spectrum"] = (spectrum[movement].clamp_min(1e-8).sqrt() - target.clamp_min(1e-8).sqrt()).square().sum(dim=-1).mean()
        quaternion = generated[..., JOINT_VALUES:] * motion_scale[JOINT_VALUES:] + motion_mean[JOINT_VALUES:]
        parts["quaternion"] = (quaternion.norm(dim=-1) - 1).square().mean()
    loss = flow_loss + auxiliary_weight * (parts["action"] + parts["amplitude"] + parts["spectrum"] + 0.1 * parts["quaternion"])
    return loss, parts


def load_dct_model(path, device="cpu", pairs=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != SCHEMA or saved.get("protocol") != PROTOCOL_NAME or saved.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Expected a DCT oracle midway checkpoint")
    if pairs is not None:
        check_normalization(saved, pairs)
    model = DCTMotionFlow(saved["components"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval(), saved

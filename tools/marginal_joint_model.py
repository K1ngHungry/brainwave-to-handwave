"""Enumerated action compatibility, primary-task gradient projection, and bounded G adaptation."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


def mixture_energy(logits, costs, temperature):
    """Exact three-class sum of heuristic denoising energies, not an exact diffusion NLL."""
    if temperature <= 0 or logits.shape != costs.shape:
        raise ValueError("Positive temperature and matching class axes are required")
    return -torch.logsumexp(F.log_softmax(logits, dim=1) - costs / temperature, dim=1).mean()


def merge_gradients(primary, auxiliary, *, project, cap=.25):
    """Keep CE as primary; optionally remove the conflicting auxiliary component."""
    a = torch.cat([x.flatten() for x in primary])
    b = torch.cat([x.flatten() for x in auxiliary])
    dot = a.dot(b)
    if project:
        b = b - torch.minimum(dot, dot.new_zeros(())) / a.square().sum().clamp_min(1e-20) * a
    norm_limit = cap * a.norm()
    scale = torch.minimum(b.new_ones(()), norm_limit / b.norm().clamp_min(1e-20))
    b = b * scale
    combined = a + b
    pieces, offset = [], 0
    for original in primary:
        pieces.append(combined[offset:offset + original.numel()].reshape_as(original))
        offset += original.numel()
    return pieces, {"conflict": float(dot < 0), "raw_dot": float(dot),
                    "used_dot": float(a.dot(b)), "auxiliary_scale": float(scale)}


class ActionConditionAdapter(nn.Module):
    """Only three small action embeddings change; rest and no-EEG embeddings are preserved."""
    def __init__(self, base, null_eeg, fraction=.02):
        super().__init__()
        self.base = copy.deepcopy(base).requires_grad_(False)
        self.offset = nn.Parameter(torch.zeros(3, base.out_features, device=base.weight.device))
        null = null_eeg.detach()[1:4] / 2 + .25
        projection = torch.eye(3, device=null.device) - null[:, None] * null[None] / null.square().sum().clamp_min(1e-20)
        self.register_buffer("projection", projection)
        with torch.no_grad():
            condition = torch.zeros(3, base.in_features, device=base.weight.device)
            condition[:, :4] = (F.one_hot(torch.arange(1, 4, device=condition.device), 4).float() - .25) * 2
            limit = fraction * base(condition).norm(dim=1).clamp_min(.1)
        self.register_buffer("limit", limit)

    def effective(self):
        offset = self.projection @ self.offset
        scale = (offset.norm(dim=1) / self.limit).max().clamp_min(1.)
        return offset / scale

    def forward(self, condition):
        probability = condition[:, 1:4] / 2 + .25
        return self.base(condition) + probability @ self.effective()

    @torch.no_grad()
    def constrain(self):
        self.offset.copy_(self.effective())


def folded_generator_state(model):
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if isinstance(model.condition, ActionConditionAdapter):
        adapter = model.condition
        offset = adapter.effective().detach().cpu()
        for key in list(state):
            if key.startswith("condition."):
                del state[key]
        weight = adapter.base.weight.detach().cpu().clone()
        weight[:, 1:4] += offset.T / 2
        state["condition.weight"] = weight
        state["condition.bias"] = adapter.base.bias.detach().cpu().clone() + offset.sum(0) / 4
    return state


def per_clip_loss(prediction, target):
    return (prediction - target).square().mean(dim=(1, 2)) + (prediction.diff(dim=1) - target.diff(dim=1)).square().mean(dim=(1, 2))


def candidate_costs(model, schedule, motion, subject, known, noise_rng, low, high):
    from strong_joint_model import encode_condition
    n = len(motion)
    timestep = torch.randint(low, high + 1, (n,), device=motion.device, generator=noise_rng)
    alpha = schedule.alpha_bar[timestep, None, None]
    noise = torch.randn(motion.shape, device=motion.device, generator=noise_rng)
    noisy = alpha.sqrt() * motion + (1 - alpha).sqrt() * noise
    labels = torch.arange(1, 4, device=motion.device).repeat(n)
    condition = encode_condition(F.one_hot(labels, 4).float(), subject.repeat_interleave(3), known)
    prediction = model(noisy.repeat_interleave(3, 0), timestep.repeat_interleave(3), condition)
    costs = per_clip_loss(prediction, motion.repeat_interleave(3, 0)).reshape(n, 3)
    return costs, prediction, (noisy, timestep, condition)


def decisions(action_probability, movement_gate):
    prediction = torch.where(movement_gate, action_probability.argmax(1) + 1, 0)
    return prediction, F.one_hot(prediction, 4).float()

"""Trainable EEG band-power encoder and categorical straight-through interface.

The zero-initialized residual starts from the exact per-subject two-stage
logistic decoder. All three experimental arms use this same architecture.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BandPowerEncoder(nn.Module):
    def __init__(self, subjects, hidden=64):
        super().__init__()
        self.register_buffer("subjects", torch.as_tensor(subjects, dtype=torch.long))
        n = len(subjects)
        self.register_buffer("feature_mean", torch.zeros(n, 192))
        self.register_buffer("feature_scale", torch.ones(n, 192))
        self.move_weight = nn.Parameter(torch.zeros(n, 192))
        self.move_bias = nn.Parameter(torch.zeros(n))
        self.action_weight = nn.Parameter(torch.zeros(n, 3, 64))
        self.action_bias = nn.Parameter(torch.zeros(n, 3))
        self.residual = nn.Sequential(nn.Linear(192, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 4))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def indices(self, subject):
        equal = subject[:, None] == self.subjects[None]
        if not bool(equal.any(dim=1).all()):
            raise ValueError("Unknown participant")
        return equal.long().argmax(dim=1)

    def forward(self, power, subject):
        index = self.indices(subject)
        features = (power.flatten(1) - self.feature_mean[index]) / self.feature_scale[index]
        move = (features * self.move_weight[index]).sum(dim=1) + self.move_bias[index] + math.log(3.)
        action = torch.einsum("bi,bci->bc", features[:, :64], self.action_weight[index]) + self.action_bias[index]
        base = torch.cat((F.logsigmoid(-move[:, None]), F.logsigmoid(move[:, None]) + F.log_softmax(action, dim=1)), dim=1)
        return base + self.residual(features)

    @torch.no_grad()
    def initialize(self, power, subject, label, train):
        from sklearn.linear_model import LogisticRegression

        flat = power.reshape(len(power), -1)
        for i, s in enumerate(self.subjects.cpu().numpy()):
            fit = train & (subject == s)
            mean, std = flat[fit].mean(axis=0), flat[fit].std(axis=0)
            std = np.where(std > 1e-8, std, 1.)
            features = (flat - mean) / std
            binary = LogisticRegression(C=.03, class_weight="balanced", max_iter=3000).fit(features[fit], label[fit] != 0)
            action_fit = fit & (label != 0)
            action = LogisticRegression(C=.03, class_weight="balanced", max_iter=3000).fit(features[action_fit, :64], label[action_fit])
            np.testing.assert_array_equal(action.classes_, [1, 2, 3])
            for destination, value in ((self.feature_mean[i], mean), (self.feature_scale[i], std),
                                       (self.move_weight[i], binary.coef_[0]), (self.move_bias[i], binary.intercept_[0]),
                                       (self.action_weight[i], action.coef_), (self.action_bias[i], action.intercept_)):
                destination.copy_(torch.as_tensor(value, device=destination.device, dtype=destination.dtype))
        return self


def straight_through(logits, generator, temperature=1.):
    """One-hot forward pass, relaxed categorical derivative, independent RNG."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    uniform = torch.rand(logits.shape, device=logits.device, dtype=logits.dtype, generator=generator)
    uniform = uniform.clamp(torch.finfo(logits.dtype).eps, 1 - torch.finfo(logits.dtype).eps)
    soft = ((logits - (-uniform.log()).log()) / temperature).softmax(dim=1)
    hard = F.one_hot(soft.argmax(dim=1), num_classes=logits.shape[1]).to(logits.dtype)
    return hard - soft.detach() + soft


def encode_condition(belief, subject, known_subjects):
    subject_code = (subject[:, None] == known_subjects[None]).to(belief.dtype)
    if not bool(subject_code.sum(dim=1).eq(1).all()):
        raise ValueError("Unknown generator participant")
    return torch.cat(((belief - .25) * 2., subject_code), dim=1)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

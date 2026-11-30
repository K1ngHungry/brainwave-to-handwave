"""Fit and sample a motion flow conditioned on a discrete action."""

from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import one_hot
from torch.utils.data import DataLoader, TensorDataset

from .data import CLASS_NAMES, TRAIN_LAST_REP, VAL_REP
from .eeg_flow import fit_flow, sample_flow
from .models import MotionDenoiser


def action_conditions(actions):
    """Encode one integer action ID per clip as a one-hot tensor."""
    actions = np.asarray(actions)
    n_classes = len(CLASS_NAMES)
    if actions.ndim != 1 or not actions.size or not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("Expected a nonempty one-dimensional array of integer action IDs")
    if np.any(actions < 0) or np.any(actions >= n_classes):
        raise ValueError(f"Action IDs must be between 0 and {n_classes - 1}")
    labels = torch.from_numpy(actions.astype(np.int64, copy=True))
    return one_hot(labels, num_classes=n_classes).float(), labels


def fit_action_flow(pairs, args, device):
    """Learn motion distributions for each action using only training windows."""
    train = pairs["rep"] <= TRAIN_LAST_REP
    validation = pairs["rep"] == VAL_REP
    n_classes = len(CLASS_NAMES)
    counts = np.bincount(pairs["label"][train], minlength=n_classes)
    if not np.all(counts > 0) or not validation.any():
        raise ValueError("Action flow needs all training classes and a validation split")

    torch.manual_seed(args.seed)

    def loader(mask, shuffle):
        conditions, labels = action_conditions(pairs["label"][mask])
        clips = torch.from_numpy(pairs["y"][mask]).float()
        return DataLoader(TensorDataset(conditions, clips, labels), batch_size=args.batch_size, shuffle=shuffle)

    model = MotionDenoiser(n_classes, width=64, depth=3).to(device)
    class_weights = torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32, device=device)
    fit_args = SimpleNamespace(epochs=args.epochs, lr=args.lr, seed=args.seed, action_weight=0.0)
    _, best_epoch, best_loss = fit_flow(
        model, loader(train, True), loader(validation, False), class_weights, None, fit_args, device,
    )
    return model, {"best_epoch": best_epoch, "validation_loss": best_loss, "training_class_counts": counts.tolist()}


def sample_action_flow(model, predicted_actions, args, device):
    """Generate draws using externally decoded actions and a shared noise seed."""
    conditions, _ = action_conditions(predicted_actions)
    return sample_flow(model.eval(), conditions, args, device)

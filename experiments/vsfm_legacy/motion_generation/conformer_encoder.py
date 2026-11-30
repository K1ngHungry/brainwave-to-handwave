"""Train a compact EEGConformer on the same movement windows as EEGNet."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import EEG_CHANNELS, EEG_HZ, MOVEMENT_CLASSES, REST_LABEL, TRAIN_LAST_REP, VAL_REP
from .experiment import batches, fit


class ConformerEncoder(nn.Module):
    """Braindecode EEGConformer with access to its pre-classifier features."""

    def __init__(self):
        super().__init__()
        from braindecode.models import EEGConformer

        self.network = EEGConformer(
            n_chans=EEG_CHANNELS,
            n_outputs=len(MOVEMENT_CLASSES),
            n_times=EEG_HZ,
            sfreq=EEG_HZ,
            n_filters_time=32,
            pool_time_length=32,
            pool_time_stride=12,
            num_layers=2,
            num_heads=4,
            return_features=True,
        )
        self.feature_dim = self.network.final_layer.in_features

    def encode(self, eeg):
        # In Braindecode 2.0, return_features exposes the transformer tokens.
        return self.network.fc(self.network(eeg))

    def forward(self, eeg):
        return self.network.final_layer(self.encode(eeg))


def fit_conformer(pairs, args, device):
    """Fit on executed actions and freeze the lowest-validation-loss model."""
    active = pairs["label"] != REST_LABEL
    train_mask = (pairs["rep"] <= TRAIN_LAST_REP) & active
    val_mask = (pairs["rep"] == VAL_REP) & active
    if not train_mask.any() or not val_mask.any():
        raise ValueError("Conformer training requires movement windows in train and validation")

    train_x = torch.from_numpy(pairs["x"][train_mask]).float()
    val_x = torch.from_numpy(pairs["x"][val_mask]).float()
    train_labels = torch.from_numpy(pairs["label"][train_mask]).long() - 1
    val_labels = torch.from_numpy(pairs["label"][val_mask]).long() - 1
    counts = train_labels.bincount(minlength=len(MOVEMENT_CLASSES)).to(device)
    if (counts == 0).any():
        raise ValueError("Conformer training requires all three executed movements")
    class_weights = counts.sum() / (len(counts) * counts)

    def loss(model, eeg, labels, _rng):
        return (F.cross_entropy(model(eeg), labels, reduction="none") * class_weights[labels]).mean()

    torch.manual_seed(args.seed)
    encoder = ConformerEncoder().to(device)
    validation = batches(val_x, val_labels, args.batch_size)
    fit(encoder, "EEGConformer (three movements)",
        batches(train_x, train_labels, args.batch_size, True), validation,
        loss, args.encoder_epochs, args.lr, device)
    encoder.eval().requires_grad_(False)

    correct = 0
    with torch.no_grad():
        for eeg, labels in validation:
            predicted = encoder(eeg.to(device)).argmax(dim=-1)
            correct += (predicted.cpu() == labels).sum().item()
    training_info = {
        "architecture": "Braindecode EEGConformer, 2 attention layers, 4 heads, width 32",
        "feature_dim": encoder.feature_dim,
        "training_windows": len(train_x),
        "validation_windows": len(val_x),
        "validation_three_action_accuracy": correct / len(val_x),
        "epochs": args.encoder_epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    return encoder, training_info

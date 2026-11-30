"""Train an EEG-conditioned motion flow and test its action consistency."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import CLASS_NAMES, DEFAULT_PAIRS, MOTION_DIM, TRAIN_LAST_REP, VAL_REP
from .eeg_guidance import PACKAGED_CHECKPOINT, shuffled_indices
from .experiment import DEFAULT_RUN, device_for, encode, load_models, load_pairs, nonnegative_float, positive_int
from .metrics import evaluate_motion, fit_motion_classifier
from .models import MotionDenoiser


CONDITION_DROPOUT = 0.1


class ActionProbe(nn.Module):
    """Differentiable action supervision, trained only on measured training motion."""

    def __init__(self):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(MOTION_DIM, 48, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(48, 48, kernel_size=5, padding=2),
            nn.SiLU(),
        )
        self.classify = nn.Linear(96, len(CLASS_NAMES))

    def forward(self, motion):
        features = self.temporal(motion.transpose(1, 2))
        return self.classify(torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=1))


def fit_action_probe(clips, labels, class_weights, args, device):
    probe = ActionProbe().to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    train = DataLoader(TensorDataset(clips, labels), batch_size=args.batch_size, shuffle=True)
    for _ in range(args.probe_epochs):
        for motion, label in train:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(probe(motion.to(device)), label.to(device), weight=class_weights)
            loss.backward()
            optimizer.step()
    return probe.eval().requires_grad_(False)


def flow_loss(model, features, target, labels, class_weights, probe, action_weight, *, rng=None):
    batch = len(target)
    time = torch.rand((batch, 1, 1), device=target.device, generator=rng)
    noise = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=rng)
    point = noise.lerp(target, time)
    if model.training:
        dropped = torch.rand((batch, 1), device=target.device, generator=rng) < CONDITION_DROPOUT
        features = torch.where(dropped, model.null_condition, features)
    velocity = model(point, time[:, 0, 0] * 1000, features)
    mse = (velocity - (target - noise)).square().mean(dim=(1, 2))
    loss = (mse * (0.5 + 0.5 * class_weights[labels])).mean()
    if probe is not None:
        endpoint = point + (1 - time) * velocity
        action_loss = F.cross_entropy(probe(endpoint), labels, weight=class_weights)
        loss = loss + action_weight * action_loss
    return loss


def fit_flow(model, train, validation, class_weights, probe, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train:
            features, target, labels = (tensor.to(device) for tensor in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = flow_loss(model, features, target, labels, class_weights, probe, args.action_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite flow training loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        rng = torch.Generator(device=device).manual_seed(args.seed + 1)
        total = 0.0
        with torch.no_grad():
            for batch in validation:
                features, target, labels = (tensor.to(device) for tensor in batch)
                error = flow_loss(model, features, target, labels, class_weights, probe, args.action_weight, rng=rng)
                total += error.item() * len(labels)
        val_loss = total / len(validation.dataset)
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"Non-finite flow validation loss at epoch {epoch}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"flow {epoch:>3}/{args.epochs}  validation loss {val_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    return best_state, best_epoch, best_loss


@torch.no_grad()
def sample_flow(model, features, args, device, *, with_eeg=True):
    """Integrate from Gaussian noise to motion with the explicit midpoint method."""
    rng = torch.Generator(device=device).manual_seed(args.seed)
    clips = []
    dt = 1.0 / args.steps
    for batch in features.repeat_interleave(args.samples, dim=0).split(args.batch_size):
        condition = batch.to(device) if with_eeg else None
        shape = (len(batch), model.frames, model.motion_dim)
        motion = torch.randn(shape, device=device, dtype=features.dtype, generator=rng)
        for step in range(args.steps):
            time = torch.full((len(batch),), step * dt * 1000, device=device)
            velocity = model(motion, time, condition)
            midpoint = motion + (dt / 2) * velocity
            motion = motion + dt * model(midpoint, time + dt * 500, condition)
        clips.append(motion.cpu())
    return torch.cat(clips).reshape(len(features), args.samples, model.frames, model.motion_dim).numpy()


def run(args):
    torch.manual_seed(args.seed)
    device = device_for(args.device)
    pairs = load_pairs(args.pairs)
    encoder, _, _ = load_models(args.checkpoint, pairs, device)
    encoder.requires_grad_(False)
    train = pairs["rep"] <= TRAIN_LAST_REP
    validation = pairs["rep"] == VAL_REP
    test = pairs["rep"] > VAL_REP
    for name, mask in (("training", train), ("validation", validation), ("test", test)):
        if set(pairs["label"][mask]) != set(range(len(CLASS_NAMES))):
            raise ValueError(f"The {name} split must contain rest and all three actions")

    def split(mask):
        eeg = torch.from_numpy(pairs["x"][mask]).float()
        features = encode(encoder, eeg, args.batch_size, device)
        motion = torch.from_numpy(pairs["y"][mask]).float()
        label = torch.from_numpy(pairs["label"][mask]).long()
        return features, motion, label

    model = MotionDenoiser(encoder.feature_dim, width=64, depth=3).to(device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.flow_checkpoint is None:
        train_data, val_data = split(train), split(validation)
        train_loader = DataLoader(TensorDataset(*train_data), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(*val_data), batch_size=args.batch_size)
        counts = train_data[2].bincount(minlength=len(CLASS_NAMES)).to(device)
        class_weights = counts.sum() / (len(counts) * counts)
        probe = None
        if args.action_weight:
            probe = fit_action_probe(train_data[1], train_data[2], class_weights, args, device)
        state, best_epoch, best_loss = fit_flow(model, train_loader, val_loader, class_weights, probe, args, device)
        selection = {"windows": int(validation.sum()), "best_epoch": best_epoch, "loss": best_loss}
        training = {
            "epochs": args.epochs, "learning_rate": args.lr, "action_weight": args.action_weight,
            "probe_epochs": args.probe_epochs if probe is not None else 0,
        }
        flow_checkpoint = args.out.with_suffix(".pt")
        torch.save({"flow": state, "encoder_checkpoint": str(args.checkpoint), "seed": args.seed,
                    "motion_mean": torch.from_numpy(pairs["motion_mean"]),
                    "motion_scale": torch.from_numpy(pairs["motion_scale"]),
                    "training": training, "validation": selection}, flow_checkpoint)
        print(f"Saved {flow_checkpoint}", flush=True)
    else:
        flow_checkpoint = args.flow_checkpoint
        saved = torch.load(flow_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or not isinstance(saved.get("flow"), dict):
            raise ValueError("Expected a flow checkpoint written by eeg_flow")
        for key in ("motion_mean", "motion_scale"):
            value = saved.get(key)
            if not isinstance(value, torch.Tensor) or not np.array_equal(value.numpy(), pairs[key]):
                raise ValueError("The flow checkpoint and paired dataset have different motion normalization")
        model.load_state_dict(saved["flow"])
        selection = saved.get("validation")
        training = saved.get("training", {})
    model.eval()

    # The evaluator is the original motion-only logistic probe, fit on real training clips.
    classifier = fit_motion_classifier(pairs["y"][train], pairs["label"][train])
    features, target, labels = split(test)
    shuffled = features[shuffled_indices(pairs["subject"][test], args.seed)]
    conditions = {}
    for name, eeg, with_eeg in (("matched", features, True), ("shuffled", shuffled, True), ("no_eeg", features, False)):
        clips = sample_flow(model, eeg, args, device, with_eeg=with_eeg)
        metrics = evaluate_motion(clips, target.numpy(), labels.numpy(),
                                  pairs["motion_mean"], pairs["motion_scale"], classifier)
        conditions[name] = metrics
        print(f"test {name:8s}  action macro {metrics['movement_macro_accuracy']:.1%}", flush=True)

    matched = conditions["matched"]["movement_macro_accuracy"]
    results = {
        "primary_metric": "movement_macro_accuracy",
        "encoder_checkpoint": str(args.checkpoint), "flow_checkpoint": str(flow_checkpoint),
        "pairs": str(args.pairs), "device": str(device), "seed": args.seed,
        "batch_size": args.batch_size, **training,
        "condition_dropout": CONDITION_DROPOUT, "midpoint_steps": args.steps,
        "validation": selection,
        "test": {"windows": int(test.sum()), "samples_per_window": args.samples, "conditions": conditions},
        "matched_action_macro_deltas": {
            name: matched - conditions[name]["movement_macro_accuracy"] for name in ("shuffled", "no_eeg")
        },
    }
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    local_checkpoint = DEFAULT_RUN / "models.pt"
    parser.add_argument("--checkpoint", type=Path, default=local_checkpoint if local_checkpoint.is_file()
                        else PACKAGED_CHECKPOINT)
    parser.add_argument("--flow-checkpoint", type=Path, help="Evaluate saved flow weights without training")
    parser.add_argument("--out", type=Path, help="Results JSON path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--epochs", type=positive_int, default=60)
    parser.add_argument("--probe-epochs", type=positive_int, default=30)
    parser.add_argument("--lr", type=nonnegative_float, default=3e-4)
    parser.add_argument("--action-weight", type=nonnegative_float, default=0.5)
    parser.add_argument("--samples", type=positive_int, default=10)
    parser.add_argument("--steps", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.out is None:
        args.out = DEFAULT_RUN / ("eeg_flow.json" if args.flow_checkpoint is None else "eeg_flow_evaluation.json")
    if args.seed < 0 or args.lr == 0:
        parser.error("--seed must be nonnegative and --lr must be positive")
    if args.out.suffix != ".json":
        parser.error("--out must be a JSON path")
    if args.flow_checkpoint is None and args.out.with_suffix(".pt").resolve() == args.checkpoint.resolve():
        parser.error("--out must be a JSON path with a separate flow checkpoint path")
    if args.flow_checkpoint is not None and args.out.resolve() == args.flow_checkpoint.resolve():
        parser.error("--out must be separate from the input flow checkpoint")
    try:
        run(args)
    except (FileNotFoundError, ValueError, ModuleNotFoundError, FloatingPointError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

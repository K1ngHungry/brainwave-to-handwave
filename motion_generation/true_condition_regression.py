"""Regression given the true condition alone: the baseline missing from the condition-only true-label runs.

`experiment.py --condition label` swaps only the diffusion model's input for the one-hot class and keeps the
regression trained on EEG features. This trains the same MotionRegressor, loss, and schedule on the one-hot
class instead and evaluates it with the same metrics.

    uv run python -m motion_generation.true_condition_regression --seed 0 --out runs/diffusion/label/regression_label.json
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import CLASS_NAMES, DEFAULT_PAIRS, TRAIN_LAST_REP, VAL_REP
from .experiment import batches, device_for, fit, load_pairs
from .metrics import evaluate_motion, fit_motion_classifier
from .models import MotionRegressor, motion_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)  # experiment.py's --regression-epochs default
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--velocity-weight", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = device_for(args.device)

    pairs = load_pairs(args.pairs)
    rep, labels = pairs["rep"], pairs["label"]
    onehot = F.one_hot(torch.from_numpy(labels).long(), len(CLASS_NAMES)).float()
    y = torch.from_numpy(pairs["y"]).float()
    train, val, test = rep <= TRAIN_LAST_REP, rep == VAL_REP, rep > VAL_REP

    model = MotionRegressor(len(CLASS_NAMES)).to(device)
    fit(model, "Regression (true condition)",
        batches(onehot[train], y[train], args.batch_size, True), batches(onehot[val], y[val], args.batch_size),
        lambda m, c, motion, _rng: motion_loss(m(c), motion, args.velocity_weight),
        args.epochs, args.lr, device)
    model.eval()
    with torch.no_grad():
        clips = model(onehot[test].to(device)).cpu().numpy()

    classifier = fit_motion_classifier(pairs["y"][train], labels[train])
    result = evaluate_motion(clips, pairs["y"][test], labels[test], pairs["motion_mean"], pairs["motion_scale"],
                             classifier)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, args.out.with_suffix(".pt"))
    args.out.write_text(json.dumps({"seed": args.seed, "condition": "label", "regression": result}, indent=2,
                                   allow_nan=False) + "\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

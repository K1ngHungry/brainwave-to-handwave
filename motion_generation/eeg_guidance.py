"""Select a timestep-dependent CFG schedule on validation and test EEG use."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import CLASS_NAMES, DEFAULT_PAIRS, TRAIN_LAST_REP, VAL_REP
from .experiment import (
    DEFAULT_RUN, checkpoint_condition, device_for, encode, load_models, load_pairs, positive_int, sample_diffusion,
)
from .metrics import evaluate_motion, fit_motion_classifier


PACKAGED_CHECKPOINT = Path(__file__).with_name("models.pt")
FIXED_WEIGHTS = (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3)
PHASE_WEIGHTS = (
    (0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 5, 0),
    (1, 2, 1), (1, 3, 1), (1, 0, 1),
    (1, 1, 0), (0, 1, 1), (1, 0.5, 0), (0, 0.5, 1),
    (1, 0, 0), (2, 0, 0), (3, 0, 0),
    (0, 0, 1), (0, 0, 3), (1, 1, 2), (3, 1, 0.5),
)


def expand_weights(phase_weights, steps):
    """Map high-, medium-, and low-noise thirds to individual DDIM steps."""
    return tuple(phase_weights[3 * step // steps] for step in range(steps))


def shuffled_indices(subjects, seed):
    """Permute EEG within each participant, breaking every original pairing."""
    rng = np.random.default_rng(seed)
    shuffled = np.arange(len(subjects))
    for subject in np.unique(subjects):
        group = np.flatnonzero(subjects == subject)
        if len(group) < 2:
            raise ValueError(f"Participant {subject} needs at least two windows for the shuffled EEG control")
        order = rng.permutation(group)
        shuffled[order] = np.roll(order, 1)
    return shuffled


def evaluate_split(pairs, mask, encoder, denoiser, classifier, args, device, *, seed, draws):
    labels = pairs["label"][mask]
    if set(labels) != set(range(len(CLASS_NAMES))):
        raise ValueError("Every evaluated split must contain rest and all three executed actions")
    features = encode(encoder, torch.from_numpy(pairs["x"][mask]).float(), args.batch_size, device)
    metric_args = (pairs["y"][mask], labels, pairs["motion_mean"], pairs["motion_scale"], classifier)
    sampling = argparse.Namespace(samples=draws, steps=args.steps, batch_size=args.batch_size, seed=seed)

    def score(phase_weights, eeg=features):
        weights = expand_weights(phase_weights, args.steps)
        clips = sample_diffusion(denoiser, eeg, weights, sampling, device)
        return evaluate_motion(clips, *metric_args)

    return features, score


def select_guidance(score):
    """Use three-action macro accuracy on validation, then mean MSE to break ties."""
    candidates = {}
    fixed_candidates = tuple((weight,) * 3 for weight in FIXED_WEIGHTS)
    for phases in fixed_candidates + PHASE_WEIGHTS:
        fixed = phases[0] == phases[1] == phases[2]
        name = f"fixed_{phases[0]:g}" if fixed else "phases_" + "_".join(f"{w:g}" for w in phases)
        metrics = score(phases)
        candidates[name] = {
            "weights": phases,
            "movement_macro_accuracy": metrics["movement_macro_accuracy"],
            "task_accuracy": metrics["task_accuracy"],
            "mse_mean": metrics["mse_mean"],
        }
        print(f"validation {name:20s}  action macro {metrics['movement_macro_accuracy']:.1%}", flush=True)

    def rank(name):
        metrics = candidates[name]
        return metrics["movement_macro_accuracy"], -metrics["mse_mean"]

    best_fixed = max((name for name in candidates if name.startswith("fixed_") and name != "fixed_0"), key=rank)
    best_scheduled = max((name for name in candidates if name.startswith("phases_")), key=rank)
    return candidates, best_fixed, best_scheduled


def run(args):
    device = device_for(args.device)
    pairs = load_pairs(args.pairs)
    encoder, _, denoiser = load_models(args.checkpoint, pairs, device)
    if checkpoint_condition(args.checkpoint) != "eeg":
        raise ValueError("EEG guidance needs a checkpoint trained with --condition eeg")
    train = pairs["rep"] <= TRAIN_LAST_REP
    validation = pairs["rep"] == VAL_REP
    test = pairs["rep"] > VAL_REP
    classifier = fit_motion_classifier(pairs["y"][train], pairs["label"][train])

    _, validation_score = evaluate_split(
        pairs, validation, encoder, denoiser, classifier, args, device,
        seed=args.seed + 1, draws=args.validation_samples,
    )
    candidates, best_fixed, best_scheduled = select_guidance(validation_score)
    fixed_weights = candidates[best_fixed]["weights"]
    scheduled_weights = candidates[best_scheduled]["weights"]
    print(f"selected on validation: {best_fixed} and {best_scheduled}", flush=True)

    features, test_score = evaluate_split(
        pairs, test, encoder, denoiser, classifier, args, device, seed=args.seed, draws=args.samples,
    )
    shuffled = features[shuffled_indices(pairs["subject"][test], args.seed)]
    tests = {}
    for name, weights, eeg in (
        ("no_eeg", (0, 0, 0), features),
        ("fixed_matched", fixed_weights, features),
        ("fixed_shuffled", fixed_weights, shuffled),
        ("scheduled_matched", scheduled_weights, features),
        ("scheduled_shuffled", scheduled_weights, shuffled),
    ):
        metrics = test_score(weights, eeg)
        tests[name] = {"weights": weights, **metrics}
        print(f"test       {name:20s}  action macro {metrics['movement_macro_accuracy']:.1%}", flush=True)

    scheduled_score = tests["scheduled_matched"]["movement_macro_accuracy"]
    result = {
        "primary_metric": "movement_macro_accuracy",
        "checkpoint": str(args.checkpoint),
        "pairs": str(args.pairs),
        "ddim_steps": args.steps,
        "device": str(device),
        "batch_size": args.batch_size,
        "validation": {
            "windows": int(validation.sum()), "samples_per_window": args.validation_samples,
            "seed": args.seed + 1, "selected_fixed": best_fixed, "selected_scheduled": best_scheduled,
            "candidates": candidates,
        },
        "test": {"windows": int(test.sum()), "seed": args.seed, "conditions": tests},
        "test_action_macro_deltas": {
            name: scheduled_score - tests[name]["movement_macro_accuracy"]
            for name in ("fixed_matched", "scheduled_shuffled", "no_eeg")
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    local_checkpoint = DEFAULT_RUN / "models.pt"
    parser.add_argument("--checkpoint", type=Path, default=local_checkpoint if local_checkpoint.is_file()
                        else PACKAGED_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN / "eeg_guidance.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=256)
    parser.add_argument("--steps", type=positive_int, default=50)
    parser.add_argument("--validation-samples", type=positive_int, default=4)
    parser.add_argument("--samples", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=0, help="Test sampling and within-participant shuffle seed")
    args = parser.parse_args()
    if not 3 <= args.steps <= 1000:
        parser.error("--steps must be between 3 and 1000")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        run(args)
    except (FileNotFoundError, ValueError, ModuleNotFoundError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

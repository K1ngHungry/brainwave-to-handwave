"""Is the generator the bottleneck? Give it the true condition and score what it generates.

Uses label-conditioned checkpoints of belief_diffusion.py (`train --condition label`) and, for each one:

1. generates from the true condition, next to a regression trained on the same true condition;
2. scores two references made of real training clips: same subject and condition, and same subject only;
3. makes the condition correct with probability a and wrong (uniformly) otherwise, to show how the generated
   motion follows the accuracy of whatever decodes the condition; the EEG belief is one point on that curve;
4. saves the clips of four test windows for the report's figure.

    uv run python -m motion_generation.oracle      # writes runs/oracle/results.json and clips.npz
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .belief_diffusion import EEG_DIM, BeliefGenerator, encode_belief, subject_code
from .data import CLASS_NAMES, DEFAULT_PAIRS, TRAIN_LAST_REP, VAL_REP
from .experiment import batches, device_for, fit, load_pairs
from .metrics import evaluate_motion, fit_motion_classifier
from .models import MotionRegressor, motion_loss

DEFAULT_RUNS = [Path("runs/motion-belief-label"), Path("runs/motion-belief-label-seed1"),
                Path("runs/motion-belief-label-seed2")]
DEFAULT_OUT = Path("runs/oracle")
ACCURACIES = (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)
FIGURE_WINDOWS = (2171, 2591, 2227, 2624)  # the test window of median amplitude in each condition


def train_regression(pairs, subjects, device, seed, epochs=100, batch_size=32, lr=3e-4):
    """The deterministic baseline, given the same true condition and subject as the diffusion model."""
    torch.manual_seed(seed)
    condition = torch.cat([encode_belief(np.eye(EEG_DIM)[pairs["label"]]), subject_code(pairs["subject"], subjects)], dim=1)
    motion = torch.from_numpy(pairs["y"]).float()
    train, val = (torch.from_numpy(mask) for mask in (pairs["rep"] <= TRAIN_LAST_REP, pairs["rep"] == VAL_REP))
    model = MotionRegressor(condition.shape[1]).to(device)
    fit(model, "Regression (true condition)", batches(condition[train], motion[train], batch_size, True),
        batches(condition[val], motion[val], batch_size), lambda m, c, clip, _rng: motion_loss(m(c), clip),
        epochs, lr, device)
    model.eval()
    with torch.no_grad():
        return model(condition.to(device)).cpu().numpy()


def real_clip_reference(pairs, windows, rng, same_condition, draws=10):
    """(windows, draws, frames, features): real training clips of the window's subject (and condition)."""
    train = pairs["rep"] <= TRAIN_LAST_REP
    out = np.zeros((len(windows), draws, *pairs["y"].shape[1:]), dtype=np.float32)
    for i, w in enumerate(windows):
        pool = train & (pairs["subject"] == pairs["subject"][w])
        if same_condition:
            matched = pool & (pairs["label"] == pairs["label"][w])
            pool = matched if matched.any() else train & (pairs["label"] == pairs["label"][w])
        out[i] = pairs["y"][rng.choice(np.flatnonzero(pool), draws)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--runs", type=Path, nargs="+", default=DEFAULT_RUNS, help="label-conditioned run directories")
    parser.add_argument("--guidance", type=float, nargs="+", default=[0.0, 1.0, 1.5])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    pairs, device = load_pairs(args.pairs), device_for(args.device)
    windows = np.flatnonzero(pairs["rep"] > VAL_REP)
    labels = pairs["label"][windows]
    one_hot = np.eye(EEG_DIM, dtype=np.float32)[labels]
    train = pairs["rep"] <= TRAIN_LAST_REP
    classifier = fit_motion_classifier(pairs["y"][train], pairs["label"][train])
    metric_args = (pairs["y"][windows], labels, pairs["motion_mean"], pairs["motion_scale"], classifier)
    results = {"class_names": CLASS_NAMES, "windows": len(windows), "accuracies": ACCURACIES, "seeds": []}
    clips = {}
    for seed, run in enumerate(args.runs):
        generator = BeliefGenerator(run / "models.pt", pairs, device)
        if generator.condition != "label":
            parser.error(f"{run} was not trained with --condition label")
        subjects = torch.load(run / "models.pt", map_location="cpu", weights_only=True)["subjects"]
        started = time.time()
        regression = train_regression(pairs, subjects, device, seed)
        entry = {"run": str(run), "regression_train_seconds": time.time() - started,
                 "regression_true": evaluate_motion(regression[windows], *metric_args), "diffusion_true": {},
                 "diffusion_eeg": {}, "sweep": {}}
        started = time.time()
        for w in args.guidance:
            entry["diffusion_true"][str(w)] = evaluate_motion(generator.draw(windows, w, belief=one_hot, seed=seed), *metric_args)
        entry["diffusion_evaluation_seconds"] = (time.time() - started) / len(args.guidance)
        belief = generator.belief[windows]
        entry["eeg_label_accuracy"] = float(belief[np.arange(len(labels)), labels].mean())  # chance a sampled label is right
        for w in args.guidance[1:]:
            entry["diffusion_eeg"][str(w)] = evaluate_motion(generator.draw(windows, w, belief=belief, seed=seed), *metric_args)
        for accuracy in ACCURACIES:  # each draw's condition is right with this probability, else one of the other three
            noisy = accuracy * one_hot + (1 - accuracy) / (EEG_DIM - 1) * (1 - one_hot)
            entry["sweep"][str(accuracy)] = evaluate_motion(generator.draw(windows, 1.0, belief=noisy, seed=seed), *metric_args)
        rng = np.random.default_rng(seed)
        entry["real_same_condition"] = evaluate_motion(real_clip_reference(pairs, windows, rng, True), *metric_args)
        entry["real_any_condition"] = evaluate_motion(real_clip_reference(pairs, windows, rng, False), *metric_args)
        results["seeds"].append(entry)
        if seed == 0:
            chosen = np.array(FIGURE_WINDOWS)

            def physical(clip):
                return clip * pairs["motion_scale"] + pairs["motion_mean"]

            clips = {"windows": chosen, "label": pairs["label"][chosen], "subject": pairs["subject"][chosen],
                     "measured": physical(pairs["y"][chosen]), "regression": physical(regression[chosen]),
                     "diffusion": physical(generator.draw(chosen, 1.0, draws=4, seed=0,
                                                          belief=np.eye(EEG_DIM, dtype=np.float32)[pairs["label"][chosen]]))}
        print(f"{run}: done", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.out_dir / "clips.npz", **clips)
    print(f"Wrote {args.out_dir}/results.json and clips.npz")


if __name__ == "__main__":
    main()

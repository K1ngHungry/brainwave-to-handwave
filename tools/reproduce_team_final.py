"""Reproduce a pinned teammate branch without importing the working-tree models.

The upstream source remains unmodified. Outputs belong to a separate audit run.
This script deliberately uses the original four conditions and fixed settings.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

COMMIT = "4a807df5ba3a2675ef34c47fd38dfba96e212f51"
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/team-final-reproduction"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def bootstrap_ci(probability, label, trial, ec, *, samples=2000, seed=17):
    """Percentile intervals from whole cued blocks; overlapping windows stay together."""
    ids, inverse = np.unique(trial, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(ids))]
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(samples):
        rows = np.concatenate([members[k] for k in rng.integers(len(ids), size=len(ids))])
        results.append(list(ec.scores(probability[rows], label[rows], 4).values()))
    bounds = np.quantile(results, [0.025, 0.975], axis=0)
    return {name: [float(bounds[0, k]), float(bounds[1, k])]
            for k, name in enumerate(("conditions", "rest_vs_movement", "actions"))}


def describe(probability, pairs, ec, keep):
    from sklearn.metrics import confusion_matrix

    label = pairs["label"][keep]
    p = probability[keep]
    trial = ec.trial_ids(*(pairs[k] for k in ("subject", "rep", "label", "start_s")))[keep]
    return {
        "windows": int(keep.sum()), "trials": int(len(np.unique(trial))),
        "balanced_accuracy": ec.scores(p, label, 4),
        "trial_bootstrap_se": ec.block_bootstrap(p, label, trial, 4),
        "trial_bootstrap_ci95": bootstrap_ci(p, label, trial, ec),
        "confusion": confusion_matrix(label, p.argmax(1), labels=range(4)).tolist(),
        "by_subject": {
            str(s): ec.scores(p[pairs["subject"][keep] == s], label[pairs["subject"][keep] == s], 4)
            for s in np.unique(pairs["subject"][keep])
        },
    }


def baseline(args, pairs):
    from motion_generation import eeg_classifier as ec
    from motion_generation.band_power import condition_belief, load_band_power
    from motion_generation.metrics import _motion_features, fit_motion_classifier

    power = load_band_power(args.power, pairs)
    rep, label = pairs["rep"], pairs["label"]
    # Record all choices before opening the test metrics. No search is performed.
    locked = {
        "source_commit": COMMIT, "classes": ["rest", "open_close", "wrist_rotation", "finger_tapping"],
        "split": "CV reps 1-6, leave adjacent reps out; final fit reps 1-5, test reps 7-8, rep 6 gap",
        "regularization_C": ec.REGULARIZATION, "action_bands": ec.ACTION_BANDS,
        "drift_seeds": list(range(8)), "uncertainty": "whole-trial bootstrap; no independent-window CI",
        "reproduction_note": "This test set was previously inspected by the team; this is not a fresh holdout.",
    }
    write_json(args.out / "baseline_protocol.json", locked)
    results = {"protocol": locked, "chance": {"conditions": .25, "rest_vs_movement": .5, "actions": 1 / 3}}
    arrays = {}
    for split in ("cv", "test"):
        print(f"EEG two-stage {split}", flush=True)
        _, probability = ec.evaluate(power, pairs, split, 4)
        keep = np.isfinite(probability).all(axis=1)
        results[f"two_stage_{split}"] = describe(probability, pairs, ec, keep)
        arrays[f"two_stage_{split}"] = probability.astype(np.float32)
        print(results[f"two_stage_{split}"]["balanced_accuracy"], flush=True)
        control = []
        for seed in range(8):
            features = ec.drift_control(pairs["subject"], pairs["start_s"], seed)
            # No need to recompute the unused 500-draw SE for each random-walk control.
            p = np.full_like(probability, np.nan)
            for fit, apply in ec.splits(rep, split):
                assert not np.any(fit & apply)
                assert all(np.min(np.abs(rep[fit] - r)) > ec.GAP for r in np.unique(rep[apply]))
                p[apply] = ec.predict(features, pairs["subject"], label, fit, apply, [0])[apply]
            control.append(ec.scores(p[keep], label[keep], 4))
            arrays[f"drift_{split}_{seed}"] = p.astype(np.float32)
        results[f"drift_{split}"] = {
            "per_seed": control,
            "mean": {k: float(np.mean([c[k] for c in control])) for k in control[0]},
            "seed_se": {k: float(np.std([c[k] for c in control]) / np.sqrt(len(control))) for k in control[0]},
        }
        print("drift", results[f"drift_{split}"]["mean"], flush=True)
        write_json(args.out / "eeg_baseline.json", results)

    print("EEG belief, exact upstream cross-fitting", flush=True)
    belief = condition_belief(pairs, power)
    test, train = rep > 6, rep <= 5
    results["belief_test"] = describe(belief, pairs, ec, test)
    classifier = fit_motion_classifier(pairs["y"][train], label[train])
    motion = classifier.predict_proba(_motion_features(pairs["y"]))
    results["real_motion_test"] = describe(motion, pairs, ec, test)
    arrays.update(belief=belief, real_motion=motion, label=label, rep=rep,
                  subject=pairs["subject"], start_s=pairs["start_s"])
    results["upstream_report_reference"] = {
        "belief_test": {"conditions": .459, "rest_vs_movement": .794, "actions": .427},
        "two_stage_test": {"conditions": .467, "rest_vs_movement": .746, "actions": .454},
        "drift_test": {"conditions": .240, "rest_vs_movement": .497, "actions": .311},
    }
    write_json(args.out / "eeg_baseline.json", results)
    np.savez_compressed(args.out / "eeg_predictions.npz", **arrays)
    print("belief", results["belief_test"]["balanced_accuracy"], flush=True)
    print(f"Saved {args.out / 'eeg_baseline.json'}", flush=True)


def manifest(args, pairs):
    paths = [args.pairs, args.power, *sorted((ROOT / "data/processed/clean").glob("*.fif"))]
    write_json(args.out / "manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_commit": COMMIT,
        "source_directory": str(args.source), "python": sys.version, "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "numpy", "scipy", "scikit-learn", "mne")},
        "inputs_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        "source_sha256": {str(p.relative_to(args.source)): digest(p)
                           for p in sorted((args.source / "motion_generation").glob("*.py"))},
        "windows": len(pairs["label"]), "subjects": np.unique(pairs["subject"]).tolist(),
        "split_counts": {"train": int((pairs["rep"] <= 5).sum()), "val": int((pairs["rep"] == 6).sum()),
                         "test": int((pairs["rep"] > 6).sum())},
    })


def train(args, pairs):
    import torch
    from motion_generation import belief_diffusion as bd

    # Same 45,000-step training, EMA, batch size, loss, and validation selection as the pinned source.
    destination = args.out / f"retrained-label-seed{args.seed}"
    checkpoint = destination / "models.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite {checkpoint}")
    train_args = argparse.Namespace(
        band_power=args.power, condition="label", batch_size=32, regression_epochs=100,
        lr=3e-4, steps=45000, ema=.999, eeg_dropout=.1, velocity_weight=1., checkpoint=checkpoint,
    )
    torch.manual_seed(args.seed)
    started = time.monotonic()
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "protocol.json", {
        "source_commit": COMMIT, "origin": "independently retrained; not Jacob's original weights",
        "seed": args.seed, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(train_args).items()},
        "threads": torch.get_num_threads(), "device": torch.cuda.get_device_name(0),
    })
    bd.train(train_args, pairs, torch.device("cuda"))
    write_json(destination / "training_complete.json", {
        "elapsed_seconds": time.monotonic() - started, "checkpoint_sha256": digest(checkpoint),
        "source_commit": COMMIT, "seed": args.seed,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("baseline", "train"))
    parser.add_argument("--source", type=Path, default=RUN / "jacob-4a807df")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data/processed/motion_pairs_midway.npz")
    parser.add_argument("--power", type=Path, default=RUN / "artifacts/band_power_midway.npz")
    parser.add_argument("--out", type=Path, default=RUN / "artifacts")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.source = args.source.resolve()
    revision = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(args.source), "status", "--porcelain"], text=True).strip()
    if revision != COMMIT or dirty:
        raise ValueError("Expected the clean, pinned upstream worktree")
    sys.path.insert(0, str(args.source))
    import motion_generation
    import torch
    from motion_generation.experiment import load_pairs

    if Path(motion_generation.__file__).resolve().parent.parent != args.source:
        raise ImportError("The isolated upstream package was not imported")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(args.pairs)
    if args.command == "baseline":
        manifest(args, pairs)
        baseline(args, pairs)
    else:
        train(args, pairs)


if __name__ == "__main__":
    main()

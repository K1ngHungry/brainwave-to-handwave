"""Quality audit for independently reproduced, pinned Jacob label-diffusion models."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from reproduce_team_final import COMMIT, ROOT, RUN, digest, write_json


def protocol():
    return {
        "source_commit": COMMIT, "training_seeds": [0, 1, 2],
        "origin": "independent retraining of the upstream implementation, not original teammate checkpoints",
        "train_reps": [1, 2, 3, 4, 5], "validation_reps": [6], "test_reps": [7, 8],
        "optimizer_steps": 45000, "regression_epochs": 100,
        "ddim_steps": 50, "draws": 10, "batch_size": 1024,
        "guidance": 1.0, "temperature": 1.0,
        "controls": ["true_label_and_subject", "eeg_belief_and_subject", "subject_only"],
        "references": ["real_train_same_subject_class", "real_train_same_subject"],
        "sample_seed": "same as training seed; real references use seed 0",
        "selection": "upstream best validation denoising loss; no quality-metric or test tuning",
        "quality_gate": {
            "oracle_movement_macro_min": .95, "oracle_four_class_macro_min": .90,
            "all_fingertip_amplitude_ratios": [.5, 2.], "all_palm_amplitude_ratios": [.5, 2.],
            "all_fingertip_diversity_ratios": [.5, 2.],
            "mean_movement_fingertip_frequency_mae_max_hz": 2.,
            "mean_movement_palm_frequency_mae_max_hz": 2.,
        },
        "limitations": [
            "These heuristic gates assess distributional motion properties, not complete anatomical realism.",
            "Frequency resolution is 1 Hz for these one-second clips.",
            "Subjects occur in both training and evaluation; this does not test unseen people.",
            "This test set was previously inspected by the team; it is not a fresh holdout.",
            "Oracle input includes the true task and subject; its score is not EEG decoding accuracy.",
            "No guidance or training hyperparameters will be chosen from this audit's test results.",
        ],
    }


def lock(out):
    path = out / "generator_protocol.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["protocol"] != protocol():
            raise ValueError("The existing locked generator protocol differs")
    else:
        write_json(path, {"locked_utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol()})
    return digest(path)


def quality(clips, scores, real, labels, classes):
    diversity = {}
    for label, name in enumerate(classes):
        use = labels == label
        real_var = float(real[use, :, :15].var(axis=0).mean())
        fake_var = float(clips[use, :, :, :15].reshape(-1, 30, 15).var(axis=0).mean())
        diversity[name] = fake_var / max(real_var, 1e-12)
    fingertip = {name: row["joints_m"]["amplitude_ratio"] for name, row in scores["by_class"].items()}
    palm = {name: row["palm_orientation_rad"]["amplitude_ratio"] for name, row in scores["by_class"].items()}
    freq = float(np.mean([scores["by_class"][name]["joints_m"]["dominant_frequency_mae_hz"] for name in classes[1:]]))
    palm_freq = float(np.mean([scores["by_class"][name]["palm_orientation_rad"]["dominant_frequency_mae_hz"] for name in classes[1:]]))
    checks = {
        "movement_class": scores["movement_macro_accuracy"] >= .95,
        "four_classes": scores["task_macro_accuracy"] >= .90,
        "fingertip_amplitudes": all(v is not None and .5 <= v <= 2 for v in fingertip.values()),
        "palm_amplitudes": all(v is not None and .5 <= v <= 2 for v in palm.values()),
        "diversity": all(.5 <= v <= 2 for v in diversity.values()),
        "fingertip_frequency": freq < 2., "palm_frequency": palm_freq < 2.,
    }
    return {
        "fingertip_amplitude_ratios": fingertip, "palm_amplitude_ratios": palm,
        "fingertip_diversity_ratios": diversity, "movement_frequency_mae_hz": freq,
        "palm_frequency_mae_hz": palm_freq, "checks": checks,
        "extended_pass": all(checks.values()),
    }


def generate(args, pairs):
    import torch
    from motion_generation.belief_diffusion import BeliefGenerator
    from motion_generation.data import CLASS_NAMES
    from motion_generation.metrics import evaluate_motion, fit_motion_classifier
    from motion_generation.oracle import real_clip_reference

    protocol_hash = lock(args.out)
    windows = np.flatnonzero(pairs["rep"] == 6 if args.split == "val" else pairs["rep"] > 6)
    labels = pairs["label"][windows]
    true_belief = np.eye(4, dtype=np.float32)[labels]
    train = pairs["rep"] <= 5
    classifier = fit_motion_classifier(pairs["y"][train], pairs["label"][train])
    metric_args = pairs["y"][windows], labels, pairs["motion_mean"], pairs["motion_scale"], classifier
    destination = args.out / f"generator_{args.split}"
    destination.mkdir(parents=True, exist_ok=True)

    def store(name, draw, metadata):
        path = destination / f"{name}.json"
        identity = {"protocol_sha256": protocol_hash, "split": args.split, **metadata}
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing["identity"] != identity or not (destination / f"{name}.npz").is_file():
                raise ValueError(f"Incompatible or incomplete result: {path}")
            print(f"Already audited: {name}", flush=True)
            return
        print(f"Generating {args.split}: {name}", flush=True)
        clips = draw()
        if clips.shape != (len(windows), 10, 30, 19) or not np.isfinite(clips).all():
            raise ValueError("Unexpected generated clips")
        scores = evaluate_motion(clips, *metric_args)
        extended = quality(clips, scores, pairs["y"][windows], labels, CLASS_NAMES)
        physical = clips * pairs["motion_scale"] + pairs["motion_mean"]
        extended["mean_raw_quaternion_norm_error"] = float(np.abs(np.linalg.norm(physical[..., 15:], axis=-1) - 1).mean())
        with (destination / f"{name}.npz").open("wb") as stream:
            np.savez_compressed(stream, clips=clips, windows=windows, labels=labels,
                                subject=pairs["subject"][windows], rep=pairs["rep"][windows],
                                motion_mean=pairs["motion_mean"], motion_scale=pairs["motion_scale"])
        write_json(path, {"identity": identity, "scores": scores, "quality": extended})
        print(f"{name}: movement={scores['movement_macro_accuracy']:.4f}, "
              f"4class={scores['task_macro_accuracy']:.4f}, freq={extended['movement_frequency_mae_hz']:.3f}Hz, "
              f"gate={extended['extended_pass']}", flush=True)

    for same_class in (True, False):
        name = "real_train_same_subject_class" if same_class else "real_train_same_subject"
        store(name, lambda match=same_class: real_clip_reference(
            pairs, windows, np.random.default_rng(0), match, draws=10), {"kind": "real_training_clip_reference"})
    for seed in args.seeds:
        checkpoint = args.out / f"retrained-label-seed{seed}/models.pt"
        model = BeliefGenerator(checkpoint, pairs, torch.device("cuda"))
        if model.condition != "label":
            raise ValueError("Expected a label-trained checkpoint")
        # Audit the intended no-EEG control: changing beliefs must not change w=0 draws.
        first = windows[:2]
        a = model.draw(first, 0., draws=2, steps=4, seed=seed, belief=np.eye(4)[[0, 1]])
        b = model.draw(first, 0., draws=2, steps=4, seed=seed, belief=np.eye(4)[[2, 3]])
        if not np.array_equal(a, b):
            raise AssertionError("The subject-only control unexpectedly depends on EEG")
        for name, guidance, belief in (
            ("true_label_and_subject", 1., true_belief),
            ("eeg_belief_and_subject", 1., model.belief[windows]),
            ("subject_only", 0., true_belief),
        ):
            store(f"seed{seed}_{name}", lambda g=guidance, p=belief: model.draw(
                windows, g, draws=10, steps=50, seed=seed, belief=p, batch_size=1024), {
                    "kind": name, "training_seed": seed, "sample_seed": seed,
                    "checkpoint_sha256": digest(checkpoint),
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("lock", "generate"))
    parser.add_argument("--source", type=Path, default=RUN / "jacob-4a807df")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data/processed/motion_pairs_midway.npz")
    parser.add_argument("--out", type=Path, default=RUN / "artifacts")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--references-only", action="store_true", help="audit real-train references while models train")
    args = parser.parse_args()
    if args.references_only:
        args.seeds = []
    if args.command == "lock":
        print("Locked generator protocol", lock(args.out))
        return
    args.source = args.source.resolve()
    revision = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(args.source), "status", "--porcelain"], text=True).strip()
    if revision != COMMIT or dirty:
        raise ValueError("Expected a clean pinned upstream worktree")
    sys.path.insert(0, str(args.source))
    import torch
    from motion_generation.experiment import load_pairs

    torch.set_num_threads(4)
    generate(args, load_pairs(args.pairs))


if __name__ == "__main__":
    main()

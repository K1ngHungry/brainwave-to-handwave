"""Build a local results page: real test windows beside motion generated under each diffusion condition.

Reads <run-dir>/{eeg,none,label}/models.pt and metrics.json (from `experiment evaluate`) and writes one
self-contained HTML file with three views (EEG, unconditioned, true label) over the same test windows:

    uv run python -m motion_generation.gallery
    open runs/diffusion/gallery.html
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from .animate import fingertips
from .compare import DEFAULT_COMPARE_DIR
from .data import CLASS_NAMES, DEFAULT_PAIRS, JOINT_VALUES, TRAIN_LAST_REP, VAL_REP
from .experiment import (
    checkpoint_condition, device_for, diffusion_condition, encode, load_models, load_pairs, positive_int,
    sample_diffusion,
)
from .metrics import _motion_features, fit_motion_classifier

TEMPLATE = Path(__file__).with_name("gallery.html")
# Each condition at the guidance it is meant to be used with. "none" gives the same output at every weight.
CONDITIONS = {"eeg": 1.0, "none": 0.0, "label": 1.0}


def summary(scores, guidance):
    s = scores["diffusion"][str(float(guidance))]
    moves = [name for name in CLASS_NAMES if name != "rest"]
    return {
        "task": s["task_accuracy"], "movement": s["movement_macro_accuracy"],
        "rest_vs_move": s["rest_vs_movement_accuracy"], "real_task": s["real_task_accuracy"],
        "per_class": {name: s["by_class"][name]["task_accuracy"] for name in CLASS_NAMES},
        "real_per_class": {name: s["by_class"][name]["real_task_accuracy"] for name in CLASS_NAMES},
        "finger_amp": float(np.mean([s["by_class"][name]["joints_m"]["amplitude_ratio"] for name in moves])),
        "windows": scores["test_windows"], "draws": scores["diffusion_samples_per_window"],
        "steps": scores["ddim_steps"],
    }


def build(args):
    device = device_for(args.device)
    pairs = load_pairs(args.pairs)
    test = pairs["rep"] > VAL_REP
    train = pairs["rep"] <= TRAIN_LAST_REP
    rng = np.random.default_rng(args.seed)
    windows = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(test & (pairs["label"] == label)), args.per_class, replace=False)
        for label in range(len(CLASS_NAMES))
    ]))
    classifier = fit_motion_classifier(pairs["y"][train], pairs["label"][train])

    def pack(clips):
        """Standardized (n, 30, 19) clips -> fingertip paths in cm, classifier label, fingertip motion in cm."""
        predicted = classifier.predict(_motion_features(clips))
        physical = clips * pairs["motion_scale"] + pairs["motion_mean"]
        motion = physical[..., :JOINT_VALUES].std(axis=1).mean(axis=1) * 100
        return [{"p": np.round(fingertips(clip), 2).ravel().tolist(), "pred": int(label), "amp": round(float(a), 2)}
                for clip, label, a in zip(physical, predicted, motion)]

    data = {
        "classes": list(CLASS_NAMES), "fps": 30, "draws": args.draws, "steps": args.steps,
        "windows": [{"id": int(i), "label": int(pairs["label"][i]), "subject": int(pairs["subject"][i]),
                     "rep": int(pairs["rep"][i]), "start_s": round(float(pairs["start_s"][i]), 1)} for i in windows],
        "real": pack(pairs["y"][windows]),
        "test_mix": np.bincount(pairs["label"][test], minlength=len(CLASS_NAMES)).tolist(),
        "conditions": {},
    }
    x = torch.from_numpy(pairs["x"][windows]).float()
    sampling = Namespace(seed=args.seed, samples=args.draws, steps=args.steps, batch_size=512)
    for condition, guidance in CONDITIONS.items():
        checkpoint = args.run_dir / condition / "models.pt"
        metrics = args.run_dir / condition / "metrics.json"
        if checkpoint_condition(checkpoint) != condition:
            raise ValueError(f"{checkpoint} was not trained with --condition {condition}")
        encoder, _, denoiser = load_models(checkpoint, pairs, device)
        inputs = diffusion_condition(condition, encode(encoder, x, 256, device), pairs["label"][windows], denoiser)
        clips = sample_diffusion(denoiser, inputs, guidance, sampling, device)
        packed = pack(clips.reshape(-1, *clips.shape[2:]))
        data["conditions"][condition] = {
            "guidance": guidance,
            "summary": summary(json.loads(metrics.read_text(encoding="utf-8")), guidance),
            "draws": [packed[i * args.draws:(i + 1) * args.draws] for i in range(len(windows))],
        }
        print(f"{condition}: {len(windows)} windows x {args.draws} draws", flush=True)

    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8").replace("/*GALLERY_DATA*/", payload, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"Saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_COMPARE_DIR)
    parser.add_argument("--out", type=Path, help="Defaults to <run-dir>/gallery.html")
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--per-class", type=positive_int, default=12, help="Test windows per class")
    parser.add_argument("--draws", type=positive_int, default=3, help="Generated clips per window and condition")
    parser.add_argument("--steps", type=positive_int, default=50, help="DDIM denoising steps")
    parser.add_argument("--seed", type=int, default=0, help="Window choice and sampling seed")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.out = args.out or args.run_dir / "gallery.html"
    torch.manual_seed(args.seed)
    try:
        build(args)
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

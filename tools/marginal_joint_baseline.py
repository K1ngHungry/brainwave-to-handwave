"""Evaluate the unchanged starting model with exactly the follow-up sampling seeds."""

import json

import numpy as np
import torch

from marginal_joint_experiment import BASE, OUT, make_encoder
from strong_joint_common import load_upstream, prepare_development, write_json
from strong_joint_experiment import draw, motion_metrics
from reproduce_team_final import digest


def main():
    load_upstream()
    from motion_generation.band_power import load_band_power
    from motion_generation.experiment import load_pairs
    from motion_generation.metrics import fit_motion_classifier, _motion_features
    from motion_generation.models import MotionDenoiser, MotionDiffusion
    torch.set_num_threads(4)
    pairs_path, power_path = prepare_development()
    pairs = load_pairs(pairs_path)
    power = load_band_power(power_path, pairs)
    val, fit = pairs["rep"] == 6, pairs["rep"] <= 4
    saved = torch.load(BASE, map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    encoder = make_encoder(saved, device).eval()
    subjects = torch.as_tensor(pairs["subject"][val], device=device)
    with torch.no_grad():
        logits = encoder(torch.as_tensor(power[val], device=device), subjects)
        probability = logits.softmax(1).cpu().numpy()
        action_probability = logits[:, 1:].softmax(1).cpu().numpy()
    scorer = fit_motion_classifier(pairs["y"][fit], pairs["label"][fit])
    generator = MotionDenoiser(4 + len(saved["subjects"])).to(device).eval()
    generator.load_state_dict(saved["diffusion"])
    known = saved["subjects"].to(device)
    schedule = MotionDiffusion().to(device)
    folder = OUT / "paired_baseline"
    folder.mkdir(exist_ok=True)
    for seed in range(3):
        target = folder / f"seed-{seed}.json"
        if target.exists():
            metadata = json.loads(target.read_text(encoding="utf-8"))
            if metadata["base_sha256"] != digest(BASE):
                raise ValueError("Baseline model changed")
            continue
        clips = draw(generator, schedule, probability, subjects, known, draws=10, seed=seed + 3000)
        result = motion_metrics(clips, pairs, val, scorer)
        predicted = scorer.predict(_motion_features(clips).reshape(-1, 57)).reshape(len(probability), 10)
        np.savez_compressed(folder / f"seed-{seed}.npz", probability=probability, action_probability=action_probability,
                            clips=clips, generated_labels=predicted, label=pairs["label"][val], subject=pairs["subject"][val])
        write_json(target, {"base_sha256": digest(BASE), "seed": seed, "result": result})
    # Score existing outputs without resampling or retraining.
    for seed_folder in sorted(OUT.glob("seed-*")):
        for mode in ("H0", "H1", "H2", "H3"):
            path = seed_folder / mode / "motion_predictions.npz"
            if not path.exists():
                continue
            with np.load(path) as data:
                predicted = scorer.predict(_motion_features(data["eeg"]).reshape(-1, 57)).reshape(len(probability), 10)
            np.savez_compressed(seed_folder / mode / "motion_classifier_predictions.npz", generated_labels=predicted,
                                label=pairs["label"][val], subject=pairs["subject"][val])
    print("Paired unchanged-baseline predictions and motion-classifier scores saved", flush=True)


if __name__ == "__main__":
    main()

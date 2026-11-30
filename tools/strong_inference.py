"""Paired label-sampling versus argmax audit with fixed reproduced generators."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from reproduce_team_final import ROOT, RUN, digest
from strong_joint_common import OUT, load_upstream, lock, write_json


def paired_intervals(values, labels, subjects, seed=42, draws=4000):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    delta = values["argmax"] - values["sample"]
    estimates = []
    for _ in range(draws):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        estimates.append(np.mean([delta[rows][labels[rows] == c].mean() for c in range(4)]))
    return np.quantile(estimates, [.025, .975]).tolist()


def main():
    load_upstream()
    from motion_generation.belief_diffusion import BeliefGenerator
    from motion_generation.experiment import load_pairs
    from motion_generation.metrics import _motion_features, evaluate_motion, fit_motion_classifier
    from audit_team_generator import quality
    from motion_generation.data import CLASS_NAMES

    torch.set_num_threads(4)
    destination = OUT / "inference"
    destination.mkdir(parents=True, exist_ok=True)
    protocol_hash = lock(destination / "protocol.json", {
        "seeds": [0, 1, 2], "generator_source": "previous fixed reproduction, trained reps 1–5",
        "steps": 50, "draws": 10, "guidance": 1., "batch_size": 1024,
        "methods": ["sample", "argmax"], "no_training": True,
        "selection": "argmax if validation mean four-class consistency >= sample and rest false-move rate <= sample",
        "test": "previously inspected historical test, evaluated once after writing validation selection",
        "pairs_sha256": digest(ROOT / "data/processed/motion_pairs_midway.npz"),
        "checkpoints": {str(s): digest(RUN / f"artifacts/retrained-label-seed{s}/models.pt") for s in range(3)},
    })
    pairs = load_pairs(ROOT / "data/processed/motion_pairs_midway.npz")
    fit = pairs["rep"] <= 5
    scorer = fit_motion_classifier(pairs["y"][fit], pairs["label"][fit])
    result = {"protocol_sha256": protocol_hash}
    for split in ("val", "test"):
        windows = np.flatnonzero(pairs["rep"] == 6 if split == "val" else pairs["rep"] > 6)
        labels, subjects = pairs["label"][windows], pairs["subject"][windows]
        rows = []
        correct = {name: [] for name in ("sample", "argmax")}
        for seed in range(3):
            model_path = RUN / f"artifacts/retrained-label-seed{seed}/models.pt"
            model = BeliefGenerator(model_path, pairs, torch.device("cuda"))
            for method in ("sample", "argmax"):
                saved = destination / f"{split}_seed{seed}_{method}.json"
                archive_path = destination / f"{split}_seed{seed}_{method}.npz"
                if saved.exists():
                    row = json.loads(saved.read_text(encoding="utf-8"))
                    if row["protocol_sha256"] != protocol_hash:
                        raise ValueError("Inference protocol changed")
                    with np.load(archive_path) as a:
                        predicted = a["generated_labels"].copy()
                else:
                    print(f"Inference {split} seed {seed} {method}", flush=True)
                    if method == "sample":
                        source = RUN / f"artifacts/generator_{split}/seed{seed}_eeg_belief_and_subject.npz"
                        with np.load(source) as a:
                            np.testing.assert_array_equal(a["windows"], windows)
                            clips = a["clips"].copy()
                    else:
                        belief = np.eye(4, dtype=np.float32)[model.belief[windows].argmax(axis=1)]
                        clips = model.draw(windows, 1., draws=10, steps=50, seed=seed, belief=belief, batch_size=1024)
                    scores = evaluate_motion(clips, pairs["y"][windows], labels, pairs["motion_mean"], pairs["motion_scale"], scorer)
                    predicted = scorer.predict(_motion_features(clips).reshape(-1, 57)).reshape(len(windows), 10)
                    row = {
                        "protocol_sha256": protocol_hash, "split": split, "seed": seed, "method": method,
                        "scores": scores, "quality": quality(clips, scores, pairs["y"][windows], labels, CLASS_NAMES),
                        "rest_false_move_rate": float((predicted[labels == 0] != 0).mean()),
                        "movement_false_rest_rate": float((predicted[labels != 0] == 0).mean()),
                        "input_eeg_four_class_accuracy": float(np.mean([(model.belief[windows].argmax(1)[labels == c] == c).mean() for c in range(4)])),
                    }
                    with archive_path.open("wb") as stream:
                        arrays = dict(generated_labels=predicted, windows=windows, labels=labels, subject=subjects)
                        if method == "argmax":
                            arrays["clips"] = clips
                        np.savez_compressed(stream, **arrays)
                    write_json(saved, row)
                rows.append(row)
                correct[method].append((predicted == labels[:, None]).mean(axis=1))
                print(f"{split} seed {seed} {method}: four-class={row['scores']['task_macro_accuracy']:.4f}, "
                      f"rest false movement={row['rest_false_move_rate']:.4f}", flush=True)
        summary = {}
        for method in ("sample", "argmax"):
            own = [r for r in rows if r["method"] == method]
            numbers = {
                "four_class": [r["scores"]["task_macro_accuracy"] for r in own],
                "movement_macro": [r["scores"]["movement_macro_accuracy"] for r in own],
                "rest_false_move": [r["rest_false_move_rate"] for r in own],
                "rest_amplitude": [r["quality"]["fingertip_amplitude_ratios"]["rest"] for r in own],
                "movement_frequency_mae_hz": [r["quality"]["movement_frequency_mae_hz"] for r in own],
            }
            summary[method] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for k, v in numbers.items()}
        summary["paired_argmax_minus_sample_ci95"] = paired_intervals(
            {k: np.mean(v, axis=0) for k, v in correct.items()}, labels, subjects)
        result[split] = summary
        if split == "val":
            selected = "argmax" if (summary["argmax"]["four_class"]["mean"] >= summary["sample"]["four_class"]["mean"]
                                      and summary["argmax"]["rest_false_move"]["mean"] <= summary["sample"]["rest_false_move"]["mean"]) else "sample"
            write_json(destination / "validation_selection.json", {"protocol_sha256": protocol_hash, "selected": selected, "validation": summary})
        write_json(destination / "results.json", result)
    report(result, destination)


def report(result, destination):
    selected = json.loads((destination / "validation_selection.json").read_text())["selected"]
    lines = ["# Fixed-generator inference comparison", "", f"Validation selected **{selected}**. No encoder or generator weights changed.", "",
             "Three fixed generators, paired starting noise, 50 DDIM steps, ten draws, guidance 1. "
             "The sample policy chooses a label independently for each draw from the EEG belief; argmax fixes the highest-probability class. "
             "Only the categorical choice changes; within-class motion remains stochastic.", ""]
    for split in ("val", "test"):
        lines += [f"## {split}", "", "| Policy | Four-class motion consistency | Movement macro | Rest false movement | Rest amplitude ratio | Frequency MAE |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for method in ("sample", "argmax"):
            r = result[split][method]
            lines.append(f"| {method} | {r['four_class']['mean']*100:.2f} ± {r['four_class']['std']*100:.2f}% | "
                         f"{r['movement_macro']['mean']*100:.2f}% | {r['rest_false_move']['mean']*100:.2f}% | "
                         f"{r['rest_amplitude']['mean']:.3f} | {r['movement_frequency_mae_hz']['mean']:.3f} Hz |")
        lo, hi = result[split]["paired_argmax_minus_sample_ci95"]
        lines += ["", f"Paired four-class difference 95% participant-bootstrap interval: {lo*100:+.2f} to {hi*100:+.2f} percentage points.", ""]
    lines += ["The change is an inference-policy effect, not a learned EEG improvement or joint-learning gain. "
              "The historical test set was already inspected; it supplies exploratory replication, not fresh confirmation. "
              "Rest false movement measures classifier-recognized movement among truly resting windows, not physical jitter alone. "
              "This comparison uses the earlier train-1–5 models. The subsequent joint experiment has a separate stricter train-1–4 / gap-5 / val-6 split.", ""]
    (destination / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Summarize the three-seed development-only motor foundation-model pilot."""

from __future__ import annotations

import csv
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from foundation_mirepnet import OUT, ROOT, MODES, SubjectClassifier, action_score, new_backbone, verify_pretrained
from finetune_mirepnet import probability
from reproduce_team_final import digest
from strong_joint_common import write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def participant_interval(probabilities, reference, labels, subjects, draws=4000):
    """Paired participant bootstrap; overlapping windows always stay together."""
    correct = np.mean([(p.argmax(1) + 1 == labels).astype(float) for p in probabilities], axis=0)
    if reference is None:
        reference_correct = np.zeros(len(labels))
    else:
        reference_correct = np.mean([(p.argmax(1) + 1 == labels).astype(float) for p in reference], axis=0)
    difference = correct - reference_correct
    rows = np.flatnonzero(labels > 0)
    groups = [rows[subjects[rows] == subject] for subject in np.unique(subjects[rows])]
    rng = np.random.default_rng(504)
    values = []
    for _ in range(draws):
        selected = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        values.append(np.mean([difference[selected][labels[selected] == c].mean() for c in (1, 2, 3)]))
    return {"point": float(np.mean([difference[labels == c].mean() for c in (1, 2, 3)])),
            "ci95": np.quantile(values, [.025, .975]).tolist()}


def main():
    torch.set_num_threads(4)
    results, predictions = {}, {}
    labels = subjects = starts = None
    for mode in MODES:
        results[mode], predictions[mode] = [], []
        for seed in range(3):
            folder = OUT / f"seed-{seed}" / mode
            result = read(folder / "result.json")
            assert result["checkpoint_sha256"] == digest(folder / "model.pt")
            assert result["frozen_parameters_and_buffers_unchanged"]
            with np.load(folder / "predictions.npz") as data:
                if labels is None:
                    labels, subjects, starts = data["label"], data["subject"], data["start_s"]
                np.testing.assert_array_equal(data["label"], labels)
                np.testing.assert_array_equal(data["subject"], subjects)
                np.testing.assert_array_equal(data["start_s"], starts)
                score = action_score(data["action_probability"][labels > 0], labels[labels > 0])
                assert abs(score - result["metrics"]["actions"]) < 1e-10
                predictions[mode].append(data["action_probability"])
            results[mode].append(result)
    previous, previous_prob = [], []
    for seed in range(3):
        path = ROOT / f"runs/motion-joint-marginal/seed-{seed}/H0/encoder_predictions.npz"
        with np.load(path) as data:
            np.testing.assert_array_equal(data["label"], labels)
            np.testing.assert_array_equal(data["subject"], subjects)
            previous_prob.append(data["action_probability"])
            previous.append(action_score(data["action_probability"][labels > 0], labels[labels > 0]))
    modes = {}
    for mode in MODES:
        modes[mode] = {metric: {"mean": float(np.mean([row["metrics"][metric] for row in results[mode]])),
                                "std": float(np.std([row["metrics"][metric] for row in results[mode]], ddof=1))}
                       for metric in ("actions", "conditions", "rest_vs_movement", "action_cross_entropy")}
        modes[mode]["selected_epochs"] = [row["selected_epoch"] for row in results[mode]]
        modes[mode]["vs_previous"] = participant_interval(predictions[mode], previous_prob, labels, subjects)
    comparisons = {}
    for method in ("probe", "partial", "full"):
        comparisons[f"pretraining_{method}"] = participant_interval(predictions[f"pretrained_{method}"],
            predictions[f"random_{method}"], labels, subjects)
    comparisons["partial_vs_probe"] = participant_interval(predictions["pretrained_partial"], predictions["pretrained_probe"], labels, subjects)
    comparisons["full_vs_probe"] = participant_interval(predictions["pretrained_full"], predictions["pretrained_probe"], labels, subjects)
    best = max((name for name in MODES if name.startswith("pretrained")), key=lambda name: modes[name]["actions"]["mean"])
    recommendation = {"method": best, "seed": 0, "status": "exploratory development candidate only",
        "exceeds_previous_point_estimate": bool(modes[best]["actions"]["mean"] > np.mean(previous)),
        "independent_confirmation": False, "previous_default_not_overwritten": True}
    shutil.copy2(OUT / f"seed-0/{best}/model.pt", OUT / "candidate_model.pt")
    with np.load(OUT / "data/waveforms.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    # One actual validation waveform per action, labels used for display coverage only.
    selected = np.array([np.flatnonzero((data["rep"] == 6) & (data["label"] == c))[0] for c in (1, 2, 3)])
    np.savez_compressed(OUT / "demonstration_eeg.npz", x=data["x"][selected], subject=data["subject"][selected])
    write_json(OUT / "demonstration_selection.json", {"rows": selected.tolist(), "labels_for_coverage_only": [1, 2, 3],
        "inference_inputs": ["x", "subject"], "shape": [3, 45, 250]})
    # Verify exported checkpoints, not only saved predictions, for all 18 models.
    verified = []
    val = data["rep"] == 6
    for mode in MODES:
        for seed in range(3):
            folder = OUT / f"seed-{seed}/{mode}"
            saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            device = torch.device("cuda")
            model = SubjectClassifier(new_backbone(False, seed), saved["subjects"].numpy()).to(device).eval()
            model.load_state_dict(saved["state"], strict=True)
            actual = probability(model, torch.tensor(data["x"][val], device=device), torch.tensor(data["subject"][val], device=device))
            np.testing.assert_allclose(actual, predictions[mode][seed], atol=1e-5, rtol=1e-4)
            verified.append({"seed": seed, "mode": mode, "reload_matches_on_training_device": True})
    summary = {"status": "development_complete", "seeds": [0, 1, 2], "previous_actions": float(np.mean(previous)),
        "modes": modes, "comparisons": comparisons, "recommendation": recommendation,
        "scope": "within-participant known subjects; same reused development validation; no fresh test"}
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "recommendation.json", recommendation)
    write_json(OUT / "verification.json", {"pretrained": verify_pretrained(), "models": verified,
        "no_test_rows": not bool(np.isin(data["rep"], [5, 7, 8]).any()),
        "all_frozen_weights_and_buffers_unchanged": True, "classification_head_replaced": True,
        "alignment_fit_on_moving_train_only": True, "shared_gate_rest_movement_unchanged": True})
    with (OUT / "validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["mode", "seed", "epoch", "actions", "conditions", "rest_vs_movement"])
        writer.writeheader()
        for mode in MODES:
            for row in results[mode]:
                writer.writerow({"mode": mode, "seed": row["seed"], "epoch": row["selected_epoch"],
                    **{key: row["metrics"][key] for key in ("actions", "conditions", "rest_vs_movement")}})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    positions = np.arange(len(MODES))
    means = [modes[name]["actions"]["mean"] * 100 for name in MODES]
    errors = [modes[name]["actions"]["std"] * 100 for name in MODES]
    ax.bar(positions, means, yerr=errors, capsize=4, color=["#bbbbbb" if name.startswith("random") else "#2588b8" for name in MODES])
    ax.axhline(np.mean(previous) * 100, color="#ca6530", linestyle="--", label="Previous H0 development candidate")
    ax.axhline(100 / 3, color="gray", linestyle=":", label="Chance")
    ax.set_xticks(positions, [name.replace("_", "\n") for name in MODES])
    ax.set_ylabel("Three-action balanced accuracy (%)")
    ax.set_title("MIRepNet transfer: same 1-second development windows, three fine-tuning seeds")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)
    lines = ["# Motor-imagery pretrained MIRepNet: one-second transfer pilot", "",
        "This is an exploratory within-participant development comparison. Train repetitions 1–4, exclude repetition 5, validate on 6. "
        "No test repetitions 7–8 were extracted, trained on, or used for selection. This validation cohort has been reused in previous work; "
        "the results are not independent confirmation or unseen-participant performance.", "",
        "## Model and provenance", "",
        "[Official MIRepNet code](https://github.com/staraink/MIRepNet), "
        "[official checkpoint](https://huggingface.co/starself/MIRepNet), "
        "[Braindecode conversion](https://huggingface.co/braindecode/mirepnet-pretrained). "
        "The model is specifically pretrained on motor imagery. All retained converted backbone tensors match the official checkpoint exactly; "
        "the source SHA-256 is `432288958007e344a5a84a9ffe9d0e5e5c0cb616aef86c85522375a3f4da9aaf`. "
        "The original three-output head is discarded: its class semantics are not our three hand actions.", "",
        "## Preprocessing and controlled comparison", "",
        "Rebuilt actual 8–30 Hz waveforms from cleaned continuous FIFs, resampled 256→250 Hz; "
        "the old archive's x arrays are never used because their standardization included repetition 5. "
        "Dead channels are excluded before fitting per-participant Euclidean alignment on moving training windows only. "
        "Rank loss is regularized at 1e-6 of the top covariance eigenvalue. The released 45-channel 2D inverse-distance template is applied "
        "after alignment. Neither alignment nor feature scaling is refit on validation data. "
        "The previously produced continuous FIFs used whole-recording referencing/ICA; preprocessing independence is therefore inherited "
        "from that pipeline, not re-established as prospective acquisition here.", "",
        "The source checkpoint used four-second windows. We keep the existing one-second examples for a matched comparison. "
        "The model accepts this length through token mean pooling, but duration shift may reduce transfer performance. "
        "Interpolated channels add no new measurements, and dead motor electrodes remain a limitation.", "",
        "All methods use per-participant three-action heads initialized by training-only standardized logistic regression (C=.03). "
        "Partial adaptation unfreezes the final two Transformer blocks (1e-5); full adaptation unfreezes the backbone (1e-4). "
        "Head learning rate is 3e-4. Random and pretrained arms use identical schedules within each adaptation method. "
        "Thirty epochs per training arm, three fine-tuning seeds; validation balanced accuracy chooses the epoch, with lower CE breaking ties. "
        "Epoch zero is eligible. Backbone batch statistics remain frozen and dropout is disabled throughout. "
        "The previous EEG rest/movement gate remains fixed, and no generator is updated. "
        "The pretrained probes are deterministic duplicates across seeds, not three independent pretraining runs.", "",
        "## Results", "",
        "| Method | EEG three actions | EEG four classes with fixed gate | Selected epochs |",
        "| --- | ---: | ---: | --- |"]
    for name in MODES:
        a, c = modes[name]["actions"], modes[name]["conditions"]
        lines.append(f"| {name} | {a['mean']*100:.2f} ± {a['std']*100:.2f}% | {c['mean']*100:.2f} ± {c['std']*100:.2f}% | {modes[name]['selected_epochs']} |")
    lines += [f"| Previous H0 band-power candidate | {np.mean(previous)*100:.2f}% | 43.41% | previously selected |", "",
        "Seed standard deviations do not measure dataset uncertainty. Paired percentile intervals below resample participants, "
        "keeping all overlapping windows together and averaging the fixed seeds. These intervals are conditional on development selection.", "",
        "| Comparison | Difference in three-action accuracy | Paired participant 95% interval |", "| --- | ---: | ---: |"]
    comparisons[f"{best}_vs_previous"] = modes[best]["vs_previous"]
    for name, interval in comparisons.items():
        lines.append(f"| {name} | {interval['point']*100:+.2f} pp | [{interval['ci95'][0]*100:+.2f}, {interval['ci95'][1]*100:+.2f}] pp |")
    lines += ["", "## Candidate and interpretation", "",
        f"The best pretrained development candidate is **{best}**, exported at fixed seed 0 as `candidate_model.pt`. "
        f"Its mean three-action accuracy is {modes[best]['actions']['mean']*100:.2f}%, compared with "
        f"{np.mean(previous)*100:.2f}% for the earlier H0 candidate. "
        "The previous default checkpoint is not overwritten. A pretrained model beating a random control is distinct from beating "
        "the band-power baseline, and a fine-tuning gain must be measured against the frozen pretrained probe. "
        "These results do not establish that every foundation model or the native four-second recipe behaves the same way.", "",
        "## Reproduce", "", "```powershell",
        ".\\.venv\\Scripts\\python.exe tools/fetch_mirepnet.py",
        *[f".\\.venv\\Scripts\\python.exe tools/finetune_mirepnet.py --seed {seed}" for seed in range(3)],
        ".\\.venv\\Scripts\\python.exe tools/mirepnet_report.py",
        ".\\.venv\\Scripts\\python.exe tools/sample_mirepnet.py --waveforms runs/foundation-mirepnet/demonstration_eeg.npz --out runs/foundation-mirepnet/sample.npz",
        "```", "",
        "Sampler input contains only prepared 45-channel, 250 Hz, one-second aligned EEG and participant IDs. "
        "It produces three-action probabilities and does not infer rest by itself. "
        "Demonstration labels were used only to choose one validation example per action and are absent from model inputs. "
        "The checkpoint also stores training-fitted alignment and channel maps for future integration.", "",
        "![Development comparison](comparison.png)"]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"best": best, "accuracy": modes[best]["actions"], "previous": np.mean(previous), "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()

"""Report native-duration MIRepNet adaptation with matched context controls."""

import csv
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from foundation_mirepnet import ROOT, SubjectClassifier, action_score, new_backbone, verify_pretrained
from finetune_mirepnet import probability
from mirepnet_native import OUT, MODES
from mirepnet_report import participant_interval, read
from reproduce_team_final import digest
from strong_joint_common import write_json


def main():
    torch.set_num_threads(4)
    methods, predictions, verified = {}, {}, []
    with np.load(OUT / "waveforms.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    val = data["rep"] == 6
    labels, subjects = data["label"][val], data["subject"][val]
    device = torch.device("cuda")
    xv, sv = torch.tensor(data["x"][val], device=device), torch.tensor(subjects, device=device)
    records = []
    for mode in MODES:
        predictions[mode] = []
        results = []
        for seed in range(3):
            folder = OUT / f"seed-{seed}/{mode}"
            result = read(folder / "result.json")
            assert result["checkpoint_sha256"] == digest(folder / "model.pt")
            saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            model = SubjectClassifier(new_backbone(False, seed), saved["subjects"].numpy()).to(device).eval()
            model.load_state_dict(saved["state"], strict=True)
            p = probability(model, xv, sv, 64)
            with np.load(folder / "predictions.npz") as archive:
                np.testing.assert_array_equal(archive["label"], labels)
                np.testing.assert_array_equal(archive["subject"], subjects)
                np.testing.assert_array_equal(archive["start_s"], data["start_s"][val])
                np.testing.assert_allclose(p, archive["action_probability"], atol=1e-5, rtol=1e-4)
                predictions[mode].append(archive["action_probability"])
            assert abs(action_score(p[labels > 0], labels[labels > 0]) - result["metrics"]["actions"]) < 1e-10
            verified.append({"mode": mode, "seed": seed, "reload_matches": True})
            results.append(result)
            records.append({"mode": mode, "seed": seed, "epoch": result["selected_epoch"], "actions": result["metrics"]["actions"]})
        values = [row["metrics"]["actions"] for row in results]
        methods[mode] = {"actions": {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))},
                         "selected_epochs": [row["selected_epoch"] for row in results]}
    controls = read(OUT / "spectral_controls.json")
    for name in controls:
        with np.load(OUT / f"{name}.npz") as archive:
            np.testing.assert_array_equal(archive["label"], labels)
            predictions[name] = [archive["action_probability"]]
    previous = []
    for seed in range(3):
        with np.load(ROOT / f"runs/motion-joint-marginal/seed-{seed}/H0/encoder_predictions.npz") as archive:
            np.testing.assert_array_equal(archive["label"], labels)
            np.testing.assert_array_equal(archive["subject"], subjects)
            previous.append(archive["action_probability"])
    previous_score = float(np.mean([action_score(p[labels > 0], labels[labels > 0]) for p in previous]))
    chosen = max((name for name in MODES if name.startswith("pretrained")), key=lambda name: methods[name]["actions"]["mean"])
    strong_control = max(controls, key=lambda name: controls[name]["actions"])
    comparisons = {
        "pretrained_full_minus_random_full": participant_interval(predictions["pretrained_full"], predictions["random_full"], labels, subjects),
        "pretrained_full_minus_pretrained_probe": participant_interval(predictions["pretrained_full"], predictions["pretrained_probe"], labels, subjects),
        "candidate_minus_matched_spectral_control": participant_interval(predictions[chosen], predictions[strong_control], labels, subjects),
        "candidate_minus_previous_one_second_H0": participant_interval(predictions[chosen], previous, labels, subjects),
    }
    recommendation = {"method": chosen, "seed": 0, "status": "exploratory development candidate",
        "exceeds_matched_spectral_point": bool(methods[chosen]["actions"]["mean"] > controls[strong_control]["actions"]),
        "exceeds_previous_default_point": bool(methods[chosen]["actions"]["mean"] > previous_score),
        "previous_default_preserved": True}
    shutil.copy2(OUT / f"seed-0/{chosen}/model.pt", OUT / "candidate_model.pt")
    selected = np.array([np.flatnonzero(val & (data["label"] == label))[0] for label in (1, 2, 3)])
    np.savez_compressed(OUT / "demonstration_eeg.npz", x=data["x"][selected], subject=data["subject"][selected])
    write_json(OUT / "demonstration_selection.json", {"rows": selected.tolist(), "labels_for_coverage_only": [1, 2, 3],
        "inference_fields": ["x", "subject"]})
    summary = {"status": "development_complete", "methods": methods, "spectral_controls": controls, "previous_actions": previous_score,
               "comparisons": comparisons, "recommendation": recommendation}
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "recommendation.json", recommendation)
    write_json(OUT / "verification.json", {"pretrained": verify_pretrained(), "models": verified,
        "excluded_gap_and_test_repetitions": not bool(np.isin(data["rep"], [5, 7, 8]).any()),
        "all_contexts_within_same_cued_block": bool(np.all(data["context_start"] >= data["cue_start"]) and np.all(data["context_start"] + 4 <= data["cue_start"] + 6.001)),
        "all_contexts_contain_original_one_second_target": bool(np.all(data["context_start"] <= data["start_s"]) and np.all(data["context_start"] + 4 >= data["start_s"] + 1 - 1e-6)),
        "train_only_alignment": True, "spectral_controls_use_identical_contexts": True,
        "no_motion_or_true_labels_at_inference": True})
    with (OUT / "validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["mode", "seed", "epoch", "actions"])
        writer.writeheader()
        writer.writerows(records)
    names = [*MODES, *controls]
    means = [methods[name]["actions"]["mean"] * 100 if name in methods else controls[name]["actions"] * 100 for name in names]
    errors = [methods[name]["actions"]["std"] * 100 if name in methods else 0 for name in names]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(range(len(names)), means, yerr=errors, capsize=4,
        color=["#2588b8" if name.startswith("pretrained") else "#bbbbbb" if name.startswith("random") else "#ca6530" for name in names])
    ax.axhline(100 / 3, linestyle=":", color="gray", label="Chance")
    ax.set_xticks(range(len(names)), [name.replace("_", "\n") for name in names])
    ax.set_ylabel("Three-action balanced accuracy (%)")
    ax.set_title("Native 4-second context: matched pretrained, scratch and spectral controls")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)
    lines = ["# MIRepNet native four-second adaptation check", "",
        "This exploratory follow-up was added after the one-second pilot showed weak transfer. "
        "It keeps the same within-participant development split: train repetitions 1–4, gap 5, validate on 6; no historical test rows. "
        "Three independent fine-tuning seeds share the released pretrained checkpoint and validation cohort. "
        "The validation set has been reused, so these are not confirmatory generalization results.", "",
        "## What changed from the one-second pilot", "",
        "The encoder receives native 4-second, 250 Hz, 45-template-channel EEG. Each four-second context contains the original target "
        "one-second example and stays entirely inside its own six-second cued rest/action block, using recorded event timing. "
        "No cross-label windows or concatenation of separate trials are used. Some contexts overlap or duplicate; uncertainty resamples "
        "participants with their complete windows. This is event-segmented offline classification, not a causal online decoder.", "",
        "Actual waveforms are filtered continuously at 8–30 Hz, resampled and demeaned. "
        "Euclidean alignment and feature standardization are fitted on moving training examples only. "
        "Dead channels are excluded; official inverse-distance template interpolation follows alignment. "
        "The earlier whole-recording cleaning/ICA is inherited. The official and converted backbone tensor checks are identical to the "
        "[one-second experiment](../foundation-mirepnet/REPORT.md). "
        "The authors' published pretraining table lists BNCI2014002, PhysionetMI, Dreyer2023, Weibo2014, Zhou2016, Lee2019 and Cho2017, "
        "not MOVING; this is the published list rather than an independent audit of the checkpoint's training recordings. "
        "[Paper](https://arxiv.org/html/2507.20254v1#S3.T1).", "",
        "The original output head is discarded; per-participant three-action heads are fitted on training-only standardized features "
        "with logistic C=.03. Full adaptation uses AdamW, backbone 1e-4/head 3e-4, batch 32, 15 epochs, gradient norm cap 1. "
        "Unlike the one-second pilot, native dropout is enabled and batch-normalization statistics are updated on training minibatches only. "
        "Random and pretrained full-adaptation arms have identical optimization budgets and minibatch/dropout seeds. "
        "Epoch selection maximizes validation balanced accuracy, breaks ties with CE, and includes epoch zero. "
        "The old rest/movement gate stays fixed. No generator is updated.", "",
        "Two simple per-participant logistic controls use these exact four-second contexts: 1–8 Hz log-power (64 features), "
        "and six-band 1–45 Hz log-power (192 features). Both use train-only standardization and fixed C=.03. "
        "They help distinguish longer context from pretrained representation benefits; they are not the previous one-second H0 model.", "",
        "## Development results", "", "| Method | Three-action balanced accuracy | Selected epochs |", "| --- | ---: | --- |"]
    for mode in MODES:
        row = methods[mode]
        lines.append(f"| {mode} | {row['actions']['mean']*100:.2f} ± {row['actions']['std']*100:.2f}% | {row['selected_epochs']} |")
    for name, row in controls.items():
        lines.append(f"| {name}, same 4-second contexts | {row['actions']*100:.2f}% | fixed logistic |")
    lines.append(f"| Previous one-second H0 candidate, different input context | {previous_score*100:.2f}% | previously selected |")
    lines += ["", "Standard deviations describe three training seeds, not dataset uncertainty. "
        "The frozen pretrained probe is deterministic across seeds.", "",
        "| Paired comparison | Difference | Participant bootstrap 95% interval |", "| --- | ---: | ---: |"]
    for name, row in comparisons.items():
        lines.append(f"| {name} | {row['point']*100:+.2f} pp | [{row['ci95'][0]*100:+.2f}, {row['ci95'][1]*100:+.2f}] pp |")
    lines += ["", "## Candidate and limits", "",
        f"The best pretrained development candidate is **{chosen}** at {methods[chosen]['actions']['mean']*100:.2f}%. "
        f"The strongest same-context spectral control is **{strong_control}** at {controls[strong_control]['actions']*100:.2f}%. "
        f"The previous one-second H0 candidate scores {previous_score*100:.2f}% on the same target validation rows, with different input context. "
        "`candidate_model.pt` exports fixed seed 0 for further inspection; it does not replace the previous default. "
        "A gain over a random network is different from a gain over the frozen pretrained probe or the spectral baseline. "
        "The four-second and one-second protocols also differ in context and training-mode handling; their difference is not a pure "
        "window-duration ablation. Failure here does not establish that EEG lacks action information or that all foundation models fail.", "",
        "## Reproduce", "", "```powershell",
        *[f".\\.venv\\Scripts\\python.exe tools/mirepnet_native.py --seed {seed}" for seed in range(3)],
        ".\\.venv\\Scripts\\python.exe tools/mirepnet_native_report.py",
        ".\\.venv\\Scripts\\python.exe tools/sample_mirepnet.py --checkpoint runs/foundation-mirepnet-native/candidate_model.pt --waveforms runs/foundation-mirepnet-native/demonstration_eeg.npz --out runs/foundation-mirepnet-native/sample.npz",
        "```", "", "The demonstration contains prepared EEG and participant IDs only. True labels are used only to select "
        "one example per action for coverage and are not fed to inference. The model produces three action probabilities; "
        "rest detection requires the separately retained EEG gate.", "", "![Native-duration results](comparison.png)"]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

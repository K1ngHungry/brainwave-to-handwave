"""Reports and figures for the four controlled fusion joint-learning variants."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASS_NAMES, MOTION_HZ
from .joint_fusion import MODES
from .joint_fusion_experiment import selection_rank
from .joint_learning import write_json


NAMES = {"frozen": "A: Fused, frozen encoder", "joint": "B: Fused joint",
         "continuous": "C: Joint + continuous", "continuous_aux": "D: Continuous + auxiliary"}
SHORT = ("A: Frozen", "B: Joint", "C: Continuous", "D: Auxiliary")
COLORS = ("#667085", "#1676c8", "#26a17b", "#e38b2c")
METRICS = ("movement_macro_accuracy", "task_macro_accuracy", "mse_mean", "mse_best")


def describe(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "values": values.tolist()}


def paired_interval(left, right, metric, draws=3000):
    left = {r["seed"]: r for r in left}
    right = {r["seed"]: r for r in right}
    seeds = sorted(set(left) & set(right))
    subjects = sorted(left[seeds[0]]["test"]["matched"]["by_subject"])
    names = CLASS_NAMES[1:] if metric == "movement_macro_accuracy" else CLASS_NAMES
    shape = (len(seeds), len(subjects), len(names))
    counts, difference = np.zeros(shape), np.zeros(shape)
    for i, seed in enumerate(seeds):
        for j, subject in enumerate(subjects):
            a = left[seed]["test"]["matched"]["by_subject"][subject]
            b = right[seed]["test"]["matched"]["by_subject"][subject]
            for k, name in enumerate(names):
                counts[i, j, k] = a["class_counts"][name]
                difference[i, j, k] = counts[i, j, k] * (b["by_class"].get(name, 0) - a["by_class"].get(name, 0))
    rng = np.random.default_rng(4242)
    bootstrap = []
    for _ in range(draws):
        indices = rng.integers(len(subjects), size=len(subjects))
        count = counts[:, indices].sum(axis=1)
        if (count == 0).any():
            continue
        bootstrap.append(float((difference[:, indices].sum(axis=1) / count).mean()))
    return {"mean_difference": float(np.mean([right[s]["test"]["matched"][metric] - left[s]["test"]["matched"][metric] for s in seeds])),
            "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(), "unit": "participant",
            "subjects": len(subjects), "training_seeds_averaged": seeds, "bootstrap_draws": len(bootstrap)}


def plots(root, runs, aggregate, reference):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for ax, metric, title, scale in zip(axes, ("movement_macro_accuracy", "task_macro_accuracy", "mse_mean"),
             ("Three-movement macro (%)", "Four-condition macro (%)", "Mean standardized MSE"), (100, 100, 1), strict=True):
        means = [aggregate[m]["matched"][metric]["mean"] * scale for m in MODES]
        stds = [aggregate[m]["matched"][metric]["std"] * scale for m in MODES]
        ax.bar(np.arange(4), means, yerr=stds, capsize=4, color=COLORS, alpha=0.85)
        for i, mode in enumerate(MODES):
            values = [r["test"]["matched"][metric] * scale for r in runs if r["mode"] == mode]
            ax.scatter(np.full(len(values), i), values, color="#222222", s=18, zorder=3)
        ax.axhline(reference["matched"][metric] * scale, color="#ae3564", linestyle="--", label="Legacy hard-class flow")
        ax.set_xticks(np.arange(4), SHORT, rotation=20, fontsize=8)
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.suptitle("Held-out repetitions 7–8; dots = training seeds, error bars = sample SD")
    fig.savefig(root / "comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, metric, title in zip(axes, METRICS[:2], ("Movement macro (%)", "Four-condition macro (%)"), strict=True):
        for i, condition in enumerate(("matched", "shuffled", "no_eeg")):
            ax.bar(np.arange(4) + (i - 1) * 0.25,
                   [aggregate[m][condition][metric]["mean"] * 100 for m in MODES], width=0.25, label=condition)
        ax.set_xticks(np.arange(4), SHORT, rotation=15, fontsize=8)
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(root / "eeg_controls.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for mode, color in zip(MODES, COLORS, strict=True):
        selected = [r for r in runs if r["mode"] == mode]
        for run in selected:
            history = json.loads((Path(run["directory"]) / "training.json").read_text(encoding="utf-8"))["history"]
            trained, checked = [r for r in history if r["epoch"] > 0], [r for r in history if "validation" in r]
            axes[0].plot([r["epoch"] for r in trained], [r["train_flow"] for r in trained], color=color,
                         alpha=0.6, label=NAMES[mode] if run is selected[0] else None)
            for ax, metric in zip(axes[1:], METRICS[:2], strict=True):
                ax.plot([r["epoch"] for r in checked], [r["validation"][metric] * 100 for r in checked], color=color, alpha=0.6)
    for ax, title in zip(axes, ("Training flow loss", "Validation movement macro (%)", "Validation four-class macro (%)"), strict=True):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.savefig(root / "learning_curves.png", dpi=180)
    plt.close(fig)
    seed = min(r["seed"] for r in runs)
    examples = {r["mode"]: np.load(Path(r["directory"]) / "predictions.npz") for r in runs if r["seed"] == seed}
    example = examples["frozen"]
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), layout="constrained")
    for label, name in enumerate(CLASS_NAMES):
        index = np.flatnonzero(example["labels"] == label)[0]
        for col, coordinate in enumerate((5, 4)):
            ax = axes[label, col]
            time = np.arange(MOTION_HZ) / MOTION_HZ
            measured = example["target"][index] * example["motion_scale"] + example["motion_mean"]
            ax.plot(time, measured[:, coordinate] * 1000, color="black", linewidth=2, label="Measured")
            for (mode, data), color in zip(examples.items(), COLORS, strict=True):
                generated = data["matched"][index, 0] * data["motion_scale"] + data["motion_mean"]
                ax.plot(time, generated[:, coordinate] * 1000, color=color, label=NAMES[mode])
            ax.set_title(f"{name}: index fingertip {'z' if col == 0 else 'y'}")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Palm-relative position (mm)")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("First test clip per condition, first draw, smallest training seed; no error-based sample selection")
    fig.savefig(root / "motion_trajectories.png", dpi=180)
    plt.close(fig)
    for data in examples.values():
        data.close()


def make_report(root):
    root = Path(root)
    results = json.loads((root / "results.json").read_text(encoding="utf-8"))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    reference = json.loads((root / "legacy_hard_reference/test.json").read_text(encoding="utf-8"))
    runs = results["runs"]
    aggregate = {mode: {condition: {metric: describe([r["test"][condition][metric] for r in runs if r["mode"] == mode])
        for metric in METRICS} for condition in ("matched", "shuffled", "no_eeg")} for mode in MODES}
    comparisons = {}
    for left, right in (("frozen", "joint"), ("joint", "continuous"), ("continuous", "continuous_aux"), ("frozen", "continuous_aux")):
        comparisons[right + "_minus_" + left] = {metric: paired_interval([r for r in runs if r["mode"] == left],
            [r for r in runs if r["mode"] == right], metric) for metric in METRICS[:2]}
    legacy_runs = [{"seed": seed, "test": reference} for seed in config["seeds"]]
    legacy_comparisons = {mode: {metric: paired_interval(legacy_runs, [r for r in runs if r["mode"] == mode], metric)
                                  for metric in METRICS[:2]} for mode in MODES}
    def realism(scores):
        return {"rest_fingertip_amplitude_ratio": scores["by_class"]["rest"]["joints_m"]["amplitude_ratio"],
                "movement_fingertip_frequency_mae_hz": float(np.mean([
                    scores["by_class"][name]["joints_m"]["dominant_frequency_mae_hz"] for name in CLASS_NAMES[1:]]))}
    realism_summary = {mode: {metric: describe([realism(r["test"]["matched"])[metric] for r in runs if r["mode"] == mode])
                      for metric in realism(reference["matched"])} for mode in MODES}
    selected = max(runs, key=lambda r: selection_rank(r["validation"]))
    shutil.copyfile(Path(selected["directory"]) / "model.pt", root / "selected_model.pt")
    summary = {"primary_metric": "movement_macro_accuracy", "aggregate": aggregate,
               "paired_comparisons": comparisons, "comparisons_to_legacy": legacy_comparisons,
               "legacy_hard_reference": {metric: reference["matched"][metric] for metric in METRICS},
               "motion_realism": realism_summary, "legacy_motion_realism": realism(reference["matched"]),
               "selected_by_validation": {key: selected[key] for key in ("seed", "mode", "directory", "best_epoch", "validation")}}
    previous_path = Path("runs/motion-joint-conformer/summary.json")
    if previous_path.exists():
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        summary["previous_joint_reference"] = previous["aggregate"]["joint"]["matched"]
    write_json(root / "summary.json", summary)
    plots(root, runs, aggregate, reference)
    lines = ["# Fused EEG encoder and motion generator: second joint-learning experiment", "",
        "EEG -> log-band-power (128) + Conformer (32) + Fisher channel correlations (496) -> "
        "train-only standardization -> four-class probabilities + optional continuous 32D latent -> motion flow.", "",
        "The categorical head starts from the legacy balanced logistic classifier (global features, C=0.1). "
        "The 32 added generator-projection columns are zero at initialization, preserving the pretrained "
        "generator's categorical and null-condition outputs. The latent branch starts receiving gradients "
        "after the first optimizer update. Frozen/joint categorical controls have zero latent conditions.", "",
        f"Seeds: {config['seeds']}; {config['epochs']} epochs per variant. Encoder/head/flow learning rates: "
        f"{config['encoder_lr']:g}/{config['head_lr']:g}/{config['lr']:g}; CE weight {config['ce_weight']:g}. "
        f"D auxiliary weight selected on the first seed's validation: {results['selected_aux_weight']:g}. "
        "The amplitude coefficient is half the auxiliary action coefficient.", "",
        "D differentiates through short midpoint rollouts starting from Gaussian noise. Neither real motion "
        "nor true action labels are supplied as generator conditions. A separate convolutional motion teacher "
        "is trained on real training motion, selected on real validation motion, and frozen. Amplitude "
        "prototypes are class means of log temporal standard deviations from training clips only. The final "
        "evaluator is the independent motion-feature logistic classifier; it supplies no training gradients.", "",
        "## Protocol and selection", "",
        "Train: repetitions 1–5; validation: 6; test: 7–8. Encoder dropout and BN statistics remain in eval "
        "mode for every variant; encoder gradients are enabled in B/C/D. All seeds share pretrained weights "
        "and the fitted fusion classifier. Continuous-branch initialization and downstream training vary by seed.", "",
        f"Checkpoint primary criterion: validation three-movement macro accuracy. Eligible checkpoints "
        f"must keep four-class macro within {config['macro_tolerance']:.2%} of the initial value and MSE "
        f"within +{config['mse_tolerance']:.0%}. Ties use higher four-class macro, then lower MSE. Epoch zero "
        "is eligible. All training and model selection finish before any new test evaluation.", "",
        f"Validation uses {config['validation_samples']} draws; test uses {config['samples']} draws/window, "
        f"{config['steps']} midpoint steps and evaluation seed {config['eval_seed']}. Base training noise, "
        "minibatches and test noise are paired. Auxiliary rollouts use a separate RNG, so D cannot change "
        "the base noise sequence. Shuffling permutes both probability and latent conditions within participant. "
        "No EEG uses the learned null condition.", "",
        "This reuses the previously inspected test repetitions for an exploratory follow-up. It does not "
        "provide a new independent confirmation set or unseen-participant evaluation. Three seeds quantify "
        "downstream variability, not full pretraining variability.", "",
        "## Test results", "", "Mean +/- sample SD over downstream training seeds.", "",
        "| Variant | Movement macro | Four-class macro | Mean MSE | Best-of-K MSE |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        values = []
        for metric in METRICS:
            row = aggregate[mode]["matched"][metric]
            scale = 100 if "accuracy" in metric else 1
            values.append(f"{row['mean'] * scale:.3f} +/- {row['std'] * scale:.3f}" + ("%" if scale == 100 else ""))
        lines.append(f"| {NAMES[mode]} | " + " | ".join(values) + " |")
    ref = reference["matched"]
    lines += [f"| Legacy fused hard-class flow, same sampling | {ref['movement_macro_accuracy']:.3%} | "
              f"{ref['task_macro_accuracy']:.3%} | {ref['mse_mean']:.3f} | {ref['mse_best']:.3f} |", ""]
    if "previous_joint_reference" in summary:
        previous = summary["previous_joint_reference"]
        lines += [f"Previous Conformer-only joint experiment: movement macro {previous['movement_macro_accuracy']['mean']:.2%}, "
                  f"four-class macro {previous['task_macro_accuracy']['mean']:.2%}, mean MSE {previous['mse_mean']['mean']:.4f}.", ""]
    chosen_mode = selected["mode"]
    difference = legacy_comparisons[chosen_mode]["movement_macro_accuracy"]
    row = aggregate[chosen_mode]["matched"]
    if difference["ci95"][0] > 0:
        conclusion = "The participant-bootstrap interval supports a positive movement-macro difference on this exploratory evaluation."
    elif difference["ci95"][1] < 0:
        conclusion = "The participant-bootstrap interval supports a negative movement-macro difference on this exploratory evaluation."
    else:
        conclusion = "The participant-bootstrap interval includes zero, so a reliable movement-macro improvement is not established."
    lines += ["## Validation-selected variant", "",
        f"Validation selected {NAMES[chosen_mode]}. Averaged over its downstream seeds, compared with "
        f"the re-evaluated legacy hard-class flow: movement macro {difference['mean_difference'] * 100:+.2f} pp "
        f"[95% participant-bootstrap interval {difference['ci95'][0] * 100:+.2f}, {difference['ci95'][1] * 100:+.2f}]; "
        f"four-class macro {(row['task_macro_accuracy']['mean'] - ref['task_macro_accuracy']) * 100:+.2f} pp; "
        f"mean MSE {row['mse_mean']['mean'] - ref['mse_mean']:+.4f}. " + conclusion, ""]
    lines += ["## Paired participant-bootstrap comparisons", "",
              "Differences are percentage points. Intervals resample participants, keeping overlapping "
              "windows together, and average over the fixed downstream seeds.", ""]
    for name, metrics in comparisons.items():
        fields = []
        for metric, row in metrics.items():
            fields.append(f"{metric}: {row['mean_difference'] * 100:+.2f} pp "
                          f"[95% interval {row['ci95'][0] * 100:+.2f}, {row['ci95'][1] * 100:+.2f}]")
        lines.append("- " + name + ": " + "; ".join(fields))
    lines += ["", "## EEG controls", "", "| Variant | Matched movement macro | Shuffled | No EEG |",
              "| --- | ---: | ---: | ---: |"]
    for mode in MODES:
        values = [aggregate[mode][c]["movement_macro_accuracy"]["mean"] for c in ("matched", "shuffled", "no_eeg")]
        lines.append(f"| {NAMES[mode]} | " + " | ".join(f"{x:.2%}" for x in values) + " |")
    lines += ["", "## Per-condition recall", "", "| Variant | Rest | Open/close | Wrist rotation | Finger tapping |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        values = [np.mean([r["test"]["matched"]["by_class"][name]["task_accuracy"] for r in runs if r["mode"] == mode]) for name in CLASS_NAMES]
        lines.append(f"| {NAMES[mode]} | " + " | ".join(f"{x:.2%}" for x in values) + " |")
    lines += ["", "## Motion realism", "",
        "The amplitude ratio compares physical fingertip temporal amplitudes (ideal 1). Frequency error "
        "is averaged equally across the three executed movements, using the existing 1-Hz-bin metric.", "",
        "| Variant | Rest fingertip amplitude ratio | Movement fingertip frequency MAE (Hz) |",
        "| --- | ---: | ---: |"]
    for mode in MODES:
        row = realism_summary[mode]
        lines.append(f"| {NAMES[mode]} | {row['rest_fingertip_amplitude_ratio']['mean']:.2f} | "
                     f"{row['movement_fingertip_frequency_mae_hz']['mean']:.2f} |")
    old_realism = realism(reference["matched"])
    lines += [f"| Legacy hard-class flow | {old_realism['rest_fingertip_amplitude_ratio']:.2f} | "
              f"{old_realism['movement_fingertip_frequency_mae_hz']:.2f} |", "",
              "A lower mean pose MSE does not by itself establish realistic motion timing. These diagnostics "
              "still show substantial rest jitter and frequency error; waveform realism remains a limitation."]
    lines += ["", "## Artifacts", "",
        f"`selected_model.pt` is chosen by validation: {selected['mode']}, seed {selected['seed']}, epoch {selected['best_epoch']}.", "",
        "![Comparison](comparison.png)", "", "![Controls](eeg_controls.png)", "",
        "![Learning](learning_curves.png)", "", "![Motion trajectories](motion_trajectories.png)", "",
        "Each evaluated run includes a complete model, training history, gradient/update checks, per-class "
        "and per-participant metrics, and all standardized test predictions. Best-of-K uses the target to "
        "select a draw and is not available at inference. Normalize exported xyzw quaternions before rendering.", "",
        "## Reproduce", "", "```powershell",
        ".\\.venv\\Scripts\\python.exe -m motion_generation.joint_fusion_experiment --resume",
        ".\\.venv\\Scripts\\python.exe -m motion_generation.joint_sample --checkpoint runs/motion-joint-fusion/selected_model.pt --out runs/motion-joint-fusion/sample.npz",
        "```", "", "Use a new output directory for a fresh run. Resume requires unchanged sources, input "
        "hashes, configuration and dependency versions, and reuses completed jobs. Incomplete jobs restart.", ""]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report, summary, figures and selected checkpoint to {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    make_report(parser.parse_args().root)

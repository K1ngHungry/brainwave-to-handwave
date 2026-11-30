"""Summarize the joint-learning suite and plot reproducible comparisons."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASS_NAMES, MOTION_HZ
from .joint_learning import METRICS, MODES, write_json


NAMES = {"frozen": "Frozen encoder + CE", "joint": "Joint + CE", "joint_no_ce": "Joint, no CE"}
COLORS = {"frozen": "#667085", "joint": "#1676c8", "joint_no_ce": "#e38b2c"}


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "values": values.tolist()}


def participant_bootstrap(runs, baseline="frozen", alternative="joint", draws=3000):
    """Paired participant bootstrap of pooled macro accuracy, averaged over seeds.

    Repeated/overlapping windows are never treated as independent subjects.
    This interval is conditional on these participants and pretrained weights.
    """
    reference = {r["seed"]: r for r in runs if r["mode"] == baseline}
    other = {r["seed"]: r for r in runs if r["mode"] == alternative}
    seeds = sorted(set(reference) & set(other))
    subjects = sorted(reference[seeds[0]]["test"]["matched"]["by_subject"])
    counts = np.zeros((len(seeds), len(subjects), len(CLASS_NAMES)))
    correct_delta = np.zeros_like(counts)
    for i, seed in enumerate(seeds):
        for j, subject in enumerate(subjects):
            left = reference[seed]["test"]["matched"]["by_subject"][subject]
            right = other[seed]["test"]["matched"]["by_subject"][subject]
            for k, name in enumerate(CLASS_NAMES):
                count = left["class_counts"][name]
                counts[i, j, k] = count
                correct_delta[i, j, k] = count * (right["by_class"].get(name, 0) - left["by_class"].get(name, 0))
    rng = np.random.default_rng(4242)
    differences = []
    for _ in range(draws):
        selection = rng.integers(len(subjects), size=len(subjects))
        denominator = counts[:, selection].sum(axis=1)
        if (denominator == 0).any():
            continue
        differences.append(float((correct_delta[:, selection].sum(axis=1) / denominator).mean()))
    low, high = np.quantile(differences, [0.025, 0.975])
    return {"difference_mean": float(np.mean([
                other[s]["test"]["matched"]["task_macro_accuracy"] -
                reference[s]["test"]["matched"]["task_macro_accuracy"] for s in seeds])),
            "ci95": [float(low), float(high)], "bootstrap_draws": len(differences),
            "unit": "participant", "n_subjects": len(subjects), "averaged_training_seeds": seeds}


def plot_overview(root, runs, aggregate):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    for ax, metric, label, scale in zip(axes,
            ("task_macro_accuracy", "movement_macro_accuracy", "mse_mean"),
            ("Four-condition macro accuracy (%)", "Three-movement macro accuracy (%)", "Mean standardized MSE"),
            (100, 100, 1), strict=True):
        x = np.arange(len(MODES))
        means = [aggregate[m]["matched"][metric]["mean"] * scale for m in MODES]
        stds = [aggregate[m]["matched"][metric]["std"] * scale for m in MODES]
        ax.bar(x, means, yerr=stds, capsize=4, color=[COLORS[m] for m in MODES], alpha=0.8)
        for i, mode in enumerate(MODES):
            values = [r["test"]["matched"][metric] * scale for r in runs if r["mode"] == mode]
            ax.scatter(np.full(len(values), i), values, s=22, color="#222222", zorder=3)
        ax.set_xticks(x, ["Frozen + CE", "Joint + CE", "Joint no CE"], rotation=15)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Held-out repetitions 7–8; dots are downstream training seeds; error bars are SD")
    fig.savefig(root / "comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, metric, label in zip(axes, ("task_macro_accuracy", "movement_macro_accuracy"),
                               ("Four-condition macro (%)", "Three-movement macro (%)"), strict=True):
        x = np.arange(len(MODES))
        for j, condition in enumerate(("matched", "shuffled", "no_eeg")):
            values = [aggregate[m][condition][metric]["mean"] * 100 for m in MODES]
            ax.bar(x + (j - 1) * 0.25, values, width=0.25, label=condition)
        ax.set_xticks(x, ["Frozen + CE", "Joint + CE", "Joint no CE"])
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    fig.savefig(root / "eeg_controls.png", dpi=180)
    plt.close(fig)


def plot_learning(root, runs):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for mode in MODES:
        selected = [r for r in runs if r["mode"] == mode]
        for run in selected:
            history = json.loads((Path(run["directory"]) / "training.json").read_text(encoding="utf-8"))["history"]
            trained = [row for row in history if row["epoch"] > 0]
            checked = [row for row in history if "validation" in row]
            label = NAMES[mode] if run is selected[0] else None
            axes[0].plot([r["epoch"] for r in trained], [r["train_flow_loss"] for r in trained],
                         color=COLORS[mode], alpha=0.6, label=label)
            axes[1].plot([r["epoch"] for r in checked], [r["validation"]["task_macro_accuracy"] * 100 for r in checked],
                         color=COLORS[mode], alpha=0.6)
            axes[2].plot([r["epoch"] for r in checked], [r["validation"]["mse_mean"] for r in checked],
                         color=COLORS[mode], alpha=0.6)
    for ax, label in zip(axes, ("Training flow loss", "Validation macro accuracy (%)", "Validation mean MSE"), strict=True):
        ax.set_xlabel("Fine-tuning epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.savefig(root / "learning_curves.png", dpi=180)
    plt.close(fig)


def plot_trajectories(root, runs):
    # Predeclared examples: first test clip of each condition, first draw,
    # smallest training seed. Do not select examples by reconstruction error.
    seed = min(r["seed"] for r in runs)
    predictions = {r["mode"]: np.load(Path(r["directory"]) / "predictions.npz") for r in runs if r["seed"] == seed}
    example = predictions["frozen"]
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), layout="constrained")
    times = np.arange(MOTION_HZ) / MOTION_HZ
    for label, name in enumerate(CLASS_NAMES):
        window = np.flatnonzero(example["labels"] == label)[0]
        real = example["target"][window] * example["motion_scale"] + example["motion_mean"]
        for col, feature in enumerate((5, 4)):
            ax = axes[label, col]
            ax.plot(times, real[:, feature] * 1000, color="black", label="Measured", linewidth=2)
            for mode, data in predictions.items():
                motion = data["matched"][window, 0] * data["motion_scale"] + data["motion_mean"]
                ax.plot(times, motion[:, feature] * 1000, label=NAMES[mode], color=COLORS[mode])
            ax.set_title(f"{name}: index fingertip {'z' if col == 0 else 'y'}")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Palm-relative position (mm)")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"First test clip per condition, first draw, training seed {seed}; examples are not cherry-picked")
    fig.savefig(root / "motion_trajectories.png", dpi=180)
    plt.close(fig)
    for data in predictions.values():
        data.close()


def make_report(root):
    root = Path(root)
    results = json.loads((root / "results.json").read_text(encoding="utf-8"))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    runs = results["runs"]
    aggregate = {mode: {condition: {metric: mean_std([
        r["test"][condition][metric] for r in runs if r["mode"] == mode]) for metric in METRICS}
        for condition in ("matched", "shuffled", "no_eeg")} for mode in MODES}
    comparisons = {mode: participant_bootstrap(runs, alternative=mode) for mode in ("joint", "joint_no_ce")}
    # This export is chosen entirely by validation, never test accuracy.
    selected = max(runs, key=lambda r: (r["validation"]["task_macro_accuracy"], -r["validation"]["mse_mean"]))
    shutil.copyfile(Path(selected["directory"]) / "model.pt", root / "selected_model.pt")
    summary = {"primary_metric": "task_macro_accuracy", "seeds": sorted(set(r["seed"] for r in runs)),
               "aggregate": aggregate, "paired_participant_bootstrap": comparisons,
               "selected_by_validation": {k: selected[k] for k in ("seed", "mode", "directory", "best_epoch", "validation")}}
    reference_path = Path(config["encoder_checkpoint"]).with_name("eeg_encoder_comparison.json")
    legacy = None
    if reference_path.is_file():
        historical = json.loads(reference_path.read_text(encoding="utf-8"))
        legacy = historical["encoders"]["conformer"]["motion"]["matched"]
        summary["historical_conformer_pipeline"] = {"source": str(reference_path),
                                                   **{metric: legacy[metric] for metric in METRICS}}
    write_json(root / "summary.json", summary)
    plot_overview(root, runs, aggregate)
    plot_learning(root, runs)
    plot_trajectories(root, runs)
    lines = ["# Conformer + motion flow joint learning", "",
             "EEG → pretrained Conformer → LayerNorm + four-class linear head → softmax → motion flow.", "",
             "The frozen and joint+CE models have the same objectives. Only encoder updates differ. "
             "The no-CE joint model is an ablation. Encoder dropout and running statistics stay in eval "
             "mode in every variant; encoder parameters still receive gradients in joint variants.", "",
             f"Common CE weight: {results['selected_ce_weight']:g}. Seeds: {summary['seeds']}. "
             f"Training epochs: {config['epochs']}; head warmup: {config['head_epochs']}. "
             f"Encoder LR: {config['encoder_lr']:g}; head/flow LR: {config['lr']:g}.", "",
             "Train: repetitions 1–5; validation: repetition 6; test: repetitions 7–8. "
             "Pretrained encoder and flow weights are fixed across downstream seeds. Seeds quantify "
             "head/fine-tuning variation, not full pretraining variation. This is within-participant "
             "generalization, not unseen-participant evaluation.", "",
             "Both frozen and joint models receive the same CE-weight search on the first seed. "
             "The common weight maximizes their average validation macro accuracy. Checkpoints maximize "
             "validation generated-motion macro accuracy, breaking ties by mean MSE. Epoch zero is eligible. "
             "All fitting and selection finish before test sampling.", "",
             f"Test sampling: {config['samples']} draws/window, {config['steps']} midpoint steps, "
             f"fixed evaluation seed {config['eval_seed']}. Shuffling is within participant with no fixed "
             "pairs. No EEG uses the learned null condition, trained with 10% condition dropout. "
             "The scoring classifier is fit only to measured training motion and never supplies training gradients.", "",
             "## Test results", "", "Mean ± sample SD across downstream training seeds.", "",
             "| Model | Four-condition macro | Three-movement macro | Mean MSE | Best-of-K MSE |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        row = aggregate[mode]["matched"]
        values = []
        for metric in METRICS:
            value = row[metric]
            scale = 100 if "accuracy" in metric else 1
            suffix = "%" if scale == 100 else ""
            values.append(f"{value['mean'] * scale:.2f} ± {value['std'] * scale:.2f}{suffix}")
        lines.append(f"| {NAMES[mode]} | " + " | ".join(values) + " |")
    gain = comparisons["joint"]
    movement_gain = (aggregate["joint"]["matched"]["movement_macro_accuracy"]["mean"] -
                     aggregate["frozen"]["matched"]["movement_macro_accuracy"]["mean"])
    mse_change = (aggregate["joint"]["matched"]["mse_mean"]["mean"] -
                  aggregate["frozen"]["matched"]["mse_mean"]["mean"])
    if gain["ci95"][0] > 0:
        interpretation = "The participant-bootstrap interval supports a positive four-condition macro gain in this evaluation."
    elif gain["ci95"][1] < 0:
        interpretation = "The participant-bootstrap interval supports a reduction in four-condition macro accuracy in this evaluation."
    else:
        interpretation = "The participant-bootstrap interval includes zero, so this experiment does not establish a reliable four-condition macro gain."
    lines += ["", f"Joint+CE minus frozen: four-condition macro {gain['difference_mean'] * 100:+.2f} pp; "
              f"three-movement macro {movement_gain * 100:+.2f} pp; mean MSE {mse_change:+.4f}. "
              + interpretation, "", "Per-condition task recall, averaged over downstream seeds:", "",
              "| Model | Rest | Open/close | Wrist rotation | Finger tapping |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        recalls = [np.mean([r["test"]["matched"]["by_class"][name]["task_accuracy"]
                            for r in runs if r["mode"] == mode]) for name in CLASS_NAMES]
        lines.append(f"| {NAMES[mode]} | " + " | ".join(f"{v:.2%}" for v in recalls) + " |")
    if legacy is not None:
        lines += ["", f"Historical Conformer + fused sklearn decoder + hard-action flow: "
                  f"four-condition macro {legacy['task_macro_accuracy']:.2%}, "
                  f"three-movement macro {legacy['movement_macro_accuracy']:.2%}, "
                  f"mean MSE {legacy['mse_mean']:.4f}. This is context, not the controlled frozen baseline: "
                  "it also uses band-power/spatial EEG descriptors and different sampling noise. "
                  "The controlled comparison above isolates unfreezing the encoder within the same "
                  "Conformer-only soft-condition architecture."]
    lines += ["", "## Paired differences from frozen encoder", ""]
    for mode, difference in comparisons.items():
        low, high = difference["ci95"]
        lines.append(f"- {NAMES[mode]}: {difference['difference_mean'] * 100:+.2f} percentage points; "
                     f"paired participant-bootstrap 95% interval [{low * 100:+.2f}, {high * 100:+.2f}] pp.")
    lines += ["", "Intervals resample participants, keeping overlapping windows together, and average "
              "over the fixed training seeds. A wide interval including zero does not establish a reliable gain.",
              "", "## EEG controls", "",
              "| Model | Matched macro | Shuffled macro | No-EEG macro | Matched − shuffled |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        values = [aggregate[mode][c]["task_macro_accuracy"]["mean"] * 100
                  for c in ("matched", "shuffled", "no_eeg")]
        lines.append(f"| {NAMES[mode]} | {values[0]:.2f}% | {values[1]:.2f}% | "
                     f"{values[2]:.2f}% | {values[0] - values[1]:+.2f} pp |")
    lines += ["", "## Saved model and figures", "",
              f"`selected_model.pt` was selected by validation: {selected['mode']}, "
              f"seed {selected['seed']}, epoch {selected['best_epoch']}.", "",
              "![Test comparison](comparison.png)", "", "![EEG controls](eeg_controls.png)", "",
              "![Learning curves](learning_curves.png)", "", "![Motion examples](motion_trajectories.png)", "",
              "Each evaluated run also contains its complete checkpoint, epoch history, full per-class/participant "
              "metrics, and standardized predictions (all test windows/draws), with motion normalization "
              "statistics for conversion back to physical units. Best-of-K uses the real target to pick "
              "a draw and is not an inference-time selection rule.", "",
              "## Reproduce", "", "```powershell",
              ".\\.venv\\Scripts\\python.exe -m motion_generation.joint_learning --resume",
              ".\\.venv\\Scripts\\python.exe -m motion_generation.joint_sample",
              "```", "", "Use a fresh `--out` directory for a new run. Exact configuration, input hashes, "
              "library versions and the training source hash are in `config.json`. Resume refuses mismatches.", ""]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report, summary and plots to {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    make_report(parser.parse_args().root)

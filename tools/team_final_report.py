"""Build reproducible tables, scientific figures, and fixed-selection motion animations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reproduce_team_final import ROOT, RUN, write_json

CLASSES = ("rest", "open_close", "wrist_rotation", "finger_tapping")
SHORT = ("Rest", "Open/close", "Wrist", "Tapping")
KINDS = ("true_label_and_subject", "eeg_belief_and_subject", "subject_only")
NAMES = ("True class + subject", "EEG belief + subject", "Subject only")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def eeg_figures(root):
    r = read(root / "eeg_baseline.json")
    tasks = ("rest_vs_movement", "actions", "conditions")
    names = ("Rest / movement", "Three movement types", "All four conditions")
    models = ("real_motion_test", "belief_test", "two_stage_test")
    labels = ("Real hand motion", "EEG belief", "EEG two-stage", "No EEG: random walks")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, task, title in zip(axes, tasks, names):
        values = [r[m]["balanced_accuracy"][task] * 100 for m in models]
        intervals = np.array([r[m]["trial_bootstrap_ci95"][task] for m in models]) * 100
        values.append(r["drift_test"]["mean"][task] * 100)
        ax.barh(np.arange(4), values, color=("#607d8b", "#1976d2", "#43a047", "#aaa"))
        ax.errorbar(values[:3], np.arange(3), xerr=np.stack((np.array(values[:3]) - intervals[:, 0],
                                                             intervals[:, 1] - np.array(values[:3]))),
                    fmt="none", color="#222", capsize=3)
        ax.axvline(r["chance"][task] * 100, color="#b71c1c", linestyle="--", label="Chance")
        ax.set(yticks=np.arange(4), yticklabels=labels if ax == axes[0] else [],
               xlim=(0, 103), xlabel="Balanced accuracy (%)", title=title)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
        for i, v in enumerate(values):
            ax.text(v + .8, i - .18, f"{v:.1f}", fontsize=8)
    fig.suptitle("Pinned Jacob implementation: test repetitions 7–8, same participants\n"
                 "Error bars: whole-trial bootstrap 95% intervals; no-signal bar: eight random-walk seeds", fontsize=11)
    fig.savefig(root / "eeg_decoding.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, model, title in zip(axes, ("belief_test", "two_stage_test"), ("EEG belief", "EEG two-stage")):
        confusion = np.array(r[model]["confusion"], dtype=float)
        confusion /= confusion.sum(axis=1, keepdims=True)
        ax.imshow(confusion, vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(4), yticks=range(4), xticklabels=SHORT, yticklabels=SHORT,
               xlabel="Predicted", ylabel="True", title=title)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{confusion[i,j]*100:.1f}%", ha="center", va="center",
                        color="white" if confusion[i,j] > .5 else "black")
    fig.suptitle("Row-normalized four-condition confusion matrices")
    fig.savefig(root / "eeg_confusion.png", dpi=170)
    plt.close(fig)
    return r


def collect(root, split):
    directory = root / f"generator_{split}"
    return {p.stem: read(p) for p in sorted(directory.glob("*.json"))}


def aggregate(rows):
    metrics = {}
    for kind in KINDS:
        own = [r for r in rows.values() if r["identity"]["kind"] == kind]
        if not own:
            continue
        metrics[kind] = {
            "training_seeds": [r["identity"]["training_seed"] for r in own],
            "movement_macro_mean": float(np.mean([r["scores"]["movement_macro_accuracy"] for r in own])),
            "four_class_macro_mean": float(np.mean([r["scores"]["task_macro_accuracy"] for r in own])),
            "four_class_macro_std": float(np.std([r["scores"]["task_macro_accuracy"] for r in own], ddof=1)) if len(own) > 1 else 0.,
            "movement_macro_std": float(np.std([r["scores"]["movement_macro_accuracy"] for r in own], ddof=1)) if len(own) > 1 else 0.,
            "pose_mse_mean": float(np.mean([r["scores"]["mse_mean"] for r in own])),
            "rest_fingertip_amplitude_mean": float(np.mean([r["quality"]["fingertip_amplitude_ratios"]["rest"] for r in own])),
            "frequency_mae_mean_hz": float(np.mean([r["quality"]["movement_frequency_mae_hz"] for r in own])),
            "extended_pass_per_seed": [r["quality"]["extended_pass"] for r in own],
            "per_seed": own,
        }
    return metrics


def export_csv(root):
    aggregate_rows, class_rows = [], []
    for split in ("val", "test"):
        for name, r in collect(root, split).items():
            s, q = r["scores"], r["quality"]
            aggregate_rows.append({
                "split": split, "model": name, "training_seed": r["identity"].get("training_seed", "reference"),
                "four_class_macro": s["task_macro_accuracy"], "movement_macro": s["movement_macro_accuracy"],
                "pose_mse": s["mse_mean"], "pose_best_of_10_mse": s["mse_best"],
                "energy_score": s["energy_score"], "descriptor_frechet_distance": s["descriptor_frechet_distance"],
                "fingertip_frequency_mae_hz": q["movement_frequency_mae_hz"],
                "palm_frequency_mae_hz": q["palm_frequency_mae_hz"], "extended_pass": q["extended_pass"],
            })
            for c in CLASSES:
                class_rows.append({
                    "split": split, "model": name, "class": c, "task_consistency": s["by_class"][c]["task_accuracy"],
                    "fingertip_amplitude_ratio": q["fingertip_amplitude_ratios"][c],
                    "palm_amplitude_ratio": q["palm_amplitude_ratios"][c],
                    "diversity_ratio": q["fingertip_diversity_ratios"][c],
                    "fingertip_frequency_mae_hz": s["by_class"][c]["joints_m"].get("dominant_frequency_mae_hz", ""),
                    "palm_frequency_mae_hz": s["by_class"][c]["palm_orientation_rad"].get("dominant_frequency_mae_hz", ""),
                })
    for name, rows in (("per_model_metrics.csv", aggregate_rows), ("per_class_metrics.csv", class_rows)):
        if rows:
            with (root / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def conditional_diversity(root, split, rows):
    """Descriptive diagnostic beyond the locked global gate: hold both subject and class fixed."""
    with np.load(ROOT / "data/processed/motion_pairs_midway.npz") as archive:
        real_all = archive["y"].copy()
    result, records = {}, []
    for name in rows:
        if "true_label_and_subject" not in name and name != "real_train_same_subject_class":
            continue
        with np.load(root / f"generator_{split}/{name}.npz") as archive:
            clips, windows, labels, subjects = [archive[k] for k in ("clips", "windows", "labels", "subject")]
        real = real_all[windows, :, :15]
        own_rows = []
        for subject in np.unique(subjects):
            for label, class_name in enumerate(CLASSES):
                keep = (subjects == subject) & (labels == label)
                denominator = float(real[keep].var(axis=0).mean())
                pooled = float(clips[keep, :, :, :15].reshape(-1, 30, 15).var(axis=0).mean())
                within = float(clips[keep, :, :, :15].var(axis=1).mean())
                record = {"split": split, "model": name, "subject": int(subject), "class": class_name,
                          "real_clips": int(keep.sum()), "pooled_conditional_diversity_ratio": pooled / max(denominator, 1e-12),
                          "within_input_draw_diversity_ratio": within / max(denominator, 1e-12)}
                records.append(record)
                own_rows.append(record)
        result[name] = {
            "median_conditional_diversity_ratio": float(np.median([x["pooled_conditional_diversity_ratio"] for x in own_rows])),
            "median_within_input_draw_diversity_ratio": float(np.median([x["within_input_draw_diversity_ratio"] for x in own_rows])),
        }
    if records:
        with (root / f"conditional_diversity_{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return result


def generator_figure(root, rows, split):
    names = [f"seed{s}_true_label_and_subject" for s in range(3) if f"seed{s}_true_label_and_subject" in rows]
    if not names:
        return
    names.append("real_train_same_subject_class")
    rows = {k: rows[k] for k in names}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for name, row in rows.items():
        label = name.replace("_true_label_and_subject", "").replace("real_train_same_subject_class", "Real train reference")
        axes[0].plot(range(4), [row["scores"]["by_class"][c]["task_accuracy"] * 100 for c in CLASSES], "o-", label=label)
        axes[1].plot(range(4), list(row["quality"]["fingertip_amplitude_ratios"].values()), "o-")
        axes[2].plot(range(1, 4), [row["scores"]["by_class"][c]["joints_m"]["dominant_frequency_mae_hz"] for c in CLASSES[1:]], "o-")
    axes[0].set(ylabel="Motion-classifier consistency (%)", ylim=(0, 103))
    axes[0].legend(fontsize=8)
    axes[1].axhspan(.5, 2, color="#43a047", alpha=.12)
    axes[1].axhline(1, color="#555", linestyle="--")
    axes[1].set(ylabel="Fingertip temporal amplitude / measured")
    axes[2].axhline(2, color="#b71c1c", linestyle="--")
    axes[2].set(ylabel="Dominant-frequency MAE (Hz)")
    for ax in axes:
        ax.set_xticks(range(4), SHORT, rotation=15)
        ax.grid(alpha=.2)
    fig.suptitle(f"Label + subject generation, {split}; 50 DDIM steps, ten draws per window\n"
                 "Class consistency alone does not establish motion realism", fontsize=11)
    fig.savefig(root / f"generator_{split}_quality.png", dpi=170)
    plt.close(fig)


def global_tips(clips):
    from scipy.spatial.transform import Rotation

    quat = clips[..., 15:].reshape(-1, 4).astype(float)
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    quat = np.where(norm > 1e-8, quat / np.maximum(norm, 1e-8), [0, 0, 0, 1])
    rotation = Rotation.from_quat(quat).as_matrix().reshape(*clips.shape[:-1], 3, 3)
    return np.einsum("...ij,...fj->...fi", rotation, clips[..., :15].reshape(*clips.shape[:-1], 5, 3))


def animations(root, split):
    from matplotlib.animation import FuncAnimation, PillowWriter
    from PIL import Image

    class OneSecondGifWriter(PillowWriter):
        def finish(self):
            # GIF durations have 10 ms resolution. Alternate 30/40 ms frame holds
            # instead of truncating every 30 Hz frame to 30 ms (a 0.9 s clip).
            ticks = np.rint(np.arange(len(self._frames) + 1) * 100 / self.fps).astype(int)
            durations = (np.diff(ticks) * 10).tolist()
            self._frames[0].save(self.outfile, save_all=True, append_images=self._frames[1:],
                                 duration=durations, loop=0)

    folder = root / f"generator_{split}"
    path = folder / "seed0_true_label_and_subject.npz"
    if not path.exists():
        return
    with np.load(ROOT / "data/processed/motion_pairs_midway.npz") as archive:
        real_all = archive["y"].copy()
    with np.load(path) as archive:
        generated, windows, labels, mean, scale = [archive[k] for k in ("clips", "windows", "labels", "motion_mean", "motion_scale")]
    with np.load(folder / "real_train_same_subject_class.npz") as archive:
        reference = archive["clips"].copy()
    real = real_all[windows] * scale + mean
    fake, reference = generated * scale + mean, reference * scale + mean
    tips = global_tips(real)
    amplitudes = tips.std(axis=1).mean(axis=(1, 2))
    chosen = []
    for label, name in enumerate(CLASSES):
        members = np.flatnonzero(labels == label)
        row = members[np.argsort(amplitudes[members], kind="stable")[len(members) // 2]]
        selected = {"class": name, "window": int(windows[row]), "draws": [0, 1],
                    "selection": "median measured global fingertip amplitude within this class; seed 0, first two draws"}
        chosen.append(selected)
        destination = root / f"{split}_{name}.gif"
        if destination.exists():
            with Image.open(destination) as existing:
                duration = 0
                for frame in range(existing.n_frames):
                    existing.seek(frame)
                    duration += existing.info.get("duration", 0)
            if duration == 1000:
                continue
        panels = [tips[row], global_tips(fake[row, 0]), global_tips(fake[row, 1]), global_tips(reference[row, 0])]
        titles = ("Measured", "Generated draw 0", "Generated draw 1", "Real training reference")
        extent = max(.025, max(float(np.abs(p).max()) for p in panels) * 1.12)
        fig = plt.figure(figsize=(12, 3.4))
        axes = [fig.add_subplot(1, 4, i + 1, projection="3d") for i in range(4)]
        artists = []
        for ax, title in zip(axes, titles):
            ax.set(xlim=(-extent, extent), ylim=(-extent, extent), zlim=(-extent, extent),
                   xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title=title)
            ax.set_box_aspect([1, 1, 1])
            ax.view_init(elev=25, azim=145)
            artists.append([ax.plot([], [], [], color=plt.get_cmap("tab10")(j), lw=2)[0] for j in range(5)])
        fig.suptitle(f"{name}: {split} window {windows[row]}, true class + subject; palm translation fixed\n"
                     "Five fingertip vectors only; generated phase is not expected to match the measured clip", fontsize=10)
        fig.subplots_adjust(left=.02, right=.98, top=.78, bottom=.10, wspace=.16)

        def update(frame):
            for pose, lines in zip(panels, artists):
                for j, line in enumerate(lines):
                    point = pose[frame, j]
                    line.set_data_3d([0, point[0]], [0, point[1]], [0, point[2]])
            return [line for panel in artists for line in panel]

        movie = FuncAnimation(fig, update, frames=30, interval=1000 / 30, blit=False)
        movie.save(destination, writer=OneSecondGifWriter(fps=30), dpi=85)
        update(15)
        fig.savefig(root / f"{split}_{name}_frame15.png", dpi=150)
        plt.close(fig)
        print(f"Saved {destination}", flush=True)
    write_json(root / f"{split}_animation_selection.json", chosen)


def report(root, animate):
    eeg = eeg_figures(root)
    sections = ["# Pinned team-final reproduction and motion audit", "",
        "Jacob source: `4a807df5ba3a2675ef34c47fd38dfba96e212f51`. The source is isolated and unmodified. "
        "The models here are independently retrained because the original final weights were unavailable.", "",
        "## EEG result: independently reproduced", "",
        "All accuracies below are class-balanced. The original four classes are retained. "
        "Train: repetitions 1–5; test: 7–8; repetition 6 is the temporal gap. "
        "The same participants occur in training and test. Bands, regularization, and splits are fixed from the source. "
        "No action classes were merged or removed.", "",
        "| Test decoder | Rest / movement | Three actions | Four conditions |", "| --- | ---: | ---: | ---: |"]
    for key, name in (("belief_test", "EEG belief"), ("two_stage_test", "EEG two-stage"), ("real_motion_test", "Real hand motion")):
        scores = eeg[key]["balanced_accuracy"]
        sections.append(f"| {name} | {scores['rest_vs_movement']*100:.2f}% | {scores['actions']*100:.2f}% | {scores['conditions']*100:.2f}% |")
    drift = eeg["drift_test"]["mean"]
    sections.extend([
        f"| No-EEG random walk, eight seeds | {drift['rest_vs_movement']*100:.2f}% | {drift['actions']*100:.2f}% | {drift['conditions']*100:.2f}% |",
        "| Chance | 50.00% | 33.33% | 25.00% |", "",
        "The EEG numbers reproduce the report at its displayed precision. This supports useful movement/rest information "
        "and weak action information, not an assertion that EEG contains no information. "
        "No-signal random-walk features remain near chance under the gap protocol.", "",
        "| Test decoder | Three-action whole-trial bootstrap 95% interval |", "| --- | ---: |"])
    for key, name in (("belief_test", "EEG belief"), ("two_stage_test", "EEG two-stage")):
        lo, hi = eeg[key]["trial_bootstrap_ci95"]["actions"]
        sections.append(f"| {name} | {100*lo:.2f}%–{100*hi:.2f}% |")
    sections.extend(["", "Uncertainty resamples whole cued trials (115 test trials), not overlapping individual windows. "
                     "The development gap-CV two-stage three-action accuracy is "
                     f"{eeg['two_stage_cv']['balanced_accuracy']['actions']*100:.2f}%. "
                     "These intervals describe the current within-participant protocol; they do not establish unseen-participant performance.", "",
                     "![EEG accuracies and uncertainty](eeg_decoding.png)", "![EEG confusion matrices](eeg_confusion.png)", "",
                     "## Generator audit", "",
                     "The locked protocol uses three training seeds, 45,000 diffusion optimizer steps, the upstream EMA and validation "
                     "denoising-loss selection, 50 DDIM sampling steps, ten draws per window, and guidance 1. "
                     "True-label, decoded-EEG, and subject-only conditions use paired sampling seeds. "
                     "Real-clip references draw exclusively from training repetitions. "
                     "No quality metric or test result selects hyperparameters.", ""])
    summary = {"eeg": eeg, "generators": {}}
    complete = True
    for split in ("val", "test"):
        rows = collect(root, split)
        groups = aggregate(rows)
        summary["generators"][split] = groups
        expected = {f"seed{s}_{kind}" for s in range(3) for kind in KINDS}
        expected.update(("real_train_same_subject_class", "real_train_same_subject"))
        if not expected.issubset(rows):
            complete = False
        sections.extend([f"### {split}", ""])
        if not rows:
            sections.extend(["Pending training completion and sampling.", ""])
            continue
        sections.extend(["| Input / reference | Seeds | Movement macro | Four-class macro | Pose MSE | Rest fingertip amplitude ratio | Frequency MAE (Hz) | Extended gate |",
                         "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"])
        for kind, name in zip(KINDS, NAMES):
            if kind not in groups:
                continue
            g = groups[kind]
            sections.append(f"| {name} | {g['training_seeds']} | {g['movement_macro_mean']*100:.2f} ± {g['movement_macro_std']*100:.2f}% | {g['four_class_macro_mean']*100:.2f} ± {g['four_class_macro_std']*100:.2f}% | "
                            f"{g['pose_mse_mean']:.4f} | {g['rest_fingertip_amplitude_mean']:.3f} | {g['frequency_mae_mean_hz']:.3f} | "
                            f"{g['extended_pass_per_seed']} |")
        for key, name in (("real_train_same_subject_class", "Real train: subject + class"), ("real_train_same_subject", "Real train: subject")):
            if key not in rows:
                continue
            r = rows[key]
            s, q = r["scores"], r["quality"]
            sections.append(f"| {name} | reference | {s['movement_macro_accuracy']*100:.2f}% | {s['task_macro_accuracy']*100:.2f}% | "
                            f"{s['mse_mean']:.4f} | {q['fingertip_amplitude_ratios']['rest']:.3f} | {q['movement_frequency_mae_hz']:.3f} | {q['extended_pass']} |")
        sections.extend(["", "Values are mean ± sample standard deviation over the available independent training seeds; they are not independent test datasets. "
                         "The extended gate is intended for the true-label oracle; EEG and subject-only controls need not pass it.", ""])
        oracle = [r for r in rows.values() if r["identity"]["kind"] == KINDS[0]]
        if oracle:
            sections.extend(["| Oracle seed | Fingertip amplitude ratios: rest / open-close / wrist / tapping | Palm amplitude ratios | Diversity ratios | Failed checks |",
                             "| --- | --- | --- | --- | --- |"])
            for row in oracle:
                q = row["quality"]
                ratios = lambda key: " / ".join(f"{q[key][c]:.2f}" for c in CLASSES)
                failed = ", ".join(k for k, v in q["checks"].items() if not v) or "none"
                sections.append(f"| {row['identity']['training_seed']} | {ratios('fingertip_amplitude_ratios')} | "
                                f"{ratios('palm_amplitude_ratios')} | {ratios('fingertip_diversity_ratios')} | {failed} |")
            conditional = conditional_diversity(root, split, rows)
            summary["generators"][split]["conditional_diversity_diagnostic"] = conditional
            sections.extend(["", "A separate descriptive check holds subject and class fixed, so between-person pose variation cannot hide "
                             "a collapse within each condition. These extra diagnostics do not change the pre-locked pass/fail gate. "
                             "Each number below is the median over subject/class groups; raw values are in the conditional-diversity CSV. "
                             "Within-input draw variance is compared with real same-subject/class across-clip variance (ten draws have finite-sample bias).", "",
                             "| Oracle / reference | Conditional pooled diversity ratio | Within-input draw diversity ratio |", "| --- | ---: | ---: |"])
            for name, values in conditional.items():
                sections.append(f"| {name} | {values['median_conditional_diversity_ratio']:.3f} | "
                                f"{values['median_within_input_draw_diversity_ratio']:.3f} |")
            generator_figure(root, rows, split)
            sections.extend(["", f"![Generator quality]({f'generator_{split}_quality.png'})", ""])
            if animate:
                animations(root, split)
            sections.extend(["Fixed-selection animations use the median measured amplitude per class, seed 0, and the first two generated draws. "
                             "They render five palm-to-fingertip vectors and palm orientation, with palm translation fixed. "
                             "They do not show a fully articulated hand. Generated and measured phases are not expected to align.", ""])
            for name in CLASSES:
                if (root / f"{split}_{name}.gif").exists():
                    sections.append(f"- [{name}]({split}_{name}.gif)")
            sections.append("")
    summary["status"] = "complete" if complete else "in_progress"
    if complete:
        test = summary["generators"]["test"]
        true, eeg_motion, subject = (test[k] for k in KINDS)
        passed = sum(true["extended_pass_per_seed"])
        interpretation = (
            f"Across three independently retrained models, test four-class motion consistency is "
            f"{true['four_class_macro_mean']*100:.2f} ± {true['four_class_macro_std']*100:.2f}% with true class and subject, "
            f"{eeg_motion['four_class_macro_mean']*100:.2f} ± {eeg_motion['four_class_macro_std']*100:.2f}% with the decoded EEG belief and subject, "
            f"and {subject['four_class_macro_mean']*100:.2f}% with subject alone (25% four-class chance). "
            f"The true-label oracle passes the locked extended quality gate in {passed}/3 test seeds. "
            "Together with the EEG reproduction, this supports condition decoding as the main measured limitation of this fixed pipeline. "
            "It does not show that EEG has no information, that no better decoder can exist, or that joint learning improves this model. "
            "The oracle score measures generation given the correct label, not EEG recognition."
        )
        summary["interpretation"] = interpretation
        sections[4:4] = ["## Audit outcome", "", interpretation, ""]
    export_csv(root)
    sections.extend(["## Interpretation and relationship to local work", "",
        "Oracle task consistency is a label-to-motion result and must never be reported as EEG decoding accuracy. "
        "A high oracle class score only establishes that generated clips look class-consistent to the independent real-train motion classifier. "
        "Amplitude, frequency, palm orientation, diversity, and visual artifacts must be considered separately.", "",
        "The generated-motion movement macro uses a four-way motion classifier on movement windows, allowing a rest prediction. "
        "The EEG three-action metric chooses only among movement types. These are different scoring questions. "
        "Sampling labels from a soft EEG belief also differs from taking the EEG classifier's most likely label.", "",
        "The pre-existing local joint-learning ablations investigate whether generator losses improve the encoder. "
        "They use different EEG features, condition inputs, generator architectures, and sampling settings; their scores are not a controlled "
        "comparison against this branch. The local DCT covariance prior is label-only and has no subject token; its selected epoch was zero, "
        "so its strong prior-matching result is not a demonstrated neural-learning gain. "
        "Those historical results remain documented in their own run reports.", "",
        "The generator gates are heuristic: movement macro ≥95%, four-class macro ≥90%, each class's fingertip and palm amplitude "
        "and fingertip diversity ratios in [0.5, 2], and mean movement fingertip/palm frequency error <2 Hz. "
        "One-second clips have 1 Hz frequency resolution. Passing does not prove anatomical realism or exact phase reconstruction.", "",
        "The team's test set has already informed earlier exploration. This is a reproducibility audit, not a fresh confirmatory test. "
        "A clean claim about generalization would need new recordings or a separately locked participant/session split.", "",
        "## Reproduce", "", "```powershell",
        r".\.venv\Scripts\python.exe tools/reproduce_team_final.py baseline",
        r".\.venv\Scripts\python.exe tools/reproduce_team_final.py train --seed 0",
        r".\.venv\Scripts\python.exe tools/reproduce_team_final.py train --seed 1",
        r".\.venv\Scripts\python.exe tools/reproduce_team_final.py train --seed 2",
        r".\.venv\Scripts\python.exe tools/audit_team_generator.py generate --split val",
        r".\.venv\Scripts\python.exe tools/audit_team_generator.py generate --split test",
        r".\.venv\Scripts\python.exe tools/team_final_report.py --animate",
        r".\.venv\Scripts\python.exe tools/sample_team_final.py --subjects 1 --labels 0 1 2 3",
        "```", "", "Inputs, package versions, and source hashes are in `manifest.json`. "
        "Per-model training settings and checkpoint hashes are preserved in each retrained run. "
        "Machine-readable tables are `per_model_metrics.csv` and `per_class_metrics.csv`. "
        "The pinned worktree must stay at the specified clean commit. Existing trained checkpoints are protected against accidental overwrite.", ""])
    write_json(root / "summary.json", summary)
    (root / "REPORT.md").write_text("\n".join(sections), encoding="utf-8")
    print("Report status:", summary["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN / "artifacts")
    parser.add_argument("--animate", action="store_true")
    args = parser.parse_args()
    report(args.out, args.animate)

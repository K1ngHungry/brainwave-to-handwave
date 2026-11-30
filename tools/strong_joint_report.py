"""Report fixed inference changes separately from gap-safe joint learning."""

import csv
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from strong_joint_common import OUT, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_interval(folders, mode, draws=4000):
    correctness = {"A": [], mode: []}
    for folder in folders:
        for name in correctness:
            with np.load(folder / name / "encoder_predictions.npz") as data:
                probability, label, subject = (data[k] for k in ("probability", "label", "subject"))
                correctness[name].append((probability[:, 1:].argmax(1) + 1 == label).astype(float))
    delta = np.mean(correctness[mode], axis=0) - np.mean(correctness["A"], axis=0)
    groups = [np.flatnonzero(subject == s) for s in np.unique(subject)]
    rng = np.random.default_rng(400)
    values = []
    for _ in range(draws):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        values.append(np.mean([delta[rows][label[rows] == c].mean() for c in range(1, 4)]))
    return np.quantile(values, [.025, .975]).tolist()


def percentage(values):
    v = np.array(values) * 100
    return f"{v.mean():.2f}%" if len(v) == 1 else f"{v.mean():.2f} ± {v.std(ddof=1):.2f}%"


def conditional_diversity(folders):
    with np.load(OUT / "development/pairs.npz") as data:
        real = data["y"][data["rep"] == 6, :, :15]
    rows = []
    for folder in folders:
        for mode in ("A", "B", "C"):
            with np.load(folder / mode / "motion_predictions.npz") as data:
                fake, labels, subjects = (data[k] for k in ("oracle", "label", "subject"))
            for subject in np.unique(subjects):
                for label in range(4):
                    keep = (subjects == subject) & (labels == label)
                    denominator = max(float(real[keep].var(axis=0).mean()), 1e-12)
                    rows.append({"seed": folder.name, "mode": mode, "subject": int(subject), "label": label,
                        "pooled_ratio": float(fake[keep, :, :, :15].reshape(-1, 30, 15).var(axis=0).mean()) / denominator,
                        "within_input_draw_ratio": float(fake[keep, :, :, :15].var(axis=1).mean()) / denominator})
    with (OUT / "conditional_diversity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {mode: {key: float(np.median([r[key] for r in rows if r["mode"] == mode]))
                   for key in ("pooled_ratio", "within_input_draw_ratio")} for mode in ("A", "B", "C")}


def main():
    inference = read(OUT / "inference/results.json")
    lines = ["# Strong-generator inference and joint-learning follow-up", "",
        "## Fixed inference comparison", "",
        "Three existing generators were held fixed. Validation selected argmax before the historical test comparison. "
        "Only categorical label selection changes; within-class motion draws remain stochastic.", "",
        "| Historical test policy | Four-class motion consistency | Rest false movement | Rest amplitude ratio |",
        "| --- | ---: | ---: | ---: |"]
    for method in ("sample", "argmax"):
        row = inference["test"][method]
        lines.append(f"| {method} | {row['four_class']['mean']*100:.2f} ± {row['four_class']['std']*100:.2f}% | "
                     f"{row['rest_false_move']['mean']*100:.2f}% | {row['rest_amplitude']['mean']:.3f} |")
    lines += ["", "This is an inference-policy effect, not an EEG-learning or joint-learning gain. "
        "The benefit is largely improved rest handling. Validation movement macro changes from "
        f"{inference['val']['sample']['movement_macro']['mean']*100:.2f}% to "
        f"{inference['val']['argmax']['movement_macro']['mean']*100:.2f}%; the action problem remains. "
        "[Full comparison and paired intervals](inference/REPORT.md).", "",
        "## Controlled joint protocol", "",
        "Train repetitions 1–4, exclude 5 as a temporal gap, validate on 6. Repetitions 7–8 are absent from joint training "
        "and model selection. Generator pretraining and actual input/motion normalization follow this split. "
        "The encoder consumes 192 log-power features covering six bands in 1–45 Hz, with a trainable per-subject two-stage "
        "linear decoder and zero-initialized shared nonlinear residual. Legacy 8–30 Hz waveform arrays retained for upstream "
        "archive shape checks are never supplied to the learned models.", "",
        "| Arm | Encoder supervision | Generator |", "| --- | --- | --- |",
        "| A | Classification | Frozen |", "| B | Classification + generation loss | Frozen, with gradients through to encoder |",
        "| C | Classification + generation loss | Joint updates plus true-label generation anchor |", "",
        "All arms share the same warmed encoder, 45,000-step pretrained generator, training budget, minibatches, and evaluation noise "
        "within each seed. Categorical choices use one-hot forward / relaxed backward gradients, with a separate RNG. "
        "Primary selection maximizes pure-three-action EEG balanced accuracy while guarding four-class and rest/movement accuracy. "
        "C also guards oracle physical quality and class consistency. Epoch zero is eligible.", "",
        "The pilot expansion screen requires at least +2 percentage points in EEG three-action accuracy for B or C over A, "
        "four-class and rest/movement no more than 1 point below A, and generator quality retained. "
        "This is a development screen, not statistical significance.", ""]
    folders = sorted(p for p in (OUT / "pilot").glob("seed-*") if (p / "results.json").exists())
    if not folders:
        lines += ["## Status", "", "Gap-safe generator pretraining / pilot is running.", ""]
        (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
        return
    results = [read(p / "results.json") for p in folders]
    summary = {"inference": inference, "seeds": [r["seed"] for r in results], "pilot": results[0], "modes": {}}
    lines += ["## Development validation results", "",
        "| Arm | EEG three actions | EEG four classes | EEG rest / movement | Generated four-class consistency | Oracle four-class consistency |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    csv_rows = []
    for mode in ("A", "B", "C"):
        own = [r["modes"][mode] for r in results]
        summary["modes"][mode] = own
        lines.append(f"| {mode} | {percentage([r['eeg']['actions'] for r in own])} | "
            f"{percentage([r['eeg']['conditions'] for r in own])} | {percentage([r['eeg']['rest_vs_movement'] for r in own])} | "
            f"{percentage([r['generation']['scores']['task_macro_accuracy'] for r in own])} | "
            f"{percentage([r['oracle']['scores']['task_macro_accuracy'] for r in own])} |")
        for seed_result, row in zip(results, own):
            csv_rows.append({"seed": seed_result["seed"], "mode": mode, "selected_epoch": row["selected_epoch"],
                "eeg_actions": row["eeg"]["actions"], "eeg_four_classes": row["eeg"]["conditions"],
                "eeg_rest_movement": row["eeg"]["rest_vs_movement"],
                "generation_four_classes": row["generation"]["scores"]["task_macro_accuracy"],
                "rest_false_move_rate": row["generation"]["rest_false_move_rate"],
                "oracle_four_classes": row["oracle"]["scores"]["task_macro_accuracy"]})
    lines += ["", "EEG three-action accuracy chooses only among movement types; generated-motion consistency uses a four-way "
        "motion classifier. These are different endpoints. The earlier inference comparison uses a different split and is not "
        "a controlled comparison against this table. All joint results here are development validation.", ""]
    for mode in ("B", "C"):
        interval = paired_interval(folders, mode)
        summary[f"{mode}_minus_A_actions_ci95"] = interval
        lines.append(f"- {mode} minus A EEG actions: paired participant-bootstrap 95% interval "
                     f"{interval[0]*100:+.2f} to {interval[1]*100:+.2f} percentage points.")
    expansion = results[0]["expand_modes"]
    if not expansion:
        summary["status"] = "pilot_complete_no_expansion"
        lines += ["", "No pilot arm meets the predeclared expansion screen. Three-seed expansion was not run. "
                  "This pilot establishes no reliable joint-learning gain; it does not establish that every joint method fails.", ""]
    elif len(results) < 3:
        summary["status"] = "expansion_in_progress"
        lines += ["", f"Pilot expansion screen passed for {expansion}; additional seeds are pending.", ""]
    else:
        summary["status"] = "three_seed_development_complete"
        lines += ["", "Three-seed development replication is complete. All seeds reuse the same validation trials. "
                  "Independent recordings are still required for confirmation.", ""]
    recommended = "A"
    if len(results) >= 3:
        baseline = np.mean([r["modes"]["A"]["eeg"]["actions"] for r in results])
        candidates = []
        for mode in ("B", "C"):
            gain = np.mean([r["modes"][mode]["eeg"]["actions"] for r in results]) - baseline
            stable = summary[f"{mode}_minus_A_actions_ci95"][0] > 0
            guards = all(np.mean([r["modes"][mode]["eeg"][k] - r["modes"]["A"]["eeg"][k] for r in results]) >= -.01
                         for k in ("conditions", "rest_vs_movement"))
            generator_guards = True
            for folder, result in zip(folders, results):
                initial = read(folder / "initial.json")["initial_oracle"]
                selected = result["modes"][mode]["selection_oracle"]
                generator_guards &= all(v for k, v in selected["quality"]["checks"].items()
                                        if k not in ("movement_class", "four_classes"))
                generator_guards &= all(selected["scores"][k] >= initial["scores"][k] - .01
                                        for k in ("task_macro_accuracy", "movement_macro_accuracy"))
            if gain >= .02 and stable and guards and generator_guards:
                candidates.append((gain, mode))
        if candidates:
            recommended = max(candidates)[1]
    selected_folder = next(p for p, r in zip(folders, results) if r["seed"] == 0)
    temporary = OUT / "recommended_model.tmp.pt"
    shutil.copyfile(selected_folder / recommended / "model.pt", temporary)
    temporary.replace(OUT / "recommended_model.pt")
    recommendation = {"mode": recommended, "seed": 0, "source": str(selected_folder / recommended / "model.pt"),
        "rule": "A unless >=3 seeds, mean EEG action gain >=2 pp, positive participant-bootstrap lower bound, EEG and generator endpoints guarded; fixed seed 0 for export"}
    write_json(OUT / "recommendation.json", recommendation)
    summary["recommendation"] = recommendation
    with np.load(OUT / "development/pairs.npz") as data:
        demo_rows = [int(np.flatnonzero((data["rep"] == 6) & (data["subject"] == 1) & (data["label"] == c))[0]) for c in range(4)]
    with np.load(OUT / "development/band_power.npz") as data:
        np.savez_compressed(OUT / "demonstration_eeg.npz", log_power=data["log_power"][demo_rows],
                            subject=data["subject"][demo_rows], start_s=data["start_s"][demo_rows], bands=data["bands"])
    write_json(OUT / "demonstration_selection.json", {"development_rows": demo_rows,
        "selection": "first validation EEG window for each true class of participant 1; labels used only to select coverage, never supplied to sampler",
        "true_classes_for_review_only": [0, 1, 2, 3]})
    lines += ["## Reusable model", "", f"Recommended arm: **{recommended}**, fixed seed 0. "
        "The classification baseline A remains the default unless three-seed evidence meets the declared effect, interval and endpoint criteria. "
        "This avoids promoting a joint model from one favorable pilot seed. "
        "[Packaged checkpoint](recommended_model.pt) and [selection record](recommendation.json).", "",
        "The sampler reads only six-band EEG features and participant IDs, with no target motion or true labels:", "",
        "```powershell", r".\.venv\Scripts\python.exe tools/sample_strong_joint.py --power runs/motion-joint-strong/demonstration_eeg.npz --rows 0 1 2 3 --out runs/motion-joint-strong/joint_sample.npz",
        "```", ""]
    lines += ["## Selection and EEG controls", ""]
    for result in results:
        for mode in ("A", "B", "C"):
            row = result["modes"][mode]
            lines.append(f"- Seed {result['seed']} {mode}: selected epoch {row['selected_epoch']}; "
                f"matched generation {row['generation']['scores']['task_macro_accuracy']*100:.2f}%, "
                f"shuffled within participant {row['shuffled']['scores']['task_macro_accuracy']*100:.2f}%, "
                f"subject only {row['subject_only']['scores']['task_macro_accuracy']*100:.2f}%.")
    diversity = conditional_diversity(folders)
    summary["conditional_diversity"] = diversity
    lines += ["", "An additional descriptive diagnostic holds participant and class fixed, preventing between-person pose differences "
        "from hiding collapse. Values below are median ratios over participant/class groups in standardized fingertip features. "
        "They do not change the predeclared selection gates. Full groups are saved in conditional_diversity.csv.", "",
        "| Arm | Oracle pooled conditional diversity / real | Within-input draw diversity / real conditional variance |",
        "| --- | ---: | ---: |"]
    for mode, row in diversity.items():
        lines.append(f"| {mode} | {row['pooled_ratio']:.3f} | {row['within_input_draw_ratio']:.3f} |")
    lines += ["", "Generation-only gradient checks are saved in each seed's initial.json. A/B must leave G unchanged; C must "
        "update G during training. A selected epoch zero is reported as a no-gain outcome. Model checkpoints and encoder/motion "
        "predictions are saved under pilot/seed-N/A, B, C. Protocol files preserve input, source and code hashes.", ""]
    if results[0]["modes"]["C"]["selected_epoch"] == 0:
        lines += ["C's selected epoch is zero: joint training took place, but its updated checkpoints did not meet the combined "
            "selection requirements. A higher unconstrained action score is not counted when rest/movement accuracy or generator "
            "class consistency falls below its guard. The selected C model therefore does not demonstrate a learned benefit.", ""]
    with (OUT / "joint_validation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for i, mode in enumerate(("A", "B", "C")):
        for ax, values in zip(axes, ([r['modes'][mode]['eeg']['actions']*100 for r in results],
                                     [r['modes'][mode]['generation']['scores']['task_macro_accuracy']*100 for r in results])):
            ax.bar(i, np.mean(values), color=("#607d8b", "#1976d2", "#43a047")[i])
            ax.scatter(np.full(len(values), i), values, color="#222", zorder=3)
    for ax, title in zip(axes, ("EEG three-action balanced accuracy", "EEG-generated four-class consistency")):
        ax.set(xticks=range(3), xticklabels=["A: CE", "B: frozen G", "C: joint"], ylabel="%", title=title)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Development only: train 1–4 / gap 5 / validation 6")
    fig.savefig(OUT / "joint_validation.png", dpi=170)
    plt.close(fig)
    lines += ["![Validation comparisons](joint_validation.png)", ""]
    write_json(OUT / "summary.json", summary)
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Report status:", summary["status"], flush=True)


if __name__ == "__main__":
    main()

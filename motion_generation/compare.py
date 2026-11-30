"""Compare the EEG, unconditioned, and true-label diffusion models on the test set.

Reads <run-dir>/<condition>/metrics.json, written by `experiment evaluate`, and writes <run-dir>/comparison.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_COMPARE_DIR = Path("runs/diffusion")
# Each condition at the guidance it is meant to be used with. "none" gives the same output at every weight.
CONDITIONS = (("eeg", "EEG", 1.0), ("none", "unconditioned", 0.0), ("label", "true label", 1.0))
SETTINGS = ("test_windows", "seed", "ddim_steps", "diffusion_samples_per_window")


def movement_mean(scores, group, key):
    values = [c[group][key] for name, c in scores["by_class"].items() if name != "rest"]
    return float(np.mean(values))


def row(name, guidance, scores):
    return {
        "model": name, "w": guidance,
        "task": scores["task_accuracy"],
        "movement": scores["movement_macro_accuracy"],
        "rest_vs_move": scores["rest_vs_movement_accuracy"],
        "finger_amp": movement_mean(scores, "joints_m", "amplitude_ratio"),
        "palm_amp": movement_mean(scores, "palm_orientation_rad", "amplitude_ratio"),
        "freq_err": movement_mean(scores, "joints_m", "dominant_frequency_mae_hz"),
    }


def real_row(scores):
    moves = [c["real_task_accuracy"] for name, c in scores["by_class"].items() if name != "rest"]
    return {"model": "real clips (ceiling)", "w": None, "task": scores["real_task_accuracy"],
            "movement": float(np.mean(moves)), "rest_vs_move": None, "finger_amp": 1.0, "palm_amp": 1.0,
            "freq_err": 0.0}


def table(rows):
    header = ("| model | w | task acc (4-class) | movement acc | rest vs move | finger amp ratio | palm amp ratio "
              "| freq error (Hz) |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    def cell(value, digits=2):
        return "—" if value is None else f"{value:.{digits}f}"

    lines = []
    for r in rows:
        weight = "—" if r["w"] is None else f"{r['w']:g}"
        lines.append(f"| {r['model']} | {weight} | {cell(r['task'])} | {cell(r['movement'])} "
                     f"| {cell(r['rest_vs_move'])} | {cell(r['finger_amp'])} | {cell(r['palm_amp'])} "
                     f"| {cell(r['freq_err'], 1)} |")
    return "\n".join([header, *lines])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_COMPARE_DIR)
    args = parser.parse_args()

    metrics, missing = {}, []
    for condition, _, _ in CONDITIONS:
        path = args.run_dir / condition / "metrics.json"
        if path.exists():
            metrics[condition] = json.loads(path.read_text(encoding="utf-8"))
        else:
            missing.append(path)
    if not metrics:
        parser.exit(2, f"No metrics found under {args.run_dir}. Run `experiment evaluate` for each condition.\n")

    settings = {name: {key: m.get(key) for key in SETTINGS} for name, m in metrics.items()}
    if len({json.dumps(s, sort_keys=True) for s in settings.values()}) > 1:
        parser.exit(2, f"The conditions were evaluated with different settings: {settings}\n")
    for name, m in metrics.items():
        if m.get("diffusion_condition", "eeg") != name:
            parser.exit(2, f"{name}/metrics.json was evaluated from a {m.get('diffusion_condition')} checkpoint\n")

    reference = next(iter(metrics.values()))
    rows = [real_row(reference["regression"])]
    if "eeg" in metrics:
        rows.append(row("regression (EEG)", None, metrics["eeg"]["regression"]))
    for condition, name, guidance in CONDITIONS:
        if condition not in metrics:
            continue
        scores = metrics[condition]["diffusion"].get(str(float(guidance)))
        if scores is None:
            parser.exit(2, f"{condition}/metrics.json has no guidance {guidance:g}; evaluate with --guidance {guidance:g}\n")
        rows.append(row(f"diffusion: {name}", guidance, scores))

    s = next(iter(settings.values()))
    note = (f"Test reps 7–8, {s['test_windows']} windows, {s['diffusion_samples_per_window']} draws per window, "
            f"{s['ddim_steps']} DDIM steps, seed {s['seed']}. Accuracies come from a motion classifier trained on "
            "real training clips. Amplitude ratios and frequency error average the three movement classes; "
            "a ratio of 1 matches real motion.")
    text = f"# Diffusion conditions\n\n{table(rows)}\n\n{note}\n"
    if missing:
        text += "\nMissing: " + ", ".join(str(p) for p in missing) + "\n"
    out = args.run_dir / "comparison.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

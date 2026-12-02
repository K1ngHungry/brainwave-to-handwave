"""Figures and tables of the final executive summary, from the saved results.

Run from the project root, after the analyses that write the results:

    uv run python -m motion_generation.eeg_limits      # runs/eeg-limits/results.json
    uv run python -m motion_generation.oracle          # runs/oracle/results.json
    # runs/diffusion/{eeg,none,label}[-seed1,-seed2]/metrics.json and label/sample_<action>.npz:
    # see "Comparing conditions" in motion_generation/README.md
    # runs/diffusion/label[-seed1,-seed2]/regression_label.{json,pt}: motion_generation/true_condition_regression.py
    uv run python write-ups/executive_summary/make_assets.py
"""

import json
import sys
from glob import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))  # the project root, for the motion_generation package
FIGURES, TABLES = HERE / "figures", HERE / "tables"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#6b6a66", "#dddcd7"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelcolor": INK, "text.color": INK,
    "legend.frameon": False, "legend.fontsize": 6.5, "pdf.fonttype": 42, "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})

limits = json.loads(Path("runs/eeg-limits/results.json").read_text())
oracle = json.loads(Path("runs/oracle/results.json").read_text())
SEEDS = oracle["seeds"]
DIFFUSION = Path("runs/diffusion")
ACTIONS = (("open_close", "fingers", "Open/close", "fingertip motion (cm)"),
           ("wrist_rotation", "palm", "Wrist rotation", "palm rotation (deg)"),
           ("finger_tapping", "fingers", "Finger tapping", "fingertip motion (cm)"))


def runs(pattern, name="metrics.json"):
    return [json.loads(Path(d, name).read_text()) for d in sorted(glob(pattern)) if Path(d, name).is_file()]


def mean(entries, key, get=lambda e: e):
    return float(np.mean([get(e)[key] for e in entries]))


# ---------------------------------------------------------------- Figure: what the EEG holds
def _panel_information(ax, letter):
    # (a) how many bits about the condition each signal carries
    info = limits["information"]
    rows = [("Rest vs.\nmovement", "rest_vs_movement"), ("Which\naction", "actions")]
    for y, (name, key) in enumerate(rows):
        available = info["belief"][key]["entropy"]
        ax.barh(y, available, height=0.74, color="none", edgecolor=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
        for offset, source, color in ((-0.18, "hand_motion", MUTED), (0.18, "belief", BLUE)):
            value, error = info[source][key]["bits"], info[source][key]["se"]
            ax.barh(y + offset, max(value, 0), height=0.3, color=color, xerr=error, error_kw={"lw": 0.6, "ecolor": INK})
            ax.text(max(value, 0) + error + 0.04, y + offset, f"{value:.2f}", va="center", fontsize=6.5)
        ax.text(available, y - 0.4, f"of {available:.2f}", ha="right", va="bottom", fontsize=6, color=MUTED)
    ax.set_yticks(range(2), [name for name, _ in rows])
    ax.set_ylim(2.15, -0.8)
    ax.set_xlim(0, 2.0)
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.set_xlabel("information (bits)")
    ax.text(0.99, 0.02, "gray: hand motion\nblue: EEG", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
    ax.set_title(f"({letter}) Information about the condition")
    ax.tick_params(axis="y", length=0)


def _panel_participants(ax, letter):
    # (b) per participant
    per = limits["decoding"]["belief"]["per_subject"]
    order = sorted(per, key=lambda s: -per[s]["rest_vs_movement"])
    x = np.arange(len(order))
    for key, color, marker, label, chance in (("rest_vs_movement", BLUE, "o", "rest vs. movement", 50),
                                              ("actions", ORANGE, "s", "which action", 100 / 3)):
        ax.axhline(chance, color=color, linewidth=0.6, linestyle=(0, (3, 2)), alpha=0.7)
        ax.plot(x, [100 * per[s][key] for s in order], marker=marker, markersize=3.6, linestyle="none", color=color,
                label=label, markeredgecolor="white", markeredgewidth=0.4)
    ax.set_xticks(x, [f"P{s}\n{limits['channels'][s]['live']}" for s in order])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("test accuracy (%)")
    ax.set_xlabel("participant, with working electrodes of 32", labelpad=1)
    ax.legend(loc="lower center", ncol=2, handletextpad=0.1, borderpad=0, columnspacing=0.8, bbox_to_anchor=(0.5, -0.01))
    ax.set_title(f"({letter}) Decoding by participant")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _panel_learning(ax, letter):
    # (c) learning curve
    curve = limits["learning_curve"]
    ks = sorted(curve, key=int)
    for key, color, label, chance in (("rest_vs_movement", BLUE, "rest vs. movement", 50),
                                      ("actions", ORANGE, "which action", 100 / 3)):
        values = np.array([100 * curve[k][key] for k in ks])
        spread = np.array([100 * np.std([run[key] for run in curve[k]["runs"]]) for k in ks])
        ax.axhline(chance, color=color, linewidth=0.6, linestyle=(0, (3, 2)), alpha=0.7)
        ax.fill_between(range(1, 6), values - spread, values + spread, color=color, alpha=0.15, linewidth=0)
        ax.plot(range(1, 6), values, color=color, linewidth=1.3, marker="o", markersize=3, markeredgecolor="white",
                markeredgewidth=0.4)
        ax.text(5.08, values[-1], f"{values[-1]:.0f}", va="center", fontsize=6.5)
        ax.text(5.0, values[-1] - 3.5, label, va="top", ha="right", fontsize=6.5)
    ax.set_xlim(0.8, 5.6)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(25, 85)
    ax.set_xlabel("training repetitions")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"({letter}) More data")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


EEG_PANELS = {"information": (_panel_information, 1.05), "participants": (_panel_participants, 1.5),
              "learning": (_panel_learning, 0.95)}


def figure_eeg(out=None, size=(7.0, 1.7), panels=("information", "participants", "learning")):
    """`out`, `size` (inches) and `panels` let the poster build a narrower copy, in which the same fonts print larger."""
    fig, axes = plt.subplots(1, len(panels), figsize=size,
                             gridspec_kw={"width_ratios": [EEG_PANELS[name][1] for name in panels]})
    for ax, name, letter in zip(axes, panels, "abc"):
        EEG_PANELS[name][0](ax, letter)
    fig.tight_layout(pad=0.3, w_pad=0.9)
    fig.savefig(out or FIGURES / "eeg_limits.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure: the generator given the true condition
def movement(clip, kind, measured):
    """Fingertip positions in cm, or palm rotation in degrees, relative to the measured clip.

    Every clip of a window uses the same reference (the measured clip's first palm orientation and its
    average over time), so a constant offset between a generated clip and the measured one stays visible.
    """
    def values(motion):
        if kind == "palm":
            start = Rotation.from_quat(measured[0, 15:] / np.linalg.norm(measured[0, 15:]))
            quaternion = motion[:, 15:] / np.linalg.norm(motion[:, 15:], axis=1, keepdims=True)
            return np.degrees((start.inv() * Rotation.from_quat(quaternion)).as_rotvec())
        return 100 * motion[:, :15]

    return values(clip) - values(measured).mean(axis=0)


def true_condition_regression(sample):
    """The clip that regression given the true condition alone predicts for a sample's window, in physical units."""
    import torch
    from motion_generation.data import CLASS_NAMES
    from motion_generation.models import MotionRegressor

    model = MotionRegressor(len(CLASS_NAMES))
    model.load_state_dict(torch.load(DIFFUSION / "label" / "regression_label.pt", weights_only=True))
    scale = torch.load(DIFFUSION / "label" / "models.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        clip = model(torch.eye(len(CLASS_NAMES))[[int(sample["label"])]])[0].numpy()
    return clip * scale["motion_scale"].numpy() + scale["motion_mean"].numpy()


def figure_generator(out=None, size=(7.0, 1.6)):
    fig, axes = plt.subplots(1, 3, figsize=size)
    time = np.arange(30) / 30
    for i, (ax, (action, kind, title, unit)) in enumerate(zip(axes, ACTIONS)):
        sample = np.load(DIFFUSION / "label" / f"sample_{action}.npz")
        assert list(sample["guidance"]) == [1.0], "export the samples with --guidance 1"
        # Project every clip on the main axis of the measured one.
        measured = sample["target"]
        axis = np.linalg.svd(movement(measured, kind, measured), full_matrices=False)[2][0]
        for d, draw in enumerate(sample["diffusion"][0][:3]):
            ax.plot(time, movement(draw, kind, measured) @ axis, color=BLUE, linewidth=0.9, alpha=0.85,
                    label="diffusion (3 draws)" if d == 0 else None)
        ax.plot(time, movement(true_condition_regression(sample), kind, measured) @ axis, color=ORANGE, linewidth=1.4, label="regression")
        ax.plot(time, movement(measured, kind, measured) @ axis, color=INK, linewidth=1.4, label="measured")
        ax.set_title(f"({'abc'[i]}) {title}")
        ax.set_xlabel("time (s)")
        ax.set_ylabel(unit, labelpad=1)
        ax.set_xticks([0, 0.5, 1])
        ax.axhline(0, color=GRID, linewidth=0.5, zorder=0)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), handlelength=1.2, labelspacing=0.15, borderpad=0, ncol=1)
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low, high + 0.8 * (high - low))

    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(out or FIGURES / "generator.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Tables
def pct(value, error=None):
    return f"{100 * value:.1f}" + (f"{{\\scriptsize\\,$\\pm$\\,{100 * error:.1f}}}" if error is not None else "")


def amplitude(entries, get, condition, part):
    return float(np.mean([get(e)["by_class"][condition][part]["amplitude_ratio"] for e in entries]))


def motion_row(name, entries, get):
    return (f"{name} & {pct(mean(entries, 'task_macro_accuracy', get))} & {pct(mean(entries, 'rest_vs_movement_accuracy', get))} & "
            f"{mean(entries, 'energy_score', get):.2f} & {mean(entries, 'mse_mean', get):.2f} & {mean(entries, 'mse_best', get):.2f} & "
            f"{amplitude(entries, get, 'open_close', 'joints_m'):.2f} & "
            f"{amplitude(entries, get, 'wrist_rotation', 'palm_orientation_rad'):.2f} & "
            f"{amplitude(entries, get, 'finger_tapping', 'joints_m'):.2f} \\\\")


def table_generator():
    """E1. First block: the denoiser conditioned on the condition alone. Second: with a participant code."""
    eeg = runs(str(DIFFUSION / "eeg"))
    none = runs(str(DIFFUSION / "none*"))
    label = runs(str(DIFFUSION / "label*"))
    assert len(none) == len(label) == len(runs(str(DIFFUSION / "label*"), "regression_label.json")) == 3, \
        "expected three seeds of the unconditioned and true-condition models"
    real = limits["decoding"]["hand_motion"]["accuracy"]

    def header(text):
        return f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{text}}}}} \\\\"

    rows = [f"Real test clips & {pct(real['conditions'])} & {pct(real['rest_vs_movement'])} & -- & -- & -- & 1.00 & 1.00 & 1.00 \\\\",
            "\\midrule", header("Generator is given the condition only"),
            motion_row("Regression, EEG features", eeg, lambda r: r["regression"]),
            motion_row("Diffusion, EEG features", eeg, lambda r: r["diffusion"]["1.0"]),
            motion_row("Diffusion, no condition", none, lambda r: r["diffusion"]["0.0"]),
            motion_row("Regression, true condition", runs(str(DIFFUSION / "label*"), "regression_label.json"),
                       lambda r: r["regression"]),
            motion_row("Diffusion, true condition", label, lambda r: r["diffusion"]["1.0"]),
            motion_row("Diffusion, true condition, $w{=}2$", label, lambda r: r["diffusion"]["2.0"]),
            "\\midrule", header("Generator is given the true condition and the participant"),
            motion_row("Regression", SEEDS, lambda s: s["regression_true"]),
            motion_row("Diffusion", SEEDS, lambda s: s["diffusion_true"]["1.0"]),
            motion_row("Ten real clips, same participant and condition", SEEDS, lambda s: s["real_same_condition"]),
            motion_row("Ten real clips, same participant, any condition", SEEDS, lambda s: s["real_any_condition"])]
    (TABLES / "generator.tex").write_text("\n".join(rows) + "\n")
    spread = np.std([r["diffusion"]["1.0"]["task_macro_accuracy"] for r in label], ddof=1)
    print(f"true condition, w=1: four-condition consistency std over seeds {100 * spread:.1f}")


def table_decoding():
    d = limits["decoding"]
    info = limits["information"]
    rows = []
    for name, key in (("Hand motion", "hand_motion"), ("EEG, our decoder", "belief"), ("EEG, two-stage", "two_stage")):
        a, se = d[key]["accuracy"], d[key]["se"]
        bits = info[key]["conditions"]
        rows.append(f"{name} & {pct(a['rest_vs_movement'], se['rest_vs_movement'])} & {pct(a['actions'], se['actions'])} & "
                    f"{pct(a['conditions'], se['conditions'])} & {bits['bits']:.2f}{{\\scriptsize\\,$\\pm$\\,{bits['se']:.2f}}} \\\\")
    m = d["midway_eegnet_features"]
    rows.append(f"EEG, midway features & {pct(m['rest_vs_movement'])} & -- & {pct(m['conditions'])} & -- \\\\")
    rows.append(f"Chance & 50.0 & 33.3 & 25.0 & 0 of {info['belief']['conditions']['entropy']:.2f} \\\\")
    (TABLES / "decoding.tex").write_text("\n".join(rows) + "\n")


def table_generation():
    """E2: the final model, conditioned on the decoder's probabilities and a participant code."""
    midway = runs("runs/motion-midway-3label")
    belief = runs("runs/motion-belief") + runs("runs/motion-belief-seed*")
    shuffled = runs("runs/motion-belief", "metrics_shuffled.json") + runs("runs/motion-belief-seed*", "metrics_shuffled.json")
    label = runs("runs/motion-belief-label") + runs("runs/motion-belief-label-seed*")
    argmax = runs("runs/motion-belief-label", "metrics_argmax.json") + runs("runs/motion-belief-label-seed*", "metrics_argmax.json")
    assert len(belief) == len(shuffled) == len(label) == len(argmax) == 3

    def row(name, entries, get):
        return (f"{name} & {pct(mean(entries, 'rest_vs_movement_accuracy', get))} & {pct(mean(entries, 'task_macro_accuracy', get))} & "
                f"{mean(entries, 'energy_score', get):.2f} & {mean(entries, 'mse_mean', get):.2f} & {mean(entries, 'mse_best', get):.2f} \\\\")

    rows = [row("Midway features, $w{=}1$", midway, lambda r: r["diffusion"]["1.0"]), "\\midrule",
            row("Regression", belief, lambda r: r["regression"])]
    rows += [row(f"Diffusion, $w{{=}}{w}$" + (" (no EEG)" if w == 0 else ""), belief, lambda r, w=w: r["diffusion"][f"{w}.0"])
             for w in range(4)]
    rows += [row("Shuffled EEG, $w{=}1$", shuffled, lambda r: r["diffusion"]["1.0"]), "\\midrule",
             row("Sampled condition", label, lambda r: r["diffusion"]["1.5"]),
             row("Most likely condition", argmax, lambda r: r["diffusion"]["1.5"])]
    (TABLES / "generation.tex").write_text("\n".join(rows) + "\n")


def table_subjects():
    per, ts = limits["decoding"]["belief"]["per_subject"], limits["decoding"]["two_stage"]["per_subject"]
    rows = []
    for s in sorted(per, key=int):
        ch, eff, img = limits["channels"][s], limits["effects"][s], limits["imagery"]["per_subject"][s]
        left = "--" if eff["mid_band_left_central"] is None else f"{eff['mid_band_left_central']:+.2f}"
        bands = eff["move_minus_rest_by_band"]
        rows.append(f"{s} & {ch['live']} & {ch['live_left_central']} & {pct(per[s]['rest_vs_movement'])} & {pct(per[s]['actions'])} & "
                    f"{pct(ts[s]['rest_vs_movement'])} & {pct(ts[s]['actions'])} & "
                    f"{limits['information']['belief_per_subject'][s]:+.2f} & {np.mean(bands[:2]):+.2f} & {np.mean(bands[2:5]):+.2f} & {left} & "
                    f"{eff['wrist_minus_tapping_low']:+.2f} & {100 * img[0]:.0f} / {100 * img[1]:.0f} \\\\")
    (TABLES / "subjects.tex").write_text("\n".join(rows) + "\n")


def table_bands():
    rows = [f"{name} Hz & {pct(v['rest_vs_movement'])} & {pct(v['actions'])} \\\\" for name, v in limits["bands"].items()]
    (TABLES / "bands.tex").write_text("\n".join(rows) + "\n")
    names = {"rest": "rest", "open_close": "open/close", "wrist_rotation": "wrist", "finger_tapping": "tapping"}
    rows = []
    for pair, value in limits["pairs"].items():
        a, b = pair.split(" vs ")
        rows.append(f"{names[a]} vs. {names[b]} & {pct(value)} \\\\")
    (TABLES / "pairs.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    figure_eeg()
    figure_generator()
    table_generator()
    table_decoding()
    table_generation()
    table_subjects()
    table_bands()
    for path in sorted(TABLES.glob("*.tex")):
        print(f"--- {path.name}\n{path.read_text()}", end="")

"""Figures and tables of the final executive summary, from the saved results.

Run from the project root, after the analyses that write the results:

    uv run python -m motion_generation.eeg_limits      # runs/eeg-limits/results.json
    uv run python -m motion_generation.oracle          # runs/oracle/results.json, clips.npz
    uv run python write-ups/executive_summary_claude_oneshot/make_assets.py
"""

import json
from glob import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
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
clips = np.load("runs/oracle/clips.npz")
SEEDS = oracle["seeds"]


def runs(pattern, name="metrics.json"):
    return [json.loads(Path(d, name).read_text()) for d in sorted(glob(pattern)) if Path(d, name).is_file()]


def mean(entries, key, get=lambda e: e):
    return float(np.mean([get(e)[key] for e in entries]))


# ---------------------------------------------------------------- Figure: how much the EEG knows
def figure_eeg():
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.7), gridspec_kw={"width_ratios": [1.05, 1.35, 0.9, 1.1]})

    # (a) information budget: how many bits about the condition each signal carries
    ax = axes[0]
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
    ax.set_title("(a) Information about the condition")
    ax.tick_params(axis="y", length=0)

    # (b) per subject
    ax = axes[1]
    per = limits["decoding"]["belief"]["per_subject"]
    order = sorted(per, key=lambda s: -per[s]["rest_vs_movement"])
    x = np.arange(len(order))
    for key, color, marker, label, chance in (("rest_vs_movement", BLUE, "o", "rest vs. movement", 50), ("actions", ORANGE, "s", "which action", 100 / 3)):
        ax.axhline(chance, color=color, linewidth=0.6, linestyle=(0, (3, 2)), alpha=0.7)
        ax.plot(x, [100 * per[s][key] for s in order], marker=marker, markersize=3.6, linestyle="none", color=color, label=label,
                markeredgecolor="white", markeredgewidth=0.4)
    ax.set_xticks(x, [f"S{s}\n{limits['channels'][s]['live']}" for s in order])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("test accuracy (%)")
    ax.set_xlabel("subject, with working electrodes of 32", labelpad=1)
    ax.legend(loc="lower center", ncol=2, handletextpad=0.1, borderpad=0, columnspacing=0.8, bbox_to_anchor=(0.5, -0.01))
    ax.set_title("(b) Decoding by subject")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    # (c) learning curve
    ax = axes[2]
    curve = limits["learning_curve"]
    ks = sorted(curve, key=int)
    for key, color, label, chance in (("rest_vs_movement", BLUE, "rest vs. movement", 50), ("actions", ORANGE, "which action", 100 / 3)):
        values = np.array([100 * curve[k][key] for k in ks])
        spread = np.array([100 * np.std([run[key] for run in curve[k]["runs"]]) for k in ks])
        ax.axhline(chance, color=color, linewidth=0.6, linestyle=(0, (3, 2)), alpha=0.7)
        ax.fill_between(range(1, 6), values - spread, values + spread, color=color, alpha=0.15, linewidth=0)
        ax.plot(range(1, 6), values, color=color, linewidth=1.3, marker="o", markersize=3, markeredgecolor="white", markeredgewidth=0.4)
        ax.text(5.08, values[-1], f"{values[-1]:.0f}", va="center", fontsize=6.5)
        ax.text(5.0, values[-1] - 3.5, label, va="top", ha="right", fontsize=6.5)
    ax.set_xlim(0.8, 5.6)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(25, 85)
    ax.set_xlabel("training repetitions")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("(c) More data")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    # (d) evaluation protocols on EEG and on features without EEG
    ax = axes[3]
    protocols = limits["protocols"]
    names = [("within_repetition", "per-rep.\nnorm."), ("adjacent", "adjacent\nreps."), ("gap", "gap\n(ours)")]
    for i, (key, _) in enumerate(names):
        for offset, source, color in ((-0.2, "eeg", BLUE), (0.2, "no_signal", ORANGE)):
            value = 100 * protocols[key][source]["actions"]
            ax.bar(i + offset, value, width=0.36, color=color)
            ax.text(i + offset, value + 1.4, f"{value:.0f}", ha="center", va="bottom", fontsize=6.5, zorder=3,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
    ax.axhline(100 / 3, color=INK, linewidth=0.6, linestyle=(0, (3, 2)), zorder=2)
    ax.text(3.02, 100 / 3 - 1.0, "chance", ha="right", va="top", fontsize=6, color=MUTED)
    ax.set_xticks(range(3), [label for _, label in names])
    ax.set_xlim(-0.5, 3.05)
    ax.set_ylim(0, 66)
    ax.set_ylabel("three-action accuracy (%)")
    ax.text(0.02, 0.99, "blue: EEG   orange: no EEG", transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
    ax.set_title("(d) Evaluation protocol")
    ax.tick_params(axis="x", length=0)

    fig.tight_layout(pad=0.3, w_pad=0.9)
    fig.savefig(FIGURES / "eeg_limits.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure: the generator given the true condition
def main_axis(clip, kind, reference):
    """Movement of a clip along the main axis of the measured clip: fingertips in cm, palm rotation in degrees."""
    if kind == "palm":
        quaternion = clip[:, 15:] / np.linalg.norm(clip[:, 15:], axis=1, keepdims=True)
        rotation = Rotation.from_quat(quaternion)
        values = np.degrees((rotation[0].inv() * rotation).as_rotvec())
    else:
        values = 100 * clip[:, :15]
    values = values - values.mean(axis=0)
    return values @ reference


def figure_generator():
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    panels = [(1, "fingers", "Open/close", "fingertip motion (cm)"), (2, "palm", "Wrist rotation", "palm rotation (deg)"),
              (3, "fingers", "Finger tapping", "fingertip motion (cm)")]
    time = np.arange(30) / 30
    for ax, (label, kind, title, unit) in zip(axes, panels):
        i = int(np.flatnonzero(clips["label"] == label)[0])
        measured = clips["measured"][i]
        if kind == "palm":
            quaternion = measured[:, 15:] / np.linalg.norm(measured[:, 15:], axis=1, keepdims=True)
            rotation = Rotation.from_quat(quaternion)
            centered = np.degrees((rotation[0].inv() * rotation).as_rotvec())
        else:
            centered = 100 * measured[:, :15]
        centered = centered - centered.mean(axis=0)
        reference = np.linalg.svd(centered, full_matrices=False)[2][0]
        for d, draw in enumerate(clips["diffusion"][i][:3]):
            ax.plot(time, main_axis(draw, kind, reference), color=BLUE, linewidth=0.9, alpha=0.85, label="diffusion (3 draws)" if d == 0 else None)
        ax.plot(time, main_axis(clips["regression"][i], kind, reference), color=ORANGE, linewidth=1.4, label="regression")
        ax.plot(time, main_axis(measured, kind, reference), color=INK, linewidth=1.4, label="measured")
        ax.set_title(f"({'abc'[label - 1]}) {title}")
        ax.set_xlabel("time (s)")
        ax.set_ylabel(unit, labelpad=1)
        ax.set_xticks([0, 0.5, 1])
        ax.axhline(0, color=GRID, linewidth=0.5, zorder=0)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), handlelength=1.2, labelspacing=0.15, borderpad=0, ncol=1)
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low, high + 0.8 * (high - low))

    ax = axes[3]
    accuracies = [float(a) for a in oracle["accuracies"]]
    generated = [100 * mean(SEEDS, "task_accuracy", lambda s, a=a: s["sweep"][str(a)]) for a in accuracies]
    ax.plot([25, 100], [25, 100], color=GRID, linewidth=0.8, zorder=0)
    ax.plot(100 * np.array(accuracies), generated, color=BLUE, linewidth=1.3, marker="o", markersize=3.2, markeredgecolor="white", markeredgewidth=0.4)
    eeg_x = 100 * mean(SEEDS, "eeg_label_accuracy")
    eeg_y = 100 * mean(SEEDS, "task_accuracy", lambda s: s["diffusion_eeg"]["1.0"])
    ax.plot(eeg_x, eeg_y, marker="D", markersize=4.5, color=ORANGE, markeredgecolor="white", markeredgewidth=0.5, linestyle="none")
    ax.annotate("condition\nfrom EEG", (eeg_x, eeg_y), xytext=(eeg_x + 9, eeg_y - 13), fontsize=6.5, ha="left", va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.5, "shrinkA": 0, "shrinkB": 3})
    ax.annotate("true\ncondition", (100, generated[-1]), xytext=(84, generated[-1] - 30), fontsize=6.5, ha="center", va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.5, "shrinkA": 0, "shrinkB": 3})
    ax.set_xlabel("given condition is correct (%)")
    ax.set_ylabel("generated motion matches (%)", labelpad=1)
    ax.set_xlim(20, 104)
    ax.set_ylim(20, 104)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_yticks([25, 50, 75, 100])
    ax.set_title("(d) Motion follows its condition")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(FIGURES / "generator.pdf")
    plt.close(fig)
    return eeg_x, eeg_y, generated


# ---------------------------------------------------------------- Tables
def pct(value, error=None):
    return f"{100 * value:.1f}" + (f"{{\\scriptsize\\,$\\pm$\\,{100 * error:.1f}}}" if error is not None else "")


def table_decoding():
    d = limits["decoding"]
    info = limits["information"]
    rows = []
    for name, key in (("Hand motion", "hand_motion"), ("EEG, belief", "belief"), ("EEG, two-stage", "two_stage")):
        a, se = d[key]["accuracy"], d[key]["se"]
        bits = info[key]["conditions"]
        rows.append(f"{name} & {pct(a['rest_vs_movement'], se['rest_vs_movement'])} & {pct(a['actions'], se['actions'])} & "
                    f"{pct(a['conditions'], se['conditions'])} & {bits['bits']:.2f}{{\\scriptsize\\,$\\pm$\\,{bits['se']:.2f}}} \\\\")
    if "midway_eegnet_features" in d:
        m = d["midway_eegnet_features"]
        rows.append(f"EEG, midway feat. & {pct(m['rest_vs_movement'])} & -- & {pct(m['conditions'])} & -- \\\\")
    c = d["no_signal_control"]
    rows.append(f"No-signal control & {pct(c['rest_vs_movement'])} & {pct(c['actions'])} & {pct(c['conditions'])} & -- \\\\")
    rows.append(f"Chance & 50.0 & 33.3 & 25.0 & 0 of {info['belief']['conditions']['entropy']:.2f} \\\\")
    (TABLES / "decoding.tex").write_text("\n".join(rows) + "\n")


def amplitude(entries, get, condition, part):
    return float(np.mean([get(e)["by_class"][condition][part]["amplitude_ratio"] for e in entries]))


def table_oracle():
    rows = []
    for name, get in (("Regression", lambda s: s["regression_true"]), ("Diffusion", lambda s: s["diffusion_true"]["1.0"]),
                      ("Real clips, same cond.", lambda s: s["real_same_condition"]), ("Diffusion, no cond.", lambda s: s["diffusion_true"]["0.0"]),
                      ("Real clips, any cond.", lambda s: s["real_any_condition"])):
        rows.append(f"{name} & {pct(mean(SEEDS, 'task_macro_accuracy', get))} & {mean(SEEDS, 'energy_score', get):.2f} & "
                    f"{mean(SEEDS, 'mse_mean', get):.2f} & {mean(SEEDS, 'mse_best', get):.2f} & "
                    f"{amplitude(SEEDS, get, 'open_close', 'joints_m'):.2f} & {amplitude(SEEDS, get, 'wrist_rotation', 'palm_orientation_rad'):.2f} & "
                    f"{amplitude(SEEDS, get, 'finger_tapping', 'joints_m'):.2f} \\\\")
        if name.startswith("Real clips, same"):
            rows.append("\\hline")
    (TABLES / "oracle.tex").write_text("\n".join(rows) + "\n")


def table_generation():
    midway = runs("runs/motion-midway-3label")
    band = runs("runs/motion-midway-bandpower*")
    belief = runs("runs/motion-belief") + runs("runs/motion-belief-seed*")
    shuffled = runs("runs/motion-belief", "metrics_shuffled.json") + runs("runs/motion-belief-seed*", "metrics_shuffled.json")
    label = runs("runs/motion-belief-label") + runs("runs/motion-belief-label-seed*")
    argmax = runs("runs/motion-belief-label", "metrics_argmax.json") + runs("runs/motion-belief-label-seed*", "metrics_argmax.json")

    def row(name, entries, get):
        return (f"{name} & {pct(mean(entries, 'rest_vs_movement_accuracy', get))} & {pct(mean(entries, 'task_macro_accuracy', get))} & "
                f"{mean(entries, 'energy_score', get):.2f} & {mean(entries, 'mse_mean', get):.2f} & {mean(entries, 'mse_best', get):.2f} \\\\")

    rows = [row("Midway EEGNet, $w{=}1$", midway, lambda r: r["diffusion"]["1.0"]),
            row("Band power (20 values), $w{=}1$", band, lambda r: r["diffusion"]["1.0"]), "\\hline",
            row("Belief, regression", belief, lambda r: r["regression"])]
    rows += [row(f"Belief, diffusion $w{{=}}{w}$" + (" (no EEG)" if w == 0 else ""), belief, lambda r, w=w: r["diffusion"][f"{w}.0"]) for w in range(4)]
    rows += [row("Belief, shuffled EEG, $w{=}1$", shuffled, lambda r: r["diffusion"]["1.0"]), "\\hline",
             row("Sampled condition", label, lambda r: r["diffusion"]["1.5"]),
             row("Most likely condition", argmax, lambda r: r["diffusion"]["1.5"]),
             row("True condition", SEEDS, lambda s: s["diffusion_true"]["1.5"])]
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
    print("EEG point and sweep:", figure_generator())
    table_decoding()
    table_oracle()
    table_generation()
    table_subjects()
    table_bands()
    for path in sorted(TABLES.glob("*.tex")):
        print(f"--- {path.name}\n{path.read_text()}", end="")

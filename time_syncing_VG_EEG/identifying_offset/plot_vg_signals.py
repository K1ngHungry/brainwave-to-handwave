"""Time plot of the VG features we use, with the task blocks from the EEG triggers shaded behind them.

Panels: palm-frame joint positions (75 traces, colored by finger), palm orientation (6D), and two speeds
(mean palm-frame joint speed, palm angular speed) to show when motion starts.

The x axis is EEG time (s from the EDF start). VG time is mapped onto it with a COARSE wall-clock offset
from compute_offsets.py (ObjectId vs Leap Timestamp, then EDF meas_date); see README.md.

    uv run plot_vg_signals.py [--subj 1] [--start 8] [--duration 75]   # default: the first repetition
    uv run plot_vg_signals.py --me   # every ME block, cue-aligned: repetitions x tasks grid of speeds
"""

import argparse
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "VG_data_prep"))
from process_vg import DATA_ROOT, process_vg, rot6d_to_matrix, vg_path  # noqa: E402
from compute_offsets import wall_clock_offset  # noqa: E402

OUT_DIR = Path(__file__).parent / "artifacts"
TASKS = ["open/close", "wrist rotation", "finger tapping"]
ACTIONS = ["rest", "MI", "ME"]
ACTION_COLOR = {"rest": "tab:green", "MI": "tab:blue", "ME": "tab:red"}

parser = argparse.ArgumentParser()
parser.add_argument("--subj", type=int, default=1)
parser.add_argument("--start", type=float, default=8.0, help="EEG seconds")
parser.add_argument("--duration", type=float, default=75.0)
parser.add_argument("--me", action="store_true", help="grid of all ME blocks instead of a time window")
args = parser.parse_args()
if args.me:
    args.start, args.duration = 0.0, np.inf
tag = f"Subj_{args.subj:02d}"

b = wall_clock_offset(args.subj)  # t_eeg = leap_s + b
(edf,) = glob.glob(f"{DATA_ROOT}/edf/*_{tag}_bci_32_gesture.edf")
raw = mne.io.read_raw_edf(edf, verbose="error")
print(f"{tag}: coarse offset b = {b:.3f} s (t_eeg = leap_s + b)")

vg = process_vg(vg_path(args.subj))
t = vg["t_us"] / 1e6 + b
m = (t >= args.start) & (t <= args.start + args.duration)
t, joints, r6 = t[m], vg["joints"][m], vg["palm_rot6d"][m]

# Speeds from consecutive frames (frames are irregular, ~55 Hz).
dt = np.diff(t)
joint_speed = 1000 * np.linalg.norm(np.diff(joints, axis=0), axis=-1).mean((1, 2)) / dt  # mm/s
R = rot6d_to_matrix(r6)
cos = (np.einsum("nji,nji->n", R[:-1], R[1:]) - 1) / 2
ang_speed = np.degrees(np.arccos(np.clip(cos, -1, 1))) / dt  # deg/s
tm = (t[1:] + t[:-1]) / 2
OUT_DIR.mkdir(exist_ok=True)

if args.me:
    # One cell per ME block: rows = repetitions, columns = tasks; x = s from the ME cue.
    PRE, POST = 2.0, 8.0
    cues = [(a["onset"], int(a["description"].removeprefix("Trigger#"))) for a in raw.annotations
            if a["description"] in ("Trigger#5", "Trigger#11", "Trigger#17")]
    n_rep = int(np.ceil(len(cues) / 3))
    fig, axs = plt.subplots(n_rep, 3, figsize=(15, 1.6 * n_rep), sharex=True, squeeze=False)
    js_max, ang_max = np.percentile(joint_speed, 99.5), np.percentile(ang_speed, 99.5)
    for j, (cue, n) in enumerate(cues):
        ax = axs[j // 3, (n - 5) // 6]
        w = (tm > cue - PRE) & (tm < cue + POST)
        ax.axvspan(0, 6, color=ACTION_COLOR["ME"], alpha=0.12, lw=0)
        ax.axvline(0.5, color="gray", lw=0.6, ls=":")
        ax.plot(tm[w] - cue, joint_speed[w], lw=0.5, color="k")
        ax.set_ylim(0, js_max)
        ax2 = ax.twinx()
        ax2.plot(tm[w] - cue, ang_speed[w], lw=0.5, color="tab:orange")
        ax2.set_ylim(0, ang_max)
        ax2.set_yticks([])
        ax.set_yticks([])
        ax.text(0.01, 0.95, f"cue {cue:.1f} s", transform=ax.transAxes, fontsize=7, va="top")
        if j // 3 == 0:
            ax.set_title(TASKS[(n - 5) // 6])
        if (n - 5) // 6 == 0:
            ax.set_ylabel(f"rep {j // 3 + 1}")
    for ax in axs[-1]:
        ax.set(xlim=(-PRE, POST), xlabel="s from ME cue")
    fig.suptitle(f"{tag} ME blocks: black = mean palm-frame joint speed, orange = palm angular speed "
                 f"(each scaled to its session p99.5). Red = 6 s ME block, dotted = cue + 0.5 s. "
                 f"Coarse offset b = {b:.2f} s.", fontsize=9)
    fig.tight_layout()
    out = OUT_DIR / f"{tag}_vg_signals_ME_blocks.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"saved {out}")
    sys.exit()

fig, axs = plt.subplots(4, 1, figsize=(max(14, args.duration / 4), 11), sharex=True)
colors = plt.cm.tab10(np.arange(5))
for f in range(5):
    for k in range(5):
        for d in range(3):
            axs[0].plot(t, 1000 * joints[:, f, k, d], color=colors[f], lw=0.4)
axs[0].set_ylabel("palm-frame joints (mm)")
axs[0].legend([plt.Line2D([], [], color=colors[f]) for f in range(5)],
              ["thumb", "index", "middle", "ring", "pinky"], loc="upper right", fontsize=7, ncol=5)
axs[1].plot(t, r6, lw=0.6)
axs[1].set_ylabel("palm rot6d")
axs[2].plot(tm, joint_speed, lw=0.5, color="k")
axs[2].set(ylabel="mean joint speed,\npalm frame (mm/s)", ylim=(0, np.percentile(joint_speed, 99.5)))
axs[3].plot(tm, ang_speed, lw=0.5, color="k")
axs[3].set(ylabel="palm angular\nspeed (deg/s)", ylim=(0, np.percentile(ang_speed, 99.5)), xlabel="EEG time (s)")

# Odd triggers start the 6 s actions, in the order rest, MI, ME within each task.
for a in raw.annotations:
    n = int(a["description"].removeprefix("Trigger#"))
    if n % 2 == 0 or not args.start - 6 < a["onset"] < args.start + args.duration:
        continue
    task, action = TASKS[(n - 1) // 6], ACTIONS[(n - 1) // 2 % 3]
    for ax in axs:
        ax.axvspan(a["onset"], a["onset"] + 6, color=ACTION_COLOR[action], alpha=0.12, lw=0)
    axs[0].text(a["onset"] + 3, 1.01, f"{action}\n{task}", transform=axs[0].get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7)
axs[3].set_xlim(args.start, args.start + args.duration)
fig.suptitle(f"{tag} Horizontal Leap features; shading = 6 s action blocks from EEG triggers "
             f"(green rest, blue MI, red ME; white = 2 s cross). Coarse offset, +-1 s.", y=1.0)
fig.tight_layout()
out =OUT_DIR / f"{tag}_vg_signals_t{args.start:g}-{args.start + args.duration:g}s.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print(f"saved {out}")

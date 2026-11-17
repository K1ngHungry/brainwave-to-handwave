"""Does the Horizontal Leap hallucinate fingers when the Vertical Leap would have been used?

Finds the stretches where the Placidi et al. (2018) roll rule selects the Vertical Leap (palm turned
sideways to the horizontal sensor), and renders GIFs of a sample of them (by default the 2 stretches where
the palm turns furthest past the rule's threshold, plus the longest stretch overall), each with two panels:
  left:  global frame, H solid, V dashed
  right: palm frame (each sensor in its own palm frame, so palms are aligned), H solid, V dashed
Also saves a timeline of roll, V-active stretches, and fingertip disagreement. Outputs go to artifacts/.

    uv run H_vs_V_experiment.py [--subj 1] [--segments 0 1 ...]   # --segments renders exactly those
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # VG_data_prep/
from process_vg import process_vg, rot6d_to_matrix, to_global, vg_path  # noqa: E402

OUT_DIR = Path(__file__).parent / "artifacts"
MAX_DT_US = 10_000  # max time offset for an H/V pair
MERGE_S = 1.0  # V-active runs closer than this are one stretch
PAD_S = 0.5  # context shown before and after each stretch
FPS = 30
MAX_RENDER_S = 6.0  # render at most this much of each stretch

parser = argparse.ArgumentParser()
parser.add_argument("--subj", type=int, default=1)
parser.add_argument("--segments", type=int, nargs="*", help="stretch indices to render (default: a sample)")
args = parser.parse_args()
OUT_DIR.mkdir(exist_ok=True)
tag = f"Subj_{args.subj:02d}"

H, V = process_vg(vg_path(args.subj, "Horizontal")), process_vg(vg_path(args.subj, "Vertical"))

# Pair each H frame with the nearest-in-time V frame.
j = np.clip(np.searchsorted(V["t_us"], H["t_us"]), 1, len(V["t_us"]) - 1)
j -= np.abs(V["t_us"][j - 1] - H["t_us"]) < np.abs(V["t_us"][j] - H["t_us"])
ok = np.abs(V["t_us"][j] - H["t_us"]) <= MAX_DT_US
hi, vi = np.flatnonzero(ok), j[ok]
t = (H["t_us"][hi] - H["t_us"][0]) / 1e6

# Roll rule on the H palm normal (-R[:, 1]): H is active when the palm faces up or down.
n = -rot6d_to_matrix(H["palm_rot6d"][hi])[:, :, 1]
roll = np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 360
v_active = ~(((roll >= 45) & (roll <= 135)) | ((roll >= 225) & (roll <= 315)))
# Degrees past the nearest threshold into the V zone (0 when H-active).
depth = np.where(v_active, np.min(np.abs(roll[:, None] - np.array([45, 135, 225, 315, 405])), 1), 0)
tip_mm = 1000 * np.linalg.norm(H["joints"][hi, :, 4] - V["joints"][vi, :, 4], axis=-1).mean(1)

# Contiguous V-active runs, merged across short H-active gaps.
edges = np.flatnonzero(np.diff(np.r_[0, v_active.astype(int), 0]))
runs = [[t[a], t[b - 1]] for a, b in zip(edges[::2], edges[1::2])]
stretches = []
for a, b in runs:
    if stretches and a - stretches[-1][1] < MERGE_S:
        stretches[-1][1] = b
    else:
        stretches.append([a, b])

print(f"{tag}: {len(hi)} paired frames, V-active {v_active.mean():.0%}; {len(stretches)} stretches")
print(f"{'#':>3s} {'start':>7s} {'end':>7s} {'dur':>5s} {'V-act':>6s} {'p90 depth deg':>14s} {'tip diff mm (median)':>21s}")
p90_depth = []
for k, (a, b) in enumerate(stretches):
    m = (t >= a) & (t <= b)
    p90_depth.append(np.percentile(depth[m & v_active], 90))
    print(f"{k:3d} {a:7.1f} {b:7.1f} {b - a:5.1f} {v_active[m].mean():6.0%} {p90_depth[-1]:14.0f} {np.median(tip_mm[m]):21.1f}")

# Timeline.
fig, axs = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
axs[0].plot(t, roll, lw=0.4)
axs[0].set(ylabel="palm roll (deg)", ylim=(0, 360))
axs[1].plot(t, tip_mm, lw=0.4)
axs[1].set(ylabel="tip diff, palm frame (mm)", xlabel="time from first H frame (s)")
for k, (a, b) in enumerate(stretches):
    for ax in axs:
        ax.axvspan(a, b, color="tab:red", alpha=0.2)
    axs[0].text((a + b) / 2, 345, str(k), ha="center", fontsize=8)
fig.suptitle(f"{tag}: red = stretches where the roll rule selects the Vertical Leap")
fig.tight_layout()
fig.savefig(OUT_DIR / f"{tag}_V_active_timeline.png", dpi=120)
print(f"saved {OUT_DIR / f'{tag}_V_active_timeline.png'}")

# One GIF per stretch.
GH, GV = to_global(H)[hi], to_global(V)[vi]
LH, LV = H["joints"][hi], V["joints"][vi]
colors = plt.cm.tab10(np.arange(5))


def limits(ax, pts):
    lo, up = pts.min(0) - 0.01, pts.max(0) + 0.01
    ax.set(xlim=(lo[0], up[0]), ylim=(lo[1], up[1]), zlim=(lo[2], up[2]), xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    ax.set_box_aspect(up - lo)


sample = [int(k) for k in np.argsort(p90_depth)[::-1][:2]]
sample += [int(np.argmax([b - a for a, b in stretches]))] if np.argmax([b - a for a, b in stretches]) not in sample else []
for k in args.segments if args.segments is not None else sample:
    a, b = stretches[k]
    t0 = max(a - PAD_S, 0)
    frames = np.searchsorted(t, np.arange(t0, min(b + PAD_S, t0 + MAX_RENDER_S, t[-1]), 1 / FPS))
    fig = plt.figure(figsize=(12, 6))
    axg, axl = fig.add_subplot(1, 2, 1, projection="3d"), fig.add_subplot(1, 2, 2, projection="3d")
    limits(axg, np.concatenate([GH[frames], GV[frames]]).reshape(-1, 3))
    limits(axl, np.concatenate([LH[frames], LV[frames]]).reshape(-1, 3))
    axg.set_title("global frame")
    axl.set_title("palm frame (palms aligned)")
    lines = [(ax.plot([], [], [], color=colors[f], lw=2, ls=ls)[0], P, f)
             for ax, (PH, PV) in [(axg, (GH, GV)), (axl, (LH, LV))] for P, ls in [(PH, "-"), (PV, "--")] for f in range(5)]

    def update(i):
        for line, P, f in lines:
            line.set_data_3d(*P[i, f].T)
        src = "V-active" if v_active[i] else "H-active"
        fig.suptitle(f"{tag} stretch {k}   t = {t[i]:.2f} s   roll {roll[i]:.0f} deg   {src}   "
                     f"tip diff {tip_mm[i]:.0f} mm   (H solid, V dashed)", color="tab:red" if v_active[i] else "k")
        return [line for line, _, _ in lines]

    gif = OUT_DIR / f"{tag}_V_active_stretch{k:02d}_t{t[frames[0]]:.0f}-{t[frames[-1]]:.0f}s.gif"
    FuncAnimation(fig, update, frames=frames).save(gif, writer=PillowWriter(fps=FPS), dpi=72)
    plt.close(fig)
    print(f"saved {gif}")

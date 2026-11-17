"""How much do the Horizontal and Vertical Leaps disagree about the same hand?

Pairs each H frame with the nearest-in-time V frame (both share the host clock) and reports
  palm position distance (global), palm orientation angle, and per-joint distance in the palm frame,
split by which sensor the Placidi et al. (2018) roll rule would select. Saves to artifacts/:
  a time-series plot over the session, and an overlay GIF (H solid, V dashed) in global coordinates.

    uv run compare_hv.py [--subj 1] [--start 23] [--duration 8]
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

parser = argparse.ArgumentParser()
parser.add_argument("--subj", type=int, default=1)
parser.add_argument("--start", type=float, default=23.0, help="GIF start, s from the first H frame")
parser.add_argument("--duration", type=float, default=8.0)
args = parser.parse_args()
OUT_DIR.mkdir(exist_ok=True)

H, V = process_vg(vg_path(args.subj, "Horizontal")), process_vg(vg_path(args.subj, "Vertical"))

# Nearest V frame for every H frame.
j = np.clip(np.searchsorted(V["t_us"], H["t_us"]), 1, len(V["t_us"]) - 1)
j -= np.abs(V["t_us"][j - 1] - H["t_us"]) < np.abs(V["t_us"][j] - H["t_us"])
dt = np.abs(V["t_us"][j] - H["t_us"])
ok = dt <= MAX_DT_US
hi, vi = np.flatnonzero(ok), j[ok]
t = (H["t_us"][hi] - H["t_us"][0]) / 1e6
print(f"Subj {args.subj}: {len(H['t_us'])} H frames, {len(V['t_us'])} V frames, "
      f"{ok.sum()} paired within {MAX_DT_US / 1e3:.0f} ms (median |dt| {np.median(dt[ok]) / 1e3:.1f} ms)")

RH, RV = rot6d_to_matrix(H["palm_rot6d"][hi]), rot6d_to_matrix(V["palm_rot6d"][vi])
palm_mm = 1000 * np.linalg.norm(H["palm_pos"][hi] - V["palm_pos"][vi], axis=-1)
cos = (np.einsum("nij,nij->n", RH, RV) - 1) / 2  # trace(RH^T RV) = cos of the relative rotation angle
rot_deg = np.degrees(np.arccos(np.clip(cos, -1, 1)))
joint_mm = 1000 * np.linalg.norm(H["joints"][hi] - V["joints"][vi], axis=-1)  # (n, 5, 5)

# Placidi et al. 2018: roll of the palm normal in the x-y plane picks the active sensor.
n = -RH[:, :, 1]
roll = np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 360
h_active = ((roll >= 45) & (roll <= 135)) | ((roll >= 225) & (roll <= 315))


def summary(name, x):
    parts = [f"all {np.median(x):6.1f} / {np.percentile(x, 90):6.1f}"]
    for label, m in [("H-active", h_active), ("V-active", ~h_active)]:
        parts.append(f"{label} {np.median(x[m]):6.1f} / {np.percentile(x[m], 90):6.1f}" if m.any() else f"{label} -")
    print(f"{name:22s}" + "   ".join(parts))


print(f"\nroll rule: H active in {h_active.mean():.0%} of paired frames\n(median / p90)")
summary("palm position (mm)", palm_mm)
summary("palm orientation (deg)", rot_deg)
summary("tip shape, mean (mm)", joint_mm[:, :, 4].mean(1))
print("\nper-joint palm-frame distance, median mm")
print(f"{'':8s}" + "".join(f"{c:>8s}" for c in ["base", "MCP", "PIP", "DIP", "tip"]))
for f, name in enumerate(["thumb", "index", "middle", "ring", "pinky"]):
    print(f"{name:8s}" + "".join(f"{v:8.1f}" for v in np.median(joint_mm[:, f], 0)))

# Time series over the session.
fig, axs = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
for ax, y, label in zip(axs, [palm_mm, rot_deg, joint_mm[:, :, 4].mean(1), roll],
                        ["palm pos diff (mm)", "palm orient. diff (deg)", "tip shape diff (mm)", "palm roll (deg)"]):
    ax.plot(t, y, lw=0.4)
    ax.set_ylabel(label)
for lo, hi_ in [(45, 135), (225, 315)]:
    axs[3].axhspan(lo, hi_, color="tab:green", alpha=0.15)
axs[3].set_ylim(0, 360)
axs[3].set_xlabel("time from first H frame (s); green = H active under roll rule")
fig.suptitle(f"Subj {args.subj}: Horizontal vs Vertical Leap")
fig.tight_layout()
fig.savefig(OUT_DIR / f"Subj_{args.subj:02d}_hv_timeseries.png", dpi=120)

# Overlay GIF in global coordinates.
GH, GV = to_global(H)[hi], to_global(V)[vi]
fps = 30
frames = np.searchsorted(t, np.arange(args.start, min(args.start + args.duration, t[-1]), 1 / fps))
fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
pts = np.concatenate([GH[frames], GV[frames]]).reshape(-1, 3)
lo, hi_ = pts.min(0) - 0.01, pts.max(0) + 0.01
ax.set(xlim=(lo[0], hi_[0]), ylim=(lo[1], hi_[1]), zlim=(lo[2], hi_[2]), xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
ax.set_box_aspect(hi_ - lo)
colors = plt.cm.tab10(np.arange(5))
lines = [(ax.plot([], [], [], color=colors[f], lw=2, ls=ls)[0], G, f) for G, ls in [(GH, "-"), (GV, "--")] for f in range(5)]


def update(i):
    for line, G, f in lines:
        line.set_data_3d(*G[i, f].T)
    ax.set_title(f"t = {t[i]:.2f} s   H solid, V dashed   palm diff {palm_mm[i]:.0f} mm, {rot_deg[i]:.0f} deg")
    return [line for line, _, _ in lines]


gif = OUT_DIR / f"Subj_{args.subj:02d}_hv_overlay_t{args.start:g}-{args.start + args.duration:g}s.gif"
FuncAnimation(fig, update, frames=frames).save(gif, writer=PillowWriter(fps=fps))
print(f"\nsaved {OUT_DIR / f'Subj_{args.subj:02d}_hv_timeseries.png'}\nsaved {gif}")

"""Animate one virtual-glove JSON as a stick figure in global coordinates.

Each finger bone is drawn as a line from PrevJoint to NextJoint.

    uv run animate_vg.py [path.json] [--start S] [--duration S] [--speed X] [--format gif|mp4]   # defaults: Subj_01 H, 23-31 s, gif
    uv run animate_vg.py --start 0 --duration inf --format mp4   # whole recording

Saves a GIF (VS Code previews it) or an MP4 (H.264, a keyframe every second, so scrubbing is instant),
by default to artifacts/ next to this script (git-ignored).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import orjson  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

DEFAULT = Path(__file__).resolve().parents[4] / "data/raw/zenodo_vg/virtual_glove/Subj_01_bci_32_gesture.HorizontalLeap_undefined.json"
OUT_DIR = Path(__file__).parent / "artifacts"

parser = argparse.ArgumentParser()
parser.add_argument("path", nargs="?", default=DEFAULT)
parser.add_argument("--start", type=float, default=23.0, help="seconds from the first frame")
parser.add_argument("--duration", type=float, default=8.0, help="seconds of recording to render")
parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiple")
parser.add_argument("--format", choices=["gif", "mp4"], default="gif")
parser.add_argument("--out", type=Path, default=None, help="output path (default: artifacts/<name>.<format>)")
args = parser.parse_args()

with open(args.path, "rb") as f:
    recs = orjson.loads(f.read())


def xyz(d):
    return (d["x"], d["y"], d["z"])


# segs[i, b] = (PrevJoint, NextJoint) of bone b in frame i; first hand of each frame only
t_us, segs = [], []
for r in recs:
    if not r["Hands"]:
        continue
    t_us.append(int(r["Timestamp"]["$numberLong"]))
    segs.append([(xyz(b["PrevJoint"]), xyz(b["NextJoint"]))
                 for finger in r["Hands"][0]["Fingers"] for b in finger["bones"]])
t_us, segs = np.array(t_us), np.array(segs)  # (N,), (N, 20, 2, 3)

# Records are not stored in time order.
order = np.argsort(t_us, kind="stable")
t = (t_us[order] - t_us[order[0]]) / 1e6
segs = segs[order]

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
pts = segs.reshape(-1, 3)
lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]), xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
ax.set_box_aspect(hi - lo)
colors = plt.cm.tab10(np.arange(5))
lines = [ax.plot([], [], [], color=colors[b // 4], lw=2)[0] for b in range(segs.shape[1])]

# Show the frame nearest each tick of a uniform clock, so playback runs at real time.
fps = 30
end = min(args.start + args.duration, t[-1])
ticks = np.arange(args.start, end, args.speed / fps)
frames = np.searchsorted(t, ticks)


def update(i):
    for line, (p, n) in zip(lines, segs[i]):
        line.set_data_3d(*np.stack([p, n]).T)
    ax.set_title(f"t = {t[i]:.2f} s   (frame {i}/{len(t)})")
    return lines


subj, device = Path(args.path).name[:7], Path(args.path).name.split(".")[1].removesuffix("_undefined")  # Subj_01, HorizontalLeap
out = args.out or OUT_DIR / f"{subj}_{device}_t{args.start:g}-{end:.0f}s.{args.format}"
out.parent.mkdir(parents=True, exist_ok=True)
if args.format == "mp4":
    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-g", str(fps), "-movflags", "+faststart"])
else:
    writer = PillowWriter(fps=fps)
FuncAnimation(fig, update, frames=frames).save(out, writer=writer)
print(f"saved {out}")

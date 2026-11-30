"""Animate motion clips exported by `experiment sample` as a GIF.

Each panel shows the palm at the origin and a line to each fingertip, rotated by the palm orientation, with a
trail of where each fingertip has been. Panels: the real clip, the regression prediction, and one diffusion
draw from every file given. Pass one file per condition, all for the same window, to compare conditions:

    uv run python -m motion_generation.animate runs/diffusion/{eeg,none,label}/samples/open_close.npz \
        --out runs/diffusion/viz/open_close.gif
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .data import CLASS_NAMES, JOINT_VALUES

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def fingertips(clip):
    """(frames, 19) clip in meters -> (frames, 5, 3) fingertips in cm, palm at the origin, in world orientation."""
    tips = clip[:, :JOINT_VALUES].reshape(len(clip), len(FINGERS), 3) * 100
    quaternion = clip[:, JOINT_VALUES:] / np.linalg.norm(clip[:, JOINT_VALUES:], axis=1, keepdims=True)  # xyzw
    return np.einsum("fij,fkj->fki", Rotation.from_quat(quaternion).as_matrix(), tips)


def load_panels(paths, guidance, draw, regression):
    """Real clip and regression from the first file, then one diffusion draw per file."""
    first = np.load(paths[0])
    panels = [("real", first["target"])]
    if regression:
        panels.append(("regression (EEG)", first["regression"]))
    for path in paths:
        clips = np.load(path)
        if int(clips["window"]) != int(first["window"]):
            raise ValueError(f"{path} is window {int(clips['window'])}, but {paths[0]} is window {int(first['window'])}")
        if not 0 <= draw < clips["diffusion"].shape[1]:
            raise ValueError(f"{path} has {clips['diffusion'].shape[1]} draws; --draw {draw} is out of range")
        weights = clips["guidance"]
        nearest = int(np.argmin(np.abs(weights - guidance)))
        condition = str(clips["condition"]) if "condition" in clips else "eeg"
        # A model trained without a condition gives the same output at every guidance weight.
        title = f"diffusion: {condition}" + ("" if condition == "none" else f", w={weights[nearest]:g}")
        panels.append((title, clips["diffusion"][nearest, draw]))
    return first, panels


def animate(first, panels, out, fps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    points = [fingertips(clip) for _, clip in panels]
    limit = max(np.abs(p).max() for p in points) * 1.05  # one scale for all panels, so motion sizes compare
    colors = plt.cm.tab10(np.arange(len(FINGERS)))
    fig = plt.figure(figsize=(3.2 * len(panels), 3.8))
    artists = []
    for column, ((title, _), p) in enumerate(zip(panels, points)):
        ax = fig.add_subplot(1, len(panels), column + 1, projection="3d")
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit), xticks=[], yticks=[], zticks=[])
        ax.set_box_aspect((1, 1, 1))
        ax.set_title(title, fontsize=9)
        ax.scatter([0], [0], [0], color="k", s=20)
        lines = [ax.plot([], [], [], color=colors[f], lw=2.5)[0] for f in range(len(FINGERS))]
        trails = [ax.plot([], [], [], color=colors[f], lw=0.6, alpha=0.5)[0] for f in range(len(FINGERS))]
        artists.append((p, lines, trails))
    fig.legend([plt.Line2D([], [], color=c, lw=2.5) for c in colors], FINGERS,
               loc="lower center", ncol=len(FINGERS), fontsize=8)
    header = (f"window {int(first['window'])}: {CLASS_NAMES[int(first['label'])]}, "
              f"subject {int(first['subject'])}, rep {int(first['rep'])}")
    speed = fps / float(first["fps"])
    title = fig.suptitle("")

    def update(frame):
        for p, lines, trails in artists:
            for f in range(len(FINGERS)):
                lines[f].set_data_3d(*np.stack([np.zeros(3), p[frame, f]]).T)
                trails[f].set_data_3d(*p[: frame + 1, f].T)
        title.set_text(f"{header}   t = {(frame + 1) / float(first['fps']):.2f} s  ({speed:.2g}x speed)")
        return []

    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=len(points[0])).save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="+", type=Path, help=".npz files from `experiment sample`, same window")
    parser.add_argument("--out", type=Path, required=True, help="Output .gif")
    parser.add_argument("--guidance", type=float, default=1.0, help="Show the draw at this guidance (nearest saved)")
    parser.add_argument("--draw", type=int, default=0, help="Which diffusion draw to show")
    parser.add_argument("--no-regression", dest="regression", action="store_false")
    parser.add_argument("--fps", type=int, default=10, help="GIF frame rate; clips are 30 Hz, so 10 is 1/3 speed")
    args = parser.parse_args()
    try:
        first, panels = load_panels(args.samples, args.guidance, args.draw, args.regression)
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    animate(first, panels, args.out, args.fps)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

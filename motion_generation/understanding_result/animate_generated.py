"""Animate generated hand motion next to the measured clip, as stick figures.

The model's pose is five palm-relative fingertips plus a palm quaternion, so each hand is drawn as five
lines from the palm (origin) to the fingertips, rotated into the global frame. Palm position is not modeled.

Columns: measured, regression, then diffusion at each guidance value. Rows: independent diffusion draws
(the same starting noise across guidance values within a row).

    uv run motion_generation/understanding_result/animate_generated.py                # one test window per class
    uv run motion_generation/understanding_result/animate_generated.py --window 1234  # one paired-archive index
    uv run motion_generation/understanding_result/animate_generated.py --draws 5 --speed 0.5 --format mp4

By default a class is represented by the test window whose measured amplitude is the median for that
class. Saves to artifacts/ next to this script (git-ignored). The GIF loops the one-second clip.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from motion_generation.data import CLASS_NAMES, DEFAULT_PAIRS, JOINT_VALUES, MOTION_HZ, VAL_REP  # noqa: E402
from motion_generation.experiment import (  # noqa: E402
    DEFAULT_RUN, device_for, load_models, load_pairs, sample_diffusion,
)

OUT_DIR = Path(__file__).parent / "artifacts"

parser = argparse.ArgumentParser()
parser.add_argument("--window", type=int, nargs="+", help="paired-archive indices (default: one test window per class)")
parser.add_argument("--pairs", type=Path, default=ROOT / DEFAULT_PAIRS)
parser.add_argument("--checkpoint", type=Path, default=ROOT / DEFAULT_RUN / "models.pt")
parser.add_argument("--tag", default="", help="suffix for output names, e.g. to keep two checkpoints apart")
parser.add_argument("--guidance", type=float, nargs="+", default=[0.0, 1.0, 3.0])
parser.add_argument("--draws", type=int, default=3, help="diffusion draws per window (rows)")
parser.add_argument("--steps", type=int, default=50, help="DDIM steps")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiple")
parser.add_argument("--format", choices=["gif", "mp4"], default="gif")
parser.add_argument("--device", default="auto")
args = parser.parse_args()

pairs = load_pairs(args.pairs)
device = device_for(args.device)
if torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("kind") == "belief":
    from motion_generation.belief_diffusion import BeliefGenerator  # noqa: E402

    generator = BeliefGenerator(args.checkpoint, pairs, device)

    def regress(index):
        return generator.regress([index])[0]

    def draw_clips(index, guidance):
        return generator.draw([index], guidance, draws=args.draws, steps=args.steps, seed=args.seed)[0]
else:
    conditions, regression, denoiser = load_models(args.checkpoint, pairs, device)

    def regress(index):
        with torch.no_grad():
            return regression(conditions[index:index + 1].to(device))[0].cpu().numpy()

    def draw_clips(index, guidance):
        sampling = SimpleNamespace(seed=args.seed, samples=args.draws, batch_size=args.draws, steps=args.steps)
        return sample_diffusion(denoiser, conditions[index:index + 1], guidance, sampling, device)[0]


def to_global(clip):
    """Standardized (..., 30, 19) -> fingertips in the global orientation, (..., 30, 5, 3) in m."""
    clip = clip * pairs["motion_scale"] + pairs["motion_mean"]
    tips = clip[..., :JOINT_VALUES].reshape(*clip.shape[:-1], 5, 3)
    quat = clip[..., JOINT_VALUES:].reshape(-1, 4).astype(np.float64)
    quat /= np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)  # generated quaternions are not unit
    R = Rotation.from_quat(quat).as_matrix().reshape(*clip.shape[:-1], 3, 3)
    return np.einsum("...ij,...fj->...fi", R, tips)


def representative_windows():
    """For each class, the test window with the median measured amplitude."""
    test = np.flatnonzero(pairs["rep"] > VAL_REP)
    amplitude = to_global(pairs["y"][test]).std(axis=1).mean(axis=(1, 2))
    chosen = []
    for label in range(len(CLASS_NAMES)):
        members = np.flatnonzero(pairs["label"][test] == label)
        chosen.append(int(test[members[np.argsort(amplitude[members])[len(members) // 2]]]))
    return chosen


def animate(index):
    panels = {(0, 0): ("measured", to_global(pairs["y"][index])), (0, 1): ("regression", to_global(regress(index)))}
    for col, w in enumerate(args.guidance, start=2):
        draws = to_global(draw_clips(index, w))  # (draws, 30, 5, 3)
        for row, draw in enumerate(draws):
            panels[row, col] = (f"diffusion w={w:g}, draw {row}", draw)

    # One cube for every panel, so amplitudes are comparable by eye.
    reach = 1.05 * max(np.abs(tips).max() for _, tips in panels.values())
    cols = 2 + len(args.guidance)
    fig = plt.figure(figsize=(2.6 * cols, 2.6 * args.draws + 0.5))
    colors = plt.cm.tab10(np.arange(5))
    artists = []
    for (row, col), (name, tips) in panels.items():
        ax = fig.add_subplot(args.draws, cols, row * cols + col + 1, projection="3d")
        ax.set(xlim=(-reach, reach), ylim=(-reach, reach), zlim=(-reach, reach))
        ax.set_box_aspect((1, 1, 1))
        ax.set_xticklabels([]), ax.set_yticklabels([]), ax.set_zticklabels([])
        ax.set_title(name, fontsize=9)
        lines = [ax.plot([], [], [], color=colors[f], lw=2, marker="o", markevery=[1], ms=3)[0] for f in range(5)]
        artists.append((lines, tips))
    label, subject, rep = (pairs[key][index] for key in ("label", "subject", "rep"))
    header = f"{CLASS_NAMES[label]}   Subj_{subject:02d} rep {rep}   window {index}   box ±{reach * 100:.0f} cm"

    def update(frame):
        for lines, tips in artists:
            for line, tip in zip(lines, tips[frame]):
                line.set_data_3d(*np.stack([np.zeros(3), tip]).T)
        fig.suptitle(f"{header}   t = {frame / MOTION_HZ:.2f} s", fontsize=10)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fps = MOTION_HZ * args.speed
    out = OUT_DIR / f"{CLASS_NAMES[label]}_Subj_{subject:02d}_window{index}{args.tag}.{args.format}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "mp4":
        writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    else:
        writer = PillowWriter(fps=fps)
    FuncAnimation(fig, update, frames=MOTION_HZ).save(out, writer=writer)
    plt.close(fig)
    print(f"saved {out}")


for index in args.window or representative_windows():
    animate(index)

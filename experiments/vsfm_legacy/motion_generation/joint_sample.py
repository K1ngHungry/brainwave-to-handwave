"""Generate physical-unit motion clips from a complete joint-learning checkpoint."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import DEFAULT_PAIRS, VAL_REP
from .eeg_flow import sample_flow
from .experiment import device_for, load_pairs, positive_int
from .joint_learning import encode_conditions, load_joint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/motion-joint-conformer/selected_model.pt"))
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--windows", type=int, nargs="+", help="Archive indices; default: first test window")
    parser.add_argument("--out", type=Path, default=Path("runs/motion-joint-conformer/sample.npz"))
    parser.add_argument("--samples", type=positive_int, default=10)
    parser.add_argument("--steps", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.seed < 0 or args.out.suffix != ".npz":
        parser.error("--seed must be nonnegative and --out must be an NPZ path")
    if args.out.resolve() in (args.pairs.resolve(), args.checkpoint.resolve()):
        parser.error("Output must be separate from input files")
    torch.set_num_threads(4)
    pairs = load_pairs(args.pairs)
    indices = np.asarray(args.windows if args.windows is not None else np.flatnonzero(pairs["rep"] > VAL_REP)[:1])
    if (indices < 0).any() or (indices >= len(pairs["x"])).any():
        parser.error("Window index outside paired archive")
    device = device_for(args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema") == "joint-fusion-flow-v2":
        from .joint_fusion import load_fusion
        model, selection = load_fusion(args.checkpoint, pairs, device)
    else:
        model, selection = load_joint(args.checkpoint, pairs, device)
    eeg = torch.as_tensor(pairs["x"][indices], device=device)
    condition = encode_conditions(model, eeg, 128)
    sampling = SimpleNamespace(seed=args.seed, steps=args.steps, samples=args.samples, batch_size=128)
    predicted = sample_flow(model.flow, condition, sampling, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, motion=predicted * pairs["motion_scale"] + pairs["motion_mean"],
                        measured=pairs["y"][indices] * pairs["motion_scale"] + pairs["motion_mean"],
                        probabilities=condition.numpy()[:, :4], conditions=condition.numpy(),
                        window_indices=indices, labels=pairs["label"][indices],
                        subject=pairs["subject"][indices])
    print(f"Saved {args.out}: motion {predicted.shape}, physical meters/xyzw quaternions; selection {selection['mode']}")


if __name__ == "__main__":
    main()

"""Sample the reproduced label-and-subject model without an EEG or paired-data archive."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from reproduce_team_final import COMMIT, RUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUN / "jacob-4a807df")
    parser.add_argument("--checkpoint", type=Path, default=RUN / "artifacts/retrained-label-seed0/models.pt")
    parser.add_argument("--labels", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--subjects", type=int, nargs="+", default=[1], help="one known participant for all clips, or one per label")
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=RUN / "artifacts/label_subject_sample.npz")
    args = parser.parse_args()
    if not args.labels or any(c not in range(4) for c in args.labels):
        parser.error("Labels must be 0 rest, 1 open/close, 2 wrist rotation, or 3 finger tapping")
    if args.draws < 1 or not 1 <= args.steps <= 1000 or args.seed < 0:
        parser.error("Expected positive draws, steps in [1,1000], and a nonnegative seed")
    if args.out.suffix != ".npz" or args.out.resolve() == args.checkpoint.resolve():
        parser.error("Use an NPZ output distinct from the checkpoint")
    source = args.source.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip()
    if revision != COMMIT or dirty:
        parser.error("Expected the clean pinned upstream worktree")
    sys.path.insert(0, str(source))
    from motion_generation.belief_diffusion import encode_belief
    from motion_generation.data import CLASS_NAMES, PROTOCOL_NAME
    from motion_generation.models import MotionDenoiser, MotionDiffusion

    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if weights.get("kind") != "belief" or weights.get("condition") != "label" or weights.get("protocol") != PROTOCOL_NAME:
        parser.error("Expected a label-trained belief-diffusion checkpoint")
    subjects = args.subjects * len(args.labels) if len(args.subjects) == 1 else args.subjects
    if len(subjects) != len(args.labels) or any(s not in weights["subjects"] for s in subjects):
        parser.error("Provide one known training participant, or one known participant for each label")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = MotionDenoiser(4 + len(weights["subjects"])).to(device).eval()
    model.load_state_dict(weights["diffusion"])
    schedule = MotionDiffusion().to(device)
    belief = encode_belief(np.eye(4)[args.labels]).repeat_interleave(args.draws, dim=0)
    code = torch.from_numpy((np.array(subjects)[:, None] == np.array(weights["subjects"])[None]).astype(np.float32))
    code = code.repeat_interleave(args.draws, dim=0)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    clips = []
    with torch.no_grad():
        for eeg, subject in zip(belief.split(1024), code.split(1024)):
            eeg, subject = eeg.to(device), subject.to(device)
            condition = torch.cat((eeg, subject), dim=1)
            unconditional = torch.cat((model.null_condition[:4].expand(len(subject), -1), subject), dim=1)
            clips.append(schedule.sample(model, condition, steps=args.steps, guidance=args.guidance,
                                         generator=rng, unconditional=unconditional).cpu().numpy())
    standardized = np.concatenate(clips).reshape(len(args.labels), args.draws, 30, 19)
    physical = standardized * weights["motion_scale"].numpy() + weights["motion_mean"].numpy()
    if not np.isfinite(physical).all():
        raise FloatingPointError("Non-finite generated motion")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, motion=physical, standardized=standardized,
                        labels=args.labels, subjects=subjects, class_names=CLASS_NAMES,
                        fps=30, steps=args.steps, seed=args.seed, guidance=args.guidance,
                        condition="true_label_and_subject", source_commit=COMMIT)
    print(f"Saved {args.out}; {physical.shape}, fingertip meters and raw xyzw quaternions. "
          "Normalize quaternions before rendering. No EEG input was used.")


if __name__ == "__main__":
    main()

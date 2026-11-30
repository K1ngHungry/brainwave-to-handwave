"""Sample a trained A/B/C model from EEG band power and participant IDs alone."""

import argparse
from pathlib import Path

import numpy as np
import torch

from strong_joint_common import COMMIT, OUT, load_upstream
from strong_joint_model import BandPowerEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=OUT / "recommended_model.pt")
    parser.add_argument("--power", type=Path, default=OUT / "development/band_power.npz")
    parser.add_argument("--rows", type=int, nargs="+", default=[0])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--policy", choices=("argmax", "sample"), default="argmax")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT / "joint_sample.npz")
    args = parser.parse_args()
    if args.draws < 1 or args.seed < 0 or args.out.suffix != ".npz":
        parser.error("Use positive draws, a nonnegative seed, and an NPZ output")
    if args.out.resolve() in (args.checkpoint.resolve(), args.power.resolve()):
        parser.error("The output must not overwrite an input")
    load_upstream()
    from motion_generation.models import MotionDenoiser, MotionDiffusion
    from motion_generation.data import CLASS_NAMES
    from motion_generation.band_power import BANDS
    from strong_joint_experiment import draw

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema") not in ("strong-bandpower-joint-v1", "strong-hierarchical-marginal-v1") or saved.get("source_commit") != COMMIT:
        parser.error("Expected a strong joint-learning checkpoint")
    with np.load(args.power, allow_pickle=False) as archive:
        if not np.array_equal(archive["bands"], np.asarray(BANDS)):
            parser.error("EEG band definitions differ from the trained encoder")
        if any(i < 0 or i >= len(archive["subject"]) for i in args.rows):
            parser.error("Input rows are out of range")
        power, subjects = archive["log_power"][args.rows], archive["subject"][args.rows]
    if power.shape != (len(args.rows), 6, 32) or not np.isfinite(power).all():
        parser.error("Expected finite six-band, 32-channel log-power features")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    encoder = BandPowerEncoder(saved["subjects"]).to(device).eval()
    encoder.load_state_dict(saved["encoder"])
    known = saved["subjects"].to(device)
    generator = MotionDenoiser(4 + len(known)).to(device).eval()
    generator.load_state_dict(saved["diffusion"])
    schedule = MotionDiffusion().to(device)
    ids = torch.as_tensor(subjects, dtype=torch.long, device=device)
    action_probability = None
    with torch.no_grad():
        features = torch.as_tensor(power, dtype=torch.float32, device=device)
        if saved["schema"] == "strong-hierarchical-marginal-v1":
            from marginal_joint_model import decisions
            gate_encoder = BandPowerEncoder(saved["subjects"]).to(device).eval()
            gate_encoder.load_state_dict(saved["gate_encoder"])
            gate = gate_encoder(features, ids).argmax(1) != 0
            action_probability = encoder(features, ids)[:, 1:].softmax(1)
            _, chosen = decisions(action_probability, gate)
            probability = chosen.cpu().numpy()
        else:
            probability = encoder(features, ids).softmax(1).cpu().numpy()
    standardized = draw(generator, schedule, probability, ids, known, draws=args.draws, seed=args.seed, policy=args.policy)
    physical = standardized * saved["motion_scale"].numpy() + saved["motion_mean"].numpy()
    if not np.isfinite(physical).all():
        raise FloatingPointError("Non-finite motion")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if action_probability is None else {"action_probability": action_probability.cpu().numpy(), "movement_gate": gate.cpu().numpy()}
    np.savez_compressed(args.out, motion=physical, standardized=standardized, probability=probability,
                        subject=subjects, input_rows=args.rows, class_names=CLASS_NAMES, seed=args.seed,
                        policy=args.policy, steps=50, fps=30, mode=saved["mode"], selected_epoch=saved["epoch"], **extra)
    print(f"Saved {args.out}; shape {physical.shape}, fingertip meters and raw xyzw quaternions. "
          "Inputs were EEG features and participant IDs only. Normalize quaternions before rendering.")


if __name__ == "__main__":
    main()

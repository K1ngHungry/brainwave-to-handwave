"""Three-action inference from prepared MIRepNet EEG; no labels or motion inputs."""

import argparse

import numpy as np
import torch

from foundation_mirepnet import OUT, SubjectClassifier, new_backbone
from finetune_mirepnet import probability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=OUT / "candidate_model.pt")
    parser.add_argument("--waveforms", required=True, help="NPZ: x (N,45,250 or 1000) after matching training-fitted preprocessing, subject (N,)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["schema"] not in ("mirepnet-motion-action-v1", "mirepnet-native-action-v1"):
        raise ValueError("Unexpected checkpoint schema")
    with np.load(args.waveforms) as data:
        x, subject = data["x"], data["subject"]
    n_times = 1000 if saved["schema"] == "mirepnet-native-action-v1" else 250
    if x.ndim != 3 or x.shape[1:] != (45, n_times) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite prepared (N,45,{n_times}) EEG")
    if len(subject) != len(x):
        raise ValueError("Subject rows do not match")
    model = SubjectClassifier(new_backbone(False), saved["subjects"].numpy()).to(device).eval()
    model.load_state_dict(saved["state"], strict=True)
    batch = 64 if n_times == 1000 else 128
    result = probability(model, torch.tensor(x, dtype=torch.float32, device=device), torch.tensor(subject, device=device), batch)
    np.savez_compressed(args.out, action_probability=result, predicted_action=result.argmax(1) + 1, subject=subject)
    print(f"Saved {len(result)} EEG-only three-action predictions to {args.out}")


if __name__ == "__main__":
    main()

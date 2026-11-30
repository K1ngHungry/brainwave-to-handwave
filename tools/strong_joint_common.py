"""Shared provenance and split helpers for the strong-generator joint experiment."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from reproduce_team_final import COMMIT, ROOT, RUN, digest

OUT = ROOT / "runs/motion-joint-strong"
SOURCE = RUN / "jacob-4a807df"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Windows indexers can briefly open a JSON without delete sharing.
    # Keep the old file intact and retry the atomic replacement.
    for attempt in range(30):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(min(.05 * (attempt + 1), .5))


def load_upstream():
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True).strip()
    if revision != COMMIT or dirty:
        raise ValueError("Expected the clean pinned Jacob source")
    sys.path.insert(0, str(SOURCE))
    import motion_generation
    if Path(motion_generation.__file__).resolve().parent.parent != SOURCE:
        raise ImportError("Unexpected motion_generation package")


def lock(path, settings):
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["settings"] != settings:
            raise ValueError(f"Locked settings differ: {path}")
    else:
        write_json(path, {"created_utc": datetime.now(timezone.utc).isoformat(), "settings": settings})
    return digest(path)


def prepare_development():
    """Exclude gap repetition 5 and all test rows; fit motion normalization on 1–4 only."""
    source_pairs = ROOT / "data/processed/motion_pairs_midway.npz"
    source_power = RUN / "artifacts/band_power_midway.npz"
    folder = OUT / "development"
    folder.mkdir(parents=True, exist_ok=True)
    pairs_path, power_path = folder / "pairs.npz", folder / "band_power.npz"
    settings = {
        "source_commit": COMMIT, "source_pairs_sha256": digest(source_pairs),
        "source_power_sha256": digest(source_power), "train_reps": [1, 2, 3, 4],
        "gap_rep_excluded": 5, "validation_rep": 6, "excluded_test_reps": [7, 8],
        "encoder_input": "six-band log power from continuous 1–45 Hz EEG (192 features)",
        "legacy_x": "retained only for upstream archive shape checks; never supplied to either learned model",
        "motion_normalization": "refit on repetitions 1–4 only",
    }
    lock(folder / "protocol.json", settings)
    if pairs_path.exists() or power_path.exists():
        if not (pairs_path.exists() and power_path.exists() and (folder / "manifest.json").exists()):
            raise ValueError("Incomplete development preparation")
        saved = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if digest(pairs_path) != saved["pairs_sha256"] or digest(power_path) != saved["power_sha256"]:
            raise ValueError("Development data changed")
        return pairs_path, power_path
    with np.load(source_pairs, allow_pickle=False) as original:
        rep = original["rep"]
        rows = np.flatnonzero((rep <= 4) | (rep == 6))
        train = rep[rows] <= 4
        data = {k: original[k][rows] for k in ("x", "y", "label", "subject", "rep", "start_s")}
        physical = data["y"].astype(np.float64) * original["motion_scale"] + original["motion_mean"]
        mean = physical[train].mean(axis=(0, 1)).astype(np.float32)
        scale = physical[train].std(axis=(0, 1)).astype(np.float32)
        scale = np.where(scale > 1e-8, scale, 1.).astype(np.float32)
        data.update(y=((physical - mean) / scale).astype(np.float32), motion_mean=mean, motion_scale=scale,
                    protocol=original["protocol"], eeg_channel_names=original["eeg_channel_names"])
    with np.load(source_power, allow_pickle=False) as power:
        np.testing.assert_array_equal(power["subject"][rows], data["subject"])
        np.testing.assert_array_equal(power["start_s"][rows], data["start_s"])
        features = {k: power[k][rows] for k in ("log_power", "subject", "start_s")}
        features["bands"] = power["bands"]
    np.savez_compressed(pairs_path, **data)
    np.savez_compressed(power_path, **features)
    np.save(folder / "source_rows.npy", rows)
    write_json(folder / "manifest.json", {
        "pairs_sha256": digest(pairs_path), "power_sha256": digest(power_path),
        "train_windows": int(train.sum()), "validation_windows": int((~train).sum()),
        "source_rows_sha256": digest(folder / "source_rows.npy"),
        "used_reps": np.unique(data["rep"]).tolist(),
    })
    return pairs_path, power_path


if __name__ == "__main__":
    print(*prepare_development(), sep="\n")

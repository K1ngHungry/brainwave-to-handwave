"""Build fingertip and palm-motion windows paired with cleaned 8–30 Hz EEG."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

PROTOCOL_NAME = "midway"
EEG_BAND = "8-30"
EEG_HZ = 256
EEG_CHANNELS = 32
MOTION_HZ = 30
JOINT_VALUES = 15
MOTION_DIM = JOINT_VALUES + 4
BASELINE_S = 2
BLOCK_S = 6
TRAIN_LAST_REP = 5
VAL_REP = 6
TEST_LAST_REP = 8
MOVEMENT_CLASSES = ("open_close", "wrist_rotation", "finger_tapping")
REST_LABEL = 0
CLASS_NAMES = ("rest", *MOVEMENT_CLASSES)
BLOCK_LABELS = {
    "REST_oc": REST_LABEL,
    "REST_wp": REST_LABEL,
    "REST_ft": REST_LABEL,
    "OPEN_CLOSE_HAND": 1,
    "WRIST_ROTATION": 2,
    "FINGER_GRIP": 3,
}
DEFAULT_PAIRS = Path("data/processed/motion_pairs_midway.npz")
DEFAULT_EEG = Path("data/processed") / f"band_{EEG_BAND}"
DEFAULT_VG = Path("data/raw/zenodo_vg/virtual_glove")
DEFAULT_OFFSETS = Path("time_syncing_VG_EEG/offsets.csv")


def _subject_pairs(raw, vg, offset_s, channel_names, max_gap_s):
    from scipy.spatial.transform import Rotation, Slerp
    from VG_data_prep.process_vg import rot6d_to_matrix

    if raw.info["sfreq"] != EEG_HZ or len(raw.ch_names) != EEG_CHANNELS:
        raise ValueError(f"expected {EEG_CHANNELS} EEG channels at {EEG_HZ} Hz")
    if set(raw.ch_names) != set(channel_names):
        raise ValueError("EEG channel names do not match the other subjects")
    eeg = raw.get_data(picks=list(channel_names)) * 1e6  # volts to microvolts
    bad = np.isin(channel_names, raw.info["bads"])
    eeg[bad] = 0

    time = vg["t_us"] / 1e6 + offset_s
    joints = vg["joints"][:, :, -1, :].reshape(-1, JOINT_VALUES)
    rot6d = vg["palm_rot6d"]
    valid = np.isfinite(time) & np.isfinite(joints).all(axis=1) & np.isfinite(rot6d).all(axis=1)
    valid &= np.linalg.norm(np.cross(rot6d[:, :3], rot6d[:, 3:]), axis=1) > 1e-8
    time, joints, rot6d = time[valid], joints[valid], rot6d[valid]
    if time.size < 2:
        raise ValueError("fewer than two valid hand-tracking frames")
    tracked_rotations = Rotation.from_matrix(rot6d_to_matrix(rot6d))
    rotation = Slerp(time, tracked_rotations)
    # Unwrap signs over the recording so overlapping clips agree on xyzw coordinates.
    tracked_quats = tracked_rotations.as_quat(canonical=True)
    dots = np.sum(tracked_quats[:-1] * tracked_quats[1:], axis=-1)
    tracked_quats[1:] *= np.cumprod(np.where(dots < 0, -1, 1))[:, None]
    gaps = np.diff(time)
    frame_offsets = np.arange(MOTION_HZ) / MOTION_HZ

    annotations = raw.annotations
    anchors = np.sort(annotations.onset[annotations.description == "REST_oc"])
    x, y, labels, reps, starts = [], [], [], [], []
    candidate_count = 0
    for onset, name in zip(annotations.onset, annotations.description):
        if name not in BLOCK_LABELS:
            continue
        label = BLOCK_LABELS[name]
        rep = np.searchsorted(anchors, onset, side="right")
        if not 1 <= rep <= TEST_LAST_REP:
            raise ValueError(f"{name} at {onset:.3f}s is outside repetitions 1–{TEST_LAST_REP}")

        block = round((onset - raw.first_time) * EEG_HZ)
        baseline_start = block - BASELINE_S * EEG_HZ
        first = 2 * EEG_HZ if label == REST_LABEL else EEG_HZ
        for shift in range(first, (BLOCK_S - 1) * EEG_HZ + 1, EEG_HZ // 2):
            candidate_count += 1
            start = block + shift
            end = start + EEG_HZ
            if baseline_start < 0 or end > eeg.shape[1]:
                continue
            eeg_clip = eeg[:, start:end]
            fixation = eeg[:, baseline_start:block]
            if not np.isfinite(eeg_clip).all() or not np.isfinite(fixation).all():
                continue

            start_s = raw.first_time + start / EEG_HZ
            query = start_s + frame_offsets
            if query[0] < time[0] or query[-1] > time[-1]:
                continue
            left = np.searchsorted(time, query[0], side="right") - 1
            right = np.searchsorted(time, query[-1], side="left")
            if np.any(gaps[left:right] > max_gap_s + 1e-9):
                continue

            surrounding = slice(left, right + 1)
            joint_clip = np.column_stack([
                np.interp(query, time[surrounding], values) for values in joints[surrounding].T
            ])
            palm_clip = rotation(query).as_quat()
            preceding = np.searchsorted(time, query, side="right") - 1
            opposite = np.sum(palm_clip * tracked_quats[preceding], axis=-1) < 0
            palm_clip[opposite] *= -1
            x.append(eeg_clip - fixation.mean(axis=1, keepdims=True))
            y.append(np.column_stack((joint_clip, palm_clip)))
            labels.append(label)
            reps.append(rep)
            starts.append(start_s)

    rep = np.asarray(reps, dtype=np.int64)
    train = rep <= TRAIN_LAST_REP
    if not train.any():
        raise ValueError("no usable windows from training repetitions 1–5")
    x = np.stack(x)
    eeg_mean = x[train].mean(axis=(0, 2))
    eeg_std = x[train].std(axis=(0, 2))
    eeg_scale = np.where(eeg_std > 1e-6, eeg_std, 1.0)
    return {
        "x": ((x - eeg_mean[:, None]) / eeg_scale[:, None]).astype(np.float32),
        "y": np.stack(y),
        "label": np.asarray(labels, dtype=np.int64),
        "rep": rep,
        "start_s": np.asarray(starts),
        "eeg_mean": eeg_mean,
        "eeg_scale": eeg_scale,
        "eeg_bad_mask": bad,
    }, candidate_count


def _save_pairs(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        np.savez_compressed(temp_path, **arrays)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def build_pairs(eeg_dir, vg_dir, offsets_path, out, subjects=None, max_gap_s=0.2):
    """Write standardized paired clips and the training-only normalization statistics."""
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("--max-gap-s must be a finite positive number")
    with offsets_path.open(newline="", encoding="utf-8") as source:
        offsets = {int(row["subj"]): float(row["b_s"]) for row in csv.DictReader(source)}
    subjects = sorted(set(subjects) if subjects is not None else offsets)
    if not subjects:
        raise ValueError(f"no subjects listed in {offsets_path}")

    inputs = []
    for subject in subjects:
        if subject not in offsets or not np.isfinite(offsets[subject]):
            raise ValueError(f"no valid EEG/VG time offset for subject {subject:02d}")
        fif = eeg_dir / f"Subj_{subject:02d}_{EEG_BAND}Hz_raw.fif"
        tracking = vg_dir / f"Subj_{subject:02d}_bci_32_gesture.HorizontalLeap_undefined.json"
        if not fif.is_file():
            raise FileNotFoundError(f"{fif}; run eeg_processing/filter_band.py --bands {EEG_BAND} first")
        if not tracking.is_file():
            raise FileNotFoundError(f"{tracking}; extract the MOVING hand-tracking archive first")
        inputs.append((subject, fif, tracking))

    import mne
    from VG_data_prep.process_vg import process_vg

    parts = []
    channel_names = None
    for subject, fif, tracking in inputs:
        try:
            with mne.io.read_raw_fif(fif, verbose="ERROR") as raw:
                if channel_names is None:
                    channel_names = tuple(raw.ch_names)
                part, candidate_count = _subject_pairs(
                    raw, process_vg(tracking), offsets[subject], channel_names, max_gap_s
                )
        except ValueError as error:
            raise ValueError(f"Subj_{subject:02d}: {error}") from error
        count = len(part["rep"])
        part["subject"] = np.full(count, subject, dtype=np.int64)
        parts.append(part)
        print(f"Subj_{subject:02d}: kept {count}/{candidate_count} aligned windows", flush=True)

    arrays = {
        key: np.concatenate([part[key] for part in parts])
        for key in ("x", "y", "label", "rep", "start_s", "subject")
    }
    rep = arrays["rep"]
    train = rep <= TRAIN_LAST_REP
    if not (rep == VAL_REP).any() or not (rep > VAL_REP).any():
        raise ValueError("paired windows must include validation repetition 6 and test repetitions 7–8")
    if np.unique(arrays["label"][train]).size != len(CLASS_NAMES):
        raise ValueError(f"paired training windows must include all {len(CLASS_NAMES)} classes")

    motion_train = arrays["y"][train]
    motion_mean = motion_train.mean(axis=(0, 1)).astype(np.float32)
    motion_std = motion_train.std(axis=(0, 1))
    motion_scale = np.where(motion_std > 1e-8, motion_std, 1.0).astype(np.float32)
    arrays["y"] = ((arrays["y"] - motion_mean) / motion_scale).astype(np.float32)
    arrays.update(motion_mean=motion_mean, motion_scale=motion_scale, protocol=np.asarray(PROTOCOL_NAME),
                  eeg_subject=np.asarray(subjects), eeg_channel_names=np.asarray(channel_names))
    for key in ("eeg_mean", "eeg_scale", "eeg_bad_mask"):
        arrays[key] = np.stack([part[key] for part in parts])

    _save_pairs(out, arrays)
    val_count = np.sum(rep == VAL_REP)
    test_count = np.sum(rep > VAL_REP)
    print(f"Wrote {out} ({train.sum()} train, {val_count} validation, {test_count} test)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg-dir", type=Path, default=DEFAULT_EEG, help=f"default: {DEFAULT_EEG}")
    parser.add_argument("--vg-dir", type=Path, default=DEFAULT_VG)
    parser.add_argument("--offsets", type=Path, default=DEFAULT_OFFSETS)
    parser.add_argument("--out", type=Path, default=DEFAULT_PAIRS, help=f"default: {DEFAULT_PAIRS}")
    parser.add_argument("--subjects", type=int, nargs="+", help="default: all subjects in offsets.csv")
    parser.add_argument("--max-gap-s", type=float, default=0.2, help="maximum tracking gap (default: 0.2 s)")
    args = parser.parse_args()
    try:
        build_pairs(args.eeg_dir, args.vg_dir, args.offsets, args.out, args.subjects, args.max_gap_s)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

"""Band-power EEG condition: filter-bank log power with pooled and per-subject read-outs.

The alternative to the EEGNet encoder. For each paired one-second window:

1. Log variance of each channel in six bands spanning 1-45 Hz (192 values). Movement lowers 8-30 Hz
   power; what separates the actions sits below 8 Hz.
2. z-score within subject, using that subject's training windows.
3. Linear read-outs predict the four conditions (logits) and six log motion amplitudes. One read-out is
   pooled over subjects and one is fit per subject, giving 2 x (4 + 6) = 20 values.

Read-outs are cross-fitted: a held-out window uses models fit on training repetitions 1-5, and a window
in training repetition r uses models fit on the other four. Training conditions are therefore as noisy as
held-out ones, so a generator trained on them does not learn to over-trust the EEG.

    uv run python -m motion_generation.band_power     # writes data/processed/band_power_midway.npz
"""

import argparse
from pathlib import Path

import numpy as np

from .data import CLASS_NAMES, DEFAULT_PAIRS, EEG_CHANNELS, EEG_HZ, JOINT_VALUES, TRAIN_LAST_REP

BANDS = ((1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45))  # Hz
DEFAULT_CLEAN = Path("data/processed/clean")
DEFAULT_POWER = Path("data/processed/band_power_midway.npz")
BUTTER_ORDER = 4  # as eeg_processing/filter_band.py
LOGISTIC_C = 0.01
RIDGE_ALPHA = 100.0
BELIEF_C = 0.1


def build_band_power(pairs_path, clean_dir, out):
    """Write (N, bands, channels) log power for the windows of the paired archive."""
    import mne

    with np.load(pairs_path, allow_pickle=False) as pairs:
        subject, start_s = pairs["subject"], pairs["start_s"]
        channel_names = [str(name) for name in pairs["eeg_channel_names"]]
    log_power = np.zeros((len(subject), len(BANDS), EEG_CHANNELS), dtype=np.float32)
    for s in np.unique(subject):
        fif = clean_dir / f"Subj_{s:02d}_clean_raw.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"{fif}; run eeg_processing/preprocess_general.py first")
        raw = mne.io.read_raw_fif(fif, preload=True, verbose="ERROR")
        if raw.info["sfreq"] != EEG_HZ:
            raise ValueError(f"{fif.name}: expected {EEG_HZ} Hz")
        raw.reorder_channels(channel_names)
        bad = np.isin(channel_names, raw.info["bads"])
        rows = np.flatnonzero(subject == s)
        starts = np.round((start_s[rows] - raw.first_time) * EEG_HZ).astype(int)
        for b, (low, high) in enumerate(BANDS):
            # Filter the continuous recording, then slice (filtering 1 s windows distorts the edges).
            band = raw.copy().filter(low, high, method="iir", phase="zero", verbose="ERROR",
                                     iir_params=dict(order=BUTTER_ORDER, ftype="butter")).get_data() * 1e6
            power = np.stack([band[:, a:a + EEG_HZ].var(axis=1) for a in starts])
            log_power[rows, b] = np.where(bad, 0.0, np.log(power + 1e-12))  # dead channels carry nothing
        print(f"Subj_{s:02d}: {len(rows)} windows, {bad.sum()} dead channels", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, log_power=log_power, bands=np.asarray(BANDS), subject=subject, start_s=start_s)
    print(f"Wrote {out}")


def load_band_power(path, pairs):
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path}; run `python -m motion_generation.band_power` first")
    with np.load(path, allow_pickle=False) as archive:
        if not (np.array_equal(archive["subject"], pairs["subject"])
                and np.array_equal(archive["start_s"], pairs["start_s"])):
            raise ValueError(f"{path} was built from a different paired archive; rebuild it")
        return archive["log_power"]


def _within_subject_z(values, subject, train):
    values = values.astype(np.float64)
    for s in np.unique(subject):
        rows = subject == s
        mean, std = values[rows & train].mean(axis=0), values[rows & train].std(axis=0)
        values[rows] = (values[rows] - mean) / np.where(std > 1e-8, std, 1.0)
    return values


def log_motion_amplitude(pairs):
    """(N, 6) log movement size of each clip: five fingertips (m) and the palm quaternion."""
    motion = pairs["y"] * pairs["motion_scale"] + pairs["motion_mean"]
    tips = motion[..., :JOINT_VALUES].reshape(len(motion), -1, 5, 3)
    quaternion = motion[..., JOINT_VALUES:]
    quaternion = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    amplitude = np.column_stack([np.linalg.norm(tips.std(axis=1), axis=-1),
                                 np.linalg.norm(quaternion.std(axis=1), axis=-1)])
    return np.log(amplitude + 1e-4)


def band_power_condition(pairs, log_power):
    """(N, 20) condition vectors, standardized with training-split statistics."""
    from sklearn.linear_model import LogisticRegression, Ridge

    subject, rep, label = pairs["subject"], pairs["rep"], pairs["label"]
    train = rep <= TRAIN_LAST_REP
    power = _within_subject_z(log_power.reshape(len(log_power), -1), subject, train)
    # Amplitude relative to the subject's usual amplitude, so the read-out cannot score by naming the subject.
    amplitude = _within_subject_z(log_motion_amplitude(pairs), subject, train)

    width = len(CLASS_NAMES) + amplitude.shape[1]
    groups = [np.ones(len(label), bool)] + [subject == s for s in np.unique(subject)]  # pooled, then each subject
    condition = np.zeros((len(label), 2 * width))
    for g, group in enumerate(groups):
        column = 0 if g == 0 else width
        folds = [(group & train & (rep != r), group & (rep == r)) for r in range(1, TRAIN_LAST_REP + 1)]
        folds.append((group & train, group & ~train))
        for fit, apply in folds:
            if not apply.any():
                continue
            classifier = LogisticRegression(C=LOGISTIC_C, class_weight="balanced", max_iter=3000)
            condition[apply, column:column + len(CLASS_NAMES)] = (
                classifier.fit(power[fit], label[fit]).decision_function(power[apply]))
            regressor = Ridge(alpha=RIDGE_ALPHA).fit(power[fit], amplitude[fit])
            condition[apply, column + len(CLASS_NAMES):column + width] = regressor.predict(power[apply])
    mean, std = condition[train].mean(axis=0), condition[train].std(axis=0)
    return ((condition - mean) / np.where(std > 1e-8, std, 1.0)).astype(np.float32)


def condition_belief(pairs, log_power):
    """(N, 4) probability of each condition given the window's EEG, cross-fitted like the read-outs.

    A second logistic regression turns the 20 read-out values into one calibrated distribution.
    """
    from sklearn.linear_model import LogisticRegression

    features = band_power_condition(pairs, log_power)
    rep, label = pairs["rep"], pairs["label"]
    train = rep <= TRAIN_LAST_REP
    folds = [(train & (rep != r), rep == r) for r in range(1, TRAIN_LAST_REP + 1)] + [(train, ~train)]
    belief = np.zeros((len(label), len(CLASS_NAMES)), dtype=np.float32)
    for fit, apply in folds:
        if apply.any():
            classifier = LogisticRegression(C=BELIEF_C, max_iter=3000).fit(features[fit], label[fit])
            belief[apply] = classifier.predict_proba(features[apply])
    return belief


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--out", type=Path, default=DEFAULT_POWER)
    args = parser.parse_args()
    try:
        build_band_power(args.pairs, args.clean_dir, args.out)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

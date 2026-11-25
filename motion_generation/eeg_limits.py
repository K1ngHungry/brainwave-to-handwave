"""How much does the EEG know about the hand, and what limits it? Analyses for the final report.

Every number is computed from the cleaned recordings and the paired archive, with the drift-safe splits of
eeg_classifier.py (test: train on repetitions 1-5, test on 7-8; cv: hold out one of repetitions 1-6 and train
on the development repetitions at least two away).

    uv run python -m motion_generation.eeg_limits      # writes runs/eeg-limits/results.json
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import eeg_classifier as ec
from .band_power import (
    BANDS,
    BUTTER_ORDER,
    DEFAULT_CLEAN,
    DEFAULT_POWER,
    _within_subject_z,
    condition_belief,
    load_band_power,
    log_motion_amplitude,
)
from .data import (
    CLASS_NAMES,
    DEFAULT_PAIRS,
    EEG_CHANNELS,
    EEG_HZ,
    TRAIN_LAST_REP,
    VAL_REP,
)
from .experiment import load_pairs

DEFAULT_OUT = Path("runs/eeg-limits/results.json")
DEFAULT_BLOCKS = Path("data/processed/band_power_all_blocks.npz")
MIDWAY_CHECKPOINT = Path("runs/motion-midway-3label/models.pt")
LEFT_CENTRAL = ("C3", "CP1", "CP5", "FC1", "FC5")  # over the motor area that controls the right hand
CENTRAL = ("Cz", "C3", "C4", "FC1", "FC2", "FC5", "FC6", "CP1", "CP2", "CP5", "CP6")
# Cue -> (condition, imagined). Each repetition runs these nine blocks in this order.
BLOCKS = {"REST_oc": (0, 0), "IMAGINE_OPEN_CLOSE_HAND": (1, 1), "OPEN_CLOSE_HAND": (1, 0),
          "REST_wp": (0, 0), "IMAGINE_WRIST_ROTATION": (2, 1), "WRIST_ROTATION": (2, 0),
          "REST_ft": (0, 0), "IMAGINE_FINGER_GRIP": (3, 1), "FINGER_GRIP": (3, 0)}
LOW, MID, HIGH = [0, 1], [2, 3, 4], [5]  # indices into BANDS: 1-8, 8-30 and 30-45 Hz
BAND_SETS = {"1-8": LOW, "8-30": MID, "30-45": HIGH, "1-45": LOW + MID + HIGH}


def build_all_blocks(clean_dir, channel_names, out):
    """Log band power of 1 s windows from every rest, imagined and executed block of all eleven subjects."""
    import mne

    rows, power, dead = [], [], {}
    for fif in sorted(clean_dir.glob("Subj_*_clean_raw.fif")):
        s = int(fif.name[5:7])
        raw = mne.io.read_raw_fif(fif, preload=True, verbose="ERROR")
        raw.reorder_channels(channel_names)
        bad = np.isin(channel_names, raw.info["bads"])
        dead[s] = bad
        cues = raw.annotations
        anchors = np.sort(cues.onset[cues.description == "REST_oc"])
        starts = []
        for onset, name in zip(cues.onset, cues.description):
            if name not in BLOCKS:
                continue
            for k in range(9):  # windows start 1.0, 1.5, ..., 5.0 s after the cue, as in the paired archive
                first = round((onset + 1 + 0.5 * k - raw.first_time) * EEG_HZ)
                if first + EEG_HZ <= raw.n_times:
                    starts.append(first)
                    rows.append((s, np.searchsorted(anchors, onset, side="right"), *BLOCKS[name],
                                 onset + 1 + 0.5 * k, onset))
        values = np.zeros((len(starts), len(BANDS), EEG_CHANNELS), dtype=np.float32)
        for b, (low, high) in enumerate(BANDS):
            band = raw.copy().filter(low, high, method="iir", phase="zero", verbose="ERROR",
                                     iir_params={"order": BUTTER_ORDER, "ftype": "butter"}).get_data() * 1e6
            values[:, b] = np.where(bad, 0.0, np.log(np.stack([band[:, a:a + EEG_HZ].var(axis=1) for a in starts]) + 1e-12))
        power.append(values)
        print(f"Subj_{s:02d}: {len(starts)} windows, {bad.sum()} dead channels", flush=True)
    rows = np.array(rows, dtype=np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, log_power=np.concatenate(power), subject=rows[:, 0].astype(int),
                        rep=rows[:, 1].astype(int), label=rows[:, 2].astype(int), imagined=rows[:, 3].astype(bool),
                        start_s=rows[:, 4], cue_s=rows[:, 5], dead=np.stack([dead[s] for s in sorted(dead)]),
                        dead_subject=np.array(sorted(dead)))
    print(f"Wrote {out}")


def decode(features, subject, target, fit, apply):
    """Per-subject logistic regression on standardized features. Predictions for `apply` rows, -1 elsewhere."""
    from sklearn.linear_model import LogisticRegression

    predicted = np.full(len(target), -1)
    for s in np.unique(subject):
        rows = subject == s
        if not (rows & apply).any():
            continue
        x = ec._standardize(features[rows].reshape(rows.sum(), -1), (rows & fit)[rows])
        model = LogisticRegression(C=ec.REGULARIZATION, class_weight="balanced", max_iter=3000)
        predicted[rows & apply] = model.fit(x[(rows & fit)[rows]], target[rows & fit]).predict(x[(rows & apply)[rows]])
    return predicted


def crossvalidated(features, subject, rep, target, use, train_use=None):
    """Balanced accuracy with the gap split: `use` rows are scored, `train_use` rows train (default: the same)."""
    train_use = use if train_use is None else train_use
    predicted = np.full(len(target), -1)
    for fit, apply in ec.splits(rep, "cv"):
        predicted[apply & use] = decode(features, subject, target, fit & train_use, apply & use)[apply & use]
    scored = use & (rep <= VAL_REP)
    return ec.balanced_accuracy(target[scored], predicted[scored]), predicted


def bits(probability, truth):
    """Information about `truth` in calibrated probabilities: label entropy minus cross-entropy, in bits."""
    prior = np.bincount(truth, minlength=probability.shape[1]) / len(truth)
    entropy = -np.sum(prior[prior > 0] * np.log2(prior[prior > 0]))
    cross = -np.mean(np.log2(probability[np.arange(len(truth)), truth] + 1e-12))
    return float(entropy - cross), float(entropy)


def information(probability, label, trial, samples=500):
    """Bits about the four conditions, about rest vs movement, and about the action given movement."""
    moving = label != ec.REST
    action = probability[:, 1:] / probability[:, 1:].sum(axis=1, keepdims=True)
    parts = {"conditions": lambda r: bits(probability[r], label[r]),
             "rest_vs_movement": lambda r: bits(np.column_stack([probability[r, 0], 1 - probability[r, 0]]),
                                                moving[r].astype(int)),
             "actions": lambda r: bits(action[r][moving[r]], label[r][moving[r]] - 1)}
    out = {name: dict(zip(("bits", "entropy"), f(np.arange(len(label))))) for name, f in parts.items()}
    rng = np.random.default_rng(0)
    ids, inverse = np.unique(trial, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    draws = {name: [] for name in parts}
    for _ in range(samples):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        for name, f in parts.items():
            draws[name].append(f(rows)[0])
    for name in parts:
        out[name]["se"] = float(np.std(draws[name]))
    return out


def recalibrate(probability, prior):
    """Posteriors from a classifier fit with balanced class weights, re-weighted to the real class frequencies."""
    weighted = probability * prior
    return weighted / weighted.sum(axis=1, keepdims=True)


def analyse(pairs, log_power, blocks, channel_names, seeds):
    from sklearn.linear_model import Ridge

    from .metrics import _motion_features, fit_motion_classifier

    subject, rep, label, start_s = (pairs[key] for key in ("subject", "rep", "label", "start_s"))
    train, test, moving = rep <= TRAIN_LAST_REP, rep > VAL_REP, label != ec.REST
    trial = ec.trial_ids(subject, rep, label, start_s)
    prior = np.bincount(label[train], minlength=len(CLASS_NAMES)) / train.sum()
    flat = log_power.reshape(len(label), -1)
    results = {"class_names": CLASS_NAMES, "bands_hz": BANDS, "windows": {"train": int(train.sum()), "test": int(test.sum())},
               "trials": {"train_movement": len(np.unique(trial[train & moving])), "test": len(np.unique(trial[test])),
                          "test_movement": len(np.unique(trial[test & moving]))}}

    # 1. Electrodes that carry no signal.
    live = ~blocks["dead"]
    results["channels"] = {int(s): {"live": int(row.sum()), "live_central": int(sum(row[channel_names.index(c)] for c in CENTRAL)),
                                    "live_left_central": int(sum(row[channel_names.index(c)] for c in LEFT_CENTRAL))}
                           for s, row in zip(blocks["dead_subject"], live)}

    # 2. Test accuracy of each decoder, and of the same question asked of the hand motion.
    def summary(probability):
        predicted = probability[test].argmax(axis=1)
        return {"accuracy": ec.scores(probability[test], label[test], 4),
                "plain": {"conditions": float((predicted == label[test]).mean()),  # not class-balanced, as in metrics.py
                          "rest_vs_movement": float(((predicted != ec.REST) == moving[test]).mean())},
                "se": ec.block_bootstrap(probability[test], label[test], trial[test], 4),
                "per_subject": {int(s): ec.scores(probability[test & (subject == s)], label[test & (subject == s)], 4)
                                for s in np.unique(subject)}}

    belief = condition_belief(pairs, log_power)
    two_stage = np.full(belief.shape, np.nan)
    two_stage[test] = ec.predict(log_power, subject, label, train, test)[test]
    motion_classifier = fit_motion_classifier(pairs["y"][train], label[train])
    motion = motion_classifier.predict_proba(_motion_features(pairs["y"]))
    results["decoding"] = {"belief": summary(belief), "two_stage": summary(two_stage), "hand_motion": summary(motion)}
    control = [ec.scores(ec.predict(ec.drift_control(subject, start_s, seed), subject, label, train, test, [0])[test],
                         label[test], 4) for seed in range(seeds)]
    results["decoding"]["no_signal_control"] = {key: float(np.mean([c[key] for c in control])) for key in control[0]}
    if MIDWAY_CHECKPOINT.is_file():  # frozen features of the midway EEGNet encoder, read out the same way
        import torch

        from .experiment import load_models

        features = load_models(MIDWAY_CHECKPOINT, pairs, torch.device("cpu"))[0].numpy()
        predicted = decode(features, subject, label, train, test)[test]
        results["decoding"]["midway_eegnet_features"] = {
            "conditions": ec.balanced_accuracy(label[test], predicted),
            "rest_vs_movement": ec.balanced_accuracy(moving[test], predicted != ec.REST)}

    # 3. Information in bits.
    results["information"] = {
        "belief": information(belief[test], label[test], trial[test]),
        "two_stage": information(recalibrate(two_stage[test], prior * len(prior)), label[test], trial[test]),
        "hand_motion": information(recalibrate(motion[test], prior * len(prior)), label[test], trial[test]),
        "belief_per_subject": {int(s): information(belief[test & (subject == s)], label[test & (subject == s)],
                                                   trial[test & (subject == s)], samples=1)["conditions"]["bits"]
                               for s in np.unique(subject)}}

    # 4. Learning curve: every subset of the five training repetitions.
    curve = {}
    for k in range(1, TRAIN_LAST_REP + 1):
        runs = []
        for subset in itertools.combinations(range(1, TRAIN_LAST_REP + 1), k):
            probability = ec.predict(log_power, subject, label, np.isin(rep, subset), test)[test]
            runs.append({"reps": subset, **ec.scores(probability, label[test], 4)})
        curve[k] = {"runs": runs, **{key: float(np.mean([r[key] for r in runs])) for key in ("conditions", "rest_vs_movement", "actions")}}
    results["learning_curve"] = curve

    # 5. What moves the features: the condition, the repetition (slow drift), or the trial.
    z = _within_subject_z(flat, subject, np.ones(len(label), bool))

    def explained(groups, rows):
        values, total = z[rows], np.square(z[rows] - z[rows].mean(axis=0)).sum(axis=0)
        between = sum((groups[rows] == g).sum() * np.square(values[groups[rows] == g].mean(axis=0) - values.mean(axis=0))
                      for g in np.unique(groups[rows]))
        return between / np.where(total > 0, total, np.nan)

    shares = {"condition": [], "repetition": [], "trial": [], "linear_trend": []}
    for s in np.unique(subject):
        rows = subject == s
        for name, groups in (("condition", label), ("repetition", rep), ("trial", trial)):
            shares[name].append(float(np.nanmean(explained(groups, rows))))
        clock = (start_s[rows] - start_s[rows].mean()) / start_s[rows].std()
        centered = z[rows] - z[rows].mean(axis=0)
        slope_share = np.square(clock @ centered) / (len(clock) * np.square(centered).sum(axis=0) + 1e-12)
        shares["linear_trend"].append(float(np.mean(slope_share[np.square(centered).sum(axis=0) > 0])))
    results["variance_explained"] = {name: {"mean": float(np.mean(v)), "per_subject": v} for name, v in shares.items()}

    # 6. The same classifier under three evaluation protocols, on EEG and on features with no EEG in them.
    dev = rep <= VAL_REP

    def protocol(features, name):
        x = features.reshape(len(label), -1)
        if name == "within_repetition":  # z-score each repetition on its own, train on all other repetitions
            x = _within_subject_z(x, subject * 10 + rep, np.ones(len(label), bool))
        folds = ec.splits(rep, "cv") if name == "gap" else [(dev & (rep != r), rep == r) for r in range(1, VAL_REP + 1)]
        predicted, action = np.full(len(label), -1), np.full(len(label), -1)
        for fit, apply in folds:
            predicted[apply] = decode(x, subject, label, fit, apply)[apply]
            action[apply & moving] = decode(x, subject, label, fit & moving, apply & moving)[apply & moving]
        return {"conditions": ec.balanced_accuracy(label[dev], predicted[dev]),
                "actions": ec.balanced_accuracy(label[dev & moving], action[dev & moving])}

    results["protocols"] = {}
    for name in ("within_repetition", "adjacent", "gap"):
        runs = [protocol(ec.drift_control(subject, start_s, seed), name) for seed in range(seeds)]
        results["protocols"][name] = {"eeg": protocol(log_power, name),
                                      "no_signal": {key: float(np.mean([r[key] for r in runs])) for key in runs[0]},
                                      "no_signal_se": {key: float(np.std([r[key] for r in runs]) / np.sqrt(seeds)) for key in runs[0]}}

    # 7. Which bands and which pairs of conditions (gap cross-validation).
    results["bands"] = {name: {"rest_vs_movement": crossvalidated(log_power[:, ix], subject, rep, moving.astype(int), np.ones(len(label), bool))[0],
                               "actions": crossvalidated(log_power[:, ix], subject, rep, label, moving)[0]}
                        for name, ix in BAND_SETS.items()}
    results["pairs"] = {f"{CLASS_NAMES[a]} vs {CLASS_NAMES[b]}": crossvalidated(log_power, subject, rep, label, np.isin(label, [a, b]))[0]
                        for a, b in itertools.combinations(range(len(CLASS_NAMES)), 2)}

    # 8. Per-subject effect of movement on log power: sign, band, and place on the scalp.
    def effect(a, b):
        return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(0.5 * (a.var(axis=0) + b.var(axis=0)) + 1e-12)

    wrist, tapping = CLASS_NAMES.index("wrist_rotation"), CLASS_NAMES.index("finger_tapping")
    left = [channel_names.index(c) for c in LEFT_CENTRAL]
    results["effects"] = {}
    for s in np.unique(subject):
        rows, alive = (subject == s) & dev, live[list(blocks["dead_subject"]).index(s)]
        move = effect(log_power[rows & moving], log_power[rows & ~moving])  # (bands, channels)
        action = effect(log_power[rows & (label == wrist)], log_power[rows & (label == tapping)])[LOW][:, alive]
        here, elsewhere = [c for c in left if alive[c]], [c for c in np.flatnonzero(alive) if c not in left]
        results["effects"][int(s)] = {
            "move_minus_rest_by_band": move[:, alive].mean(axis=1).tolist(),
            "mid_band_left_central": float(move[MID][:, here].mean()) if here else None,
            "mid_band_elsewhere": float(move[MID][:, elsewhere].mean()),
            "wrist_minus_tapping_low": float(action.mean()),
            "wrist_minus_tapping_same_sign": float((np.sign(action) == np.sign(action.mean())).mean())}

    # 9. Imagined movement: is it decodable, and does it predict executed movement?
    b_subject, b_rep, b_label, imagined = (blocks[key] for key in ("subject", "rep", "label", "imagined"))
    paired_subjects = np.isin(b_subject, np.unique(subject))
    low = blocks["log_power"][:, LOW]
    b_moving, executed = b_label != ec.REST, ~imagined
    rest = executed & ~b_moving
    results["imagery"] = {
        "rest_vs_executed": crossvalidated(blocks["log_power"], b_subject, b_rep, b_moving.astype(int), executed & paired_subjects)[0],
        "rest_vs_imagined": crossvalidated(blocks["log_power"], b_subject, b_rep, b_moving.astype(int), (rest | imagined) & paired_subjects)[0],
        "executed_vs_imagined": crossvalidated(blocks["log_power"], b_subject, b_rep, imagined.astype(int), b_moving & paired_subjects)[0],
        "imagined_actions": crossvalidated(low, b_subject, b_rep, b_label, imagined & paired_subjects)[0]}
    use = executed & b_moving & paired_subjects
    own, own_predicted = crossvalidated(low, b_subject, b_rep, b_label, use)
    transfer, transfer_predicted = crossvalidated(low, b_subject, b_rep, b_label, use, train_use=imagined & paired_subjects)
    scored = use & (b_rep <= VAL_REP)
    results["imagery"]["executed_actions_trained_on_executed"] = own
    results["imagery"]["executed_actions_trained_on_imagined"] = transfer
    results["imagery"]["per_subject"] = {
        int(s): [ec.balanced_accuracy(b_label[scored & (b_subject == s)], p[scored & (b_subject == s)])
                 for p in (own_predicted, transfer_predicted)] for s in np.unique(subject)}

    # 10. Beyond the condition: does band power predict how large the movement is?
    amplitude = _within_subject_z(log_motion_amplitude(pairs), subject * 10 + label, train)  # relative to subject and condition
    x = _within_subject_z(flat, subject, train)
    rows_fit, rows_test = train & moving, test & moving
    predicted = np.zeros_like(amplitude)
    for s in np.unique(subject):
        rows = subject == s
        predicted[rows] = Ridge(alpha=100.0).fit(x[rows & rows_fit], amplitude[rows & rows_fit]).predict(x[rows])
    residual = np.square(amplitude[rows_test] - predicted[rows_test]).sum(axis=0)
    results["amplitude_r2"] = float(np.mean(1 - residual / np.square(amplitude[rows_test]).sum(axis=0)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--band-power", type=Path, default=DEFAULT_POWER)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--blocks", type=Path, default=DEFAULT_BLOCKS, help="cache of all-block band power")
    parser.add_argument("--seeds", type=int, default=8, help="random walks averaged in the no-signal controls")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        pairs = load_pairs(args.pairs)
        log_power = load_band_power(args.band_power, pairs)
        with np.load(args.pairs, allow_pickle=False) as archive:
            channel_names = [str(name) for name in archive["eeg_channel_names"]]
        if not args.blocks.is_file():
            build_all_blocks(args.clean_dir, channel_names, args.blocks)
        with np.load(args.blocks, allow_pickle=False) as archive:
            blocks = {key: archive[key] for key in archive.files}
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    results = analyse(pairs, log_power, blocks, channel_names, args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

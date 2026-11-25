"""Classify the condition (rest, open/close, wrist rotation, finger tapping) from one second of EEG.

Two logistic regressions per subject on log band power (see band_power.py), z-scored with that subject's
training windows:

1. rest vs movement, from all six bands (1-45 Hz);
2. which action, given movement, from the two bands below 8 Hz, the only ones that separate the actions.

P(rest) = 1 - p_move and P(action) = p_move * P(action | movement), under equal priors for the conditions.
`--classes 3` merges open/close and finger tapping into one "fingers" condition after prediction.
`--drop-open-close` removes the open/close windows from training and test: rest / wrist rotation / tapping.

Evaluation. The protocol runs the blocks in the same order in every repetition, so a slow drift in the
recording carries information about the position in the cycle, and therefore about the condition. Features
with no EEG in them (`--control drift`: random walks) then score far from chance if features are normalized
within a repetition, detrended, or if training uses the repetitions next to the test one. They score at
chance when normalization uses training repetitions only and one repetition separates training from test:

- cv:   hold out each of repetitions 1-6 in turn, training on the development repetitions at least two away;
- test: train on repetitions 1-5, test on 7-8 (repetition 6 is the gap).

    uv run python -m motion_generation.eeg_classifier                  # cv
    uv run python -m motion_generation.eeg_classifier --split test
    uv run python -m motion_generation.eeg_classifier --control drift  # must print chance
"""

import argparse
from pathlib import Path

import numpy as np

from .band_power import BANDS, DEFAULT_POWER, load_band_power
from .data import CLASS_NAMES, DEFAULT_PAIRS, TRAIN_LAST_REP, VAL_REP
from .experiment import load_pairs

ACTION_BANDS = [b for b, (_, high) in enumerate(BANDS) if high <= 8]  # 1-4 and 4-8 Hz
REGULARIZATION = 0.03  # inverse L2 strength of both regressions
GAP = 1  # repetitions left out between training and test
REST = CLASS_NAMES.index("rest")
FINGERS = [CLASS_NAMES.index("open_close"), CLASS_NAMES.index("finger_tapping")]


def splits(rep, split):
    """[(fit rows, apply rows)] for `cv` or `test`."""
    if split == "test":
        return [(rep <= TRAIN_LAST_REP, rep > VAL_REP)]
    dev = rep <= VAL_REP
    return [(dev & (np.abs(rep - r) > GAP), rep == r) for r in range(1, VAL_REP + 1)]


def _standardize(features, fit):
    mean, std = features[fit].mean(axis=0), features[fit].std(axis=0)
    return (features - mean) / np.where(std > 1e-8, std, 1.0)


def predict(log_power, subject, label, fit, apply, action_bands=ACTION_BANDS):
    """(N, conditions) probabilities for the `apply` rows (NaN elsewhere), from models fit on the `fit` rows.

    Labels are 0 for rest and 1.. for the actions."""
    from sklearn.linear_model import LogisticRegression

    def regression(x, y):
        return LogisticRegression(C=REGULARIZATION, class_weight="balanced", max_iter=3000).fit(x, y)

    moving = label != REST
    actions = list(range(1, int(label.max()) + 1))
    probability = np.full((len(label), len(actions) + 1), np.nan)
    for s in np.unique(subject):
        rows, train = subject == s, (subject == s) & fit
        out = rows & apply
        if not out.any():
            continue
        everything = _standardize(log_power[rows].reshape(rows.sum(), -1), train[rows])
        low = _standardize(log_power[rows][:, action_bands].reshape(rows.sum(), -1), train[rows])
        fit_s, out_s = train[rows], out[rows]
        move = regression(everything[fit_s], moving[train]).predict_proba(everything[out_s])[:, 1]
        # The balanced fit assumes rest and movement are equally likely; all conditions but one are movement.
        move = len(actions) * move / (len(actions) * move + 1 - move)
        model = regression(low[fit_s & moving[rows]], label[train & moving])
        action = np.zeros((out_s.sum(), len(actions)))  # an action absent from this subject's training rows stays at 0
        action[:, model.classes_ - 1] = model.predict_proba(low[out_s])
        probability[out, REST] = 1 - move
        probability[np.ix_(out, actions)] = move[:, None] * action
    return probability


def merge_fingers(probability):
    """(N, 3) probabilities of rest / fingers / wrist rotation under equal priors for the three."""
    wrist = CLASS_NAMES.index("wrist_rotation")
    merged = np.column_stack([probability[:, REST], probability[:, FINGERS].mean(axis=1), probability[:, wrist]])
    return merged / merged.sum(axis=1, keepdims=True)


def trial_ids(subject, rep, label, start_s):
    """One id per cued block: consecutive windows of a subject with the same condition."""
    order = np.lexsort((start_s, subject))
    new = np.ones(len(order), bool)
    new[1:] = ((subject[order][1:] != subject[order][:-1]) | (label[order][1:] != label[order][:-1])
               | (rep[order][1:] != rep[order][:-1]) | (np.diff(start_s[order]) > 0.75))
    ids = np.empty(len(order), int)
    ids[order] = np.cumsum(new)
    return ids


def accumulate(probability, trial, start_s):
    """Probabilities from the evidence of every window since the cue (running product within the trial)."""
    out = np.full_like(probability, np.nan)
    scored = ~np.isnan(probability[:, 0])
    for t in np.unique(trial[scored]):
        rows = np.flatnonzero(scored & (trial == t))
        rows = rows[np.argsort(start_s[rows])]
        log = np.cumsum(np.log(probability[rows] + 1e-9), axis=0)
        out[rows] = np.exp(log - log.max(axis=1, keepdims=True))
    return out / out.sum(axis=1, keepdims=True)


def balanced_accuracy(truth, predicted):
    return float(np.mean([(predicted[truth == c] == c).mean() for c in np.unique(truth)]))


def scores(probability, label, classes):
    """Balanced accuracies: all conditions, rest vs movement, and among the actions for movement windows."""
    if classes == 3:
        probability, label = merge_fingers(probability), np.array([0, 1, 2, 1])[label]
    predicted, moving = probability.argmax(axis=1), label != REST
    return {
        "conditions": balanced_accuracy(label, predicted),
        "rest_vs_movement": balanced_accuracy(moving, predicted != REST),
        "actions": balanced_accuracy(label[moving], probability[moving][:, 1:].argmax(axis=1) + 1),
    }


def block_bootstrap(probability, label, trial, classes, samples=500, seed=0):
    """Standard errors from resampling whole trials: windows within a trial are not independent."""
    rng = np.random.default_rng(seed)
    ids, inverse = np.unique(trial, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    draws = []
    for _ in range(samples):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        draws.append(list(scores(probability[rows], label[rows], classes).values()))
    return dict(zip(("conditions", "rest_vs_movement", "actions"), np.std(draws, axis=0)))


def drift_control(subject, start_s, seed, width=64):
    """(N, 1, width) features with no EEG in them: one random walk in time per subject and feature."""
    rng = np.random.default_rng(seed)
    features = np.zeros((len(subject), 1, width))
    for s in np.unique(subject):
        rows = np.flatnonzero(subject == s)
        rows = rows[np.argsort(start_s[rows])]
        step = np.sqrt(np.maximum(np.diff(start_s[rows], prepend=start_s[rows][0]), 1e-3))
        features[rows, 0] = np.cumsum(rng.normal(size=(len(rows), width)) * step[:, None], axis=0)
    return features


def evaluate(log_power, pairs, split, classes, action_bands=ACTION_BANDS):
    subject, rep, label, start_s = (pairs[key] for key in ("subject", "rep", "label", "start_s"))
    probability = np.full((len(label), int(label.max()) + 1), np.nan)
    for fit, apply in splits(rep, split):
        probability[apply] = predict(log_power, subject, label, fit, apply, action_bands)[apply]
    keep = ~np.isnan(probability[:, 0])
    trial = trial_ids(subject, rep, label, start_s)
    rows = {"one second": probability, "since the cue": accumulate(probability, trial, start_s)}
    return {name: (scores(p[keep], label[keep], classes), block_bootstrap(p[keep], label[keep], trial[keep], classes))
            for name, p in rows.items()}, probability


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--band-power", type=Path, default=DEFAULT_POWER)
    parser.add_argument("--split", choices=["cv", "test"], default="cv")
    parser.add_argument("--classes", type=int, choices=[3, 4], default=4, help="3 merges open/close and tapping")
    parser.add_argument("--drop-open-close", action="store_true", help="classify rest / wrist rotation / tapping only")
    parser.add_argument("--control", choices=["none", "drift"], default="none", help="drift: features without EEG")
    parser.add_argument("--seeds", type=int, default=8, help="random walks averaged by --control drift")
    parser.add_argument("--out", type=Path, help="save the probabilities as .npy")
    args = parser.parse_args()
    try:
        pairs = load_pairs(args.pairs)
        log_power = load_band_power(args.band_power, pairs)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    pairs = {key: pairs[key] for key in ("subject", "rep", "label", "start_s")}
    conditions = args.classes
    if args.drop_open_close:
        if args.classes == 3:
            parser.error("--drop-open-close already leaves three conditions; use it without --classes 3")
        keep = pairs["label"] != CLASS_NAMES.index("open_close")
        pairs, log_power = {key: value[keep] for key, value in pairs.items()}, log_power[keep]
        pairs["label"] = np.unique(pairs["label"], return_inverse=True)[1]  # rest 0, wrist rotation 1, tapping 2
        conditions = 3
    chance = {"conditions": 1 / conditions, "rest_vs_movement": 0.5, "actions": 1 / (conditions - 1)}
    print("chance: " + "  ".join(f"{key} {value:.3f}" for key, value in chance.items()))
    if args.control == "drift":
        runs = [evaluate(drift_control(pairs["subject"], pairs["start_s"], seed), pairs, args.split, args.classes,
                         action_bands=[0])[0]["one second"][0] for seed in range(args.seeds)]
        for key in chance:
            values = np.array([run[key] for run in runs])
            print(f"drift control, {key}: {values.mean():.3f} ± {values.std() / np.sqrt(len(values)):.3f}")
        return
    results, probability = evaluate(log_power, pairs, args.split, args.classes)
    for name, (score, error) in results.items():
        print(f"{name:>14}: " + "  ".join(f"{key} {score[key]:.3f} ± {error[key]:.3f}" for key in chance))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, probability.astype(np.float32))
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

"""Compare EEG-based motion retrieval and action-conditioned flow on held-out repetitions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from .action_decoder import band_power_features, decode_actions
from .action_flow import fit_action_flow, sample_action_flow
from .data import CLASS_NAMES, DEFAULT_PAIRS, TRAIN_LAST_REP, VAL_REP
from .eeg_guidance import PACKAGED_CHECKPOINT, shuffled_indices
from .experiment import DEFAULT_RUN, device_for, encode, load_models, load_pairs, nonnegative_float, positive_int
from .metrics import evaluate_motion, fit_motion_classifier


RETRIEVAL_COUNTS = (1, 3, 5, 10, 20)


def training_groups(subjects, train):
    return {subject: np.flatnonzero(train & (subjects == subject)) for subject in np.unique(subjects)}


def retrieve_neighbors(descriptors, groups, queries, subjects, count):
    """Find each query's nearest measured training windows of the same participant."""
    neighbors = np.empty((len(queries), count), dtype=np.intp)
    for subject in np.unique(subjects[queries]):
        rows = np.flatnonzero(subjects[queries] == subject)
        pool = groups[subject]
        distances = pairwise_distances(descriptors[queries[rows]], descriptors[pool])
        order = np.argsort(distances, axis=1, kind="stable")
        neighbors[rows] = pool[order[:, :count]]
    return neighbors


def sample_neighbors(neighbors, draws, count):
    choices = (draws * count).astype(np.intp)
    return np.take_along_axis(neighbors, choices, axis=1)


def random_training_indices(groups, subjects, draws):
    indices = np.empty(draws.shape, dtype=np.intp)
    for subject in np.unique(subjects):
        rows = np.flatnonzero(subjects == subject)
        pool = groups[subject]
        indices[rows] = pool[(draws[rows] * len(pool)).astype(np.intp)]
    return indices


def select_retrieval(descriptors, pairs, groups, validation, classifier, count, args):
    queries = np.flatnonzero(validation)
    draws = np.random.default_rng(args.seed + 1).random((len(queries), args.validation_samples))
    metric_args = (pairs["y"][validation], pairs["label"][validation],
                   pairs["motion_mean"], pairs["motion_scale"], classifier)
    candidates = []
    for name, features in descriptors.items():
        neighbors = retrieve_neighbors(features, groups, queries, pairs["subject"], count)
        for k in RETRIEVAL_COUNTS:
            if k <= count:
                clips = pairs["y"][sample_neighbors(neighbors, draws, k)]
                metrics = evaluate_motion(clips, *metric_args)
                candidates.append({
                    "features": name, "neighbors": k, "task_macro_accuracy": metrics["task_macro_accuracy"],
                    "movement_macro_accuracy": metrics["movement_macro_accuracy"], "mse_mean": metrics["mse_mean"],
                })
    selected = max(candidates, key=lambda x: (x["task_macro_accuracy"], x["movement_macro_accuracy"], -x["mse_mean"]))
    return selected, candidates


def test_retrieval(features, count, pairs, groups, queries, shuffled, metric_args, args):
    draws = np.random.default_rng(args.seed).random((len(queries), args.samples))
    neighbors = retrieve_neighbors(features, groups, queries, pairs["subject"], count)
    indices = {
        "matched": sample_neighbors(neighbors, draws, count),
        "shuffled": sample_neighbors(neighbors[shuffled], draws, count),
        "no_eeg": random_training_indices(groups, pairs["subject"][queries], draws),
    }
    return {name: evaluate_motion(pairs["y"][ids], *metric_args) for name, ids in indices.items()}


def test_action_flow(model, actions, prior, shuffled, metric_args, args, device):
    no_eeg = np.random.default_rng(args.seed).choice(len(CLASS_NAMES), size=len(actions), p=prior)
    conditions = {"matched": actions, "shuffled": actions[shuffled], "no_eeg": no_eeg}
    results = {}
    for name, predicted_actions in conditions.items():
        clips = sample_action_flow(model, predicted_actions, args, device)
        results[name] = evaluate_motion(clips, *metric_args)
        print(f"action flow {name:8s}  action macro {results[name]['movement_macro_accuracy']:.1%}", flush=True)
    return results


def run(args):
    torch.manual_seed(args.seed)
    pairs = load_pairs(args.pairs)
    device = device_for(args.device)
    train = pairs["rep"] <= TRAIN_LAST_REP
    validation = pairs["rep"] == VAL_REP
    test = pairs["rep"] > VAL_REP
    labels, subjects = pairs["label"], pairs["subject"]
    for mask in (train, validation, test):
        if set(labels[mask]) != set(range(len(CLASS_NAMES))):
            raise ValueError("Every split must have rest and all three actions")
    queries = np.flatnonzero(test)
    shuffled = shuffled_indices(subjects[test], args.seed)
    classifier = fit_motion_classifier(pairs["y"][train], labels[train])
    metric_args = (pairs["y"][test], labels[test], pairs["motion_mean"], pairs["motion_scale"], classifier)

    encoder, _, _ = load_models(args.checkpoint, pairs, device)
    embeddings = encode(encoder, torch.from_numpy(pairs["x"]).float(), args.batch_size, device).numpy()
    probabilities, decoder = decode_actions(pairs["x"], embeddings, labels, subjects, train, validation)
    decoded = probabilities.argmax(axis=1)
    prior = np.bincount(decoded[validation], minlength=len(CLASS_NAMES)) / validation.sum()
    recalls = [float((decoded[test & (labels == index)] == index).mean()) for index in range(len(CLASS_NAMES))]
    decoder["test"] = {
        "task_accuracy": float((decoded[test] == labels[test]).mean()),
        "task_macro_accuracy": float(np.mean(recalls)),
        "movement_macro_accuracy": float(np.mean(recalls[1:])),
        "by_class": dict(zip(CLASS_NAMES, recalls, strict=True)),
    }
    print("EEG action decoder selected on repetition 6.", flush=True)

    latent = StandardScaler().fit(embeddings[train]).transform(embeddings)
    spectrum = band_power_features(pairs["x"])
    spectrum = StandardScaler().fit(spectrum[train]).transform(spectrum)
    descriptors = {"eegnet": latent, "band_power": spectrum, "combined": np.column_stack(
        (latent / np.sqrt(latent.shape[1]), spectrum / np.sqrt(spectrum.shape[1])),
    )}
    groups = training_groups(subjects, train)
    max_neighbors = min(max(RETRIEVAL_COUNTS), *(len(group) for group in groups.values()))
    if max_neighbors < 1:
        raise ValueError("Within-participant retrieval needs training windows for every participant")
    selected, candidates = select_retrieval(descriptors, pairs, groups, validation, classifier, max_neighbors, args)
    print(f"Retrieval selected on validation: {selected['features']}  k={selected['neighbors']}", flush=True)
    retrieval = test_retrieval(descriptors[selected["features"]], selected["neighbors"], pairs, groups,
                               queries, shuffled, metric_args, args)
    for name, result in retrieval.items():
        print(f"retrieval   {name:8s}  action macro {result['movement_macro_accuracy']:.1%}", flush=True)

    flow, flow_training = fit_action_flow(pairs, args, device)
    generated = test_action_flow(flow, decoded[test], prior, shuffled, metric_args, args, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    flow_path = args.out.with_name(args.out.stem + "_action_flow.pt")
    torch.save({
        "flow": {name: value.detach().cpu() for name, value in flow.state_dict().items()},
        "class_names": list(CLASS_NAMES),
        "motion_mean": torch.from_numpy(pairs["motion_mean"]),
        "motion_scale": torch.from_numpy(pairs["motion_scale"]),
        "training": flow_training,
    }, flow_path)
    result = {
        "checkpoint": str(args.checkpoint),
        "flow_checkpoint": str(flow_path),
        "seed": args.seed,
        "test_windows": int(test.sum()),
        "samples_per_window": args.samples,
        "flow_steps": args.steps,
        "no_eeg_action_prior_from_validation": dict(zip(CLASS_NAMES, prior.tolist(), strict=True)),
        "eeg_decoder": decoder,
        "retrieval": {"selected": selected, "validation_candidates": candidates, "test": retrieval},
        "action_flow": {"training": flow_training, "test": generated},
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out} and {flow_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    local_checkpoint = DEFAULT_RUN / "models.pt"
    parser.add_argument("--checkpoint", type=Path, default=local_checkpoint if local_checkpoint.is_file()
                        else PACKAGED_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN / "eeg_method_comparison.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--epochs", type=positive_int, default=60)
    parser.add_argument("--lr", type=nonnegative_float, default=3e-4)
    parser.add_argument("--steps", type=positive_int, default=20)
    parser.add_argument("--samples", type=positive_int, default=10)
    parser.add_argument("--validation-samples", type=positive_int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.seed < 0 or not args.lr:
        parser.error("--seed must be nonnegative and --lr must be positive")
    if args.out.suffix != ".json":
        parser.error("--out must be a JSON path")
    try:
        run(args)
    except (FileNotFoundError, ValueError, ModuleNotFoundError, FloatingPointError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

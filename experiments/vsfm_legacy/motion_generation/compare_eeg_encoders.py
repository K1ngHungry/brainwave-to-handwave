"""Compare EEGNet and EEGConformer with the same action decoder and motion flow."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .action_decoder import decode_actions
from .action_flow import sample_action_flow
from .conformer_encoder import fit_conformer
from .data import CLASS_NAMES, DEFAULT_PAIRS, TRAIN_LAST_REP, VAL_REP
from .eeg_guidance import PACKAGED_CHECKPOINT, shuffled_indices
from .experiment import DEFAULT_RUN, device_for, encode, load_models, load_pairs, nonnegative_float, positive_int
from .metrics import evaluate_motion, fit_motion_classifier
from .models import MotionDenoiser


DEFAULT_FLOW = DEFAULT_RUN / "eeg_method_comparison_action_flow.pt"


def load_flow(path, pairs, device):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights.get("class_names") != list(CLASS_NAMES):
        raise ValueError("The flow checkpoint must use the four midway action conditions")
    for key in ("motion_mean", "motion_scale"):
        if not np.array_equal(weights[key].numpy(), pairs[key]):
            raise ValueError("The flow checkpoint and paired dataset use different motion normalization")
    model = MotionDenoiser(len(CLASS_NAMES), width=64, depth=3)
    model.load_state_dict(weights["flow"])
    return model.to(device).eval()


def classify(encoder, pairs, train, validation, test, args, device):
    embeddings = encode(encoder, torch.from_numpy(pairs["x"]).float(), args.batch_size, device).numpy()
    labels = pairs["label"]
    probabilities, info = decode_actions(
        pairs["x"], embeddings, labels, pairs["subject"], train, validation, fused_only=True,
    )
    predicted = probabilities.argmax(axis=1)
    recalls = [float((predicted[test & (labels == i)] == i).mean()) for i in range(len(CLASS_NAMES))]
    info["embedding_size"] = int(embeddings.shape[1])
    info["test"] = {
        "task_accuracy": float((predicted[test] == labels[test]).mean()),
        "task_macro_accuracy": float(np.mean(recalls)),
        "movement_macro_accuracy": float(np.mean(recalls[1:])),
        "by_class": dict(zip(CLASS_NAMES, recalls, strict=True)),
    }
    return predicted, info


def run(args):
    pairs = load_pairs(args.pairs)
    device = device_for(args.device)
    train = pairs["rep"] <= TRAIN_LAST_REP
    validation = pairs["rep"] == VAL_REP
    test = pairs["rep"] > VAL_REP
    labels, subjects = pairs["label"], pairs["subject"]
    if any(set(labels[mask]) != set(range(len(CLASS_NAMES))) for mask in (train, validation, test)):
        raise ValueError("Every split must contain all four conditions")

    eegnet, _, _ = load_models(args.checkpoint, pairs, device)
    flow = load_flow(args.flow_checkpoint, pairs, device)
    conformer, training = fit_conformer(pairs, args, device)
    classifier = fit_motion_classifier(pairs["y"][train], labels[train])
    shuffle = shuffled_indices(subjects[test], args.seed)
    metric_args = (pairs["y"][test], labels[test], pairs["motion_mean"], pairs["motion_scale"], classifier)

    def evaluate(actions):
        clips = sample_action_flow(flow, actions, args, device)
        return evaluate_motion(clips, *metric_args)

    results = {}
    reference_prior = None
    for name, encoder in (("eegnet", eegnet), ("conformer", conformer)):
        actions, info = classify(encoder, pairs, train, validation, test, args, device)
        if name == "eegnet":
            reference_prior = np.bincount(actions[validation], minlength=len(CLASS_NAMES)) / validation.sum()
        matched = evaluate(actions[test])
        shuffled = evaluate(actions[test][shuffle])
        results[name] = {"eeg_decoder": info, "motion": {"matched": matched, "shuffled": shuffled}}
        print(f"{name:9s} EEG action macro {info['test']['movement_macro_accuracy']:.1%}  "
              f"motion {matched['movement_macro_accuracy']:.1%}  "
              f"shuffled {shuffled['movement_macro_accuracy']:.1%}", flush=True)

    prior_actions = np.random.default_rng(args.seed).choice(len(CLASS_NAMES), int(test.sum()), p=reference_prior)
    no_eeg = evaluate(prior_actions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    encoder_path = args.out.with_name(args.out.stem + "_conformer.pt")
    torch.save({
        "encoder": {name: value.detach().cpu() for name, value in conformer.state_dict().items()},
        "training": training,
    }, encoder_path)
    result = {
        "pairs": str(args.pairs), "eegnet_checkpoint": str(args.checkpoint),
        "flow_checkpoint": str(args.flow_checkpoint), "conformer_checkpoint": str(encoder_path),
        "seed": args.seed, "test_windows": int(test.sum()), "samples_per_window": args.samples,
        "flow_steps": args.steps, "conformer_training": training,
        "encoders": results, "no_eeg": no_eeg,
        "no_eeg_action_prior_from_eegnet_validation": dict(zip(CLASS_NAMES, reference_prior.tolist(), strict=True)),
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out} and {encoder_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    local = DEFAULT_RUN / "models.pt"
    parser.add_argument("--checkpoint", type=Path, default=local if local.is_file() else PACKAGED_CHECKPOINT)
    parser.add_argument("--flow-checkpoint", type=Path, default=DEFAULT_FLOW)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN / "eeg_encoder_comparison.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--encoder-epochs", type=positive_int, default=40)
    parser.add_argument("--lr", type=nonnegative_float, default=3e-4)
    parser.add_argument("--steps", type=positive_int, default=20)
    parser.add_argument("--samples", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.seed < 0 or not args.lr or args.out.suffix != ".json":
        parser.error("--seed must be nonnegative, --lr positive, and --out a JSON path")
    encoder_path = args.out.with_name(args.out.stem + "_conformer.pt").resolve()
    if encoder_path in (args.checkpoint.resolve(), args.flow_checkpoint.resolve()):
        parser.error("--out would overwrite an input checkpoint")
    try:
        run(args)
    except (FileNotFoundError, ValueError, ModuleNotFoundError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

"""Controlled, differentiable Conformer/action-flow fine-tuning experiments.

Run ``python -m motion_generation.joint_learning --help`` for the experiment
suite. Validation chooses the common CE weight and checkpoints before any
test sampling. All variants use the same pretrained encoder, flow, warmed
head, minibatches, training noise, and evaluation noise within each seed.
"""

import argparse
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .conformer_encoder import ConformerEncoder
from .data import CLASS_NAMES, DEFAULT_PAIRS, PROTOCOL_NAME, TRAIN_LAST_REP, VAL_REP
from .eeg_flow import CONDITION_DROPOUT, flow_loss, sample_flow
from .eeg_guidance import shuffled_indices
from .experiment import DEFAULT_RUN, device_for, load_pairs, nonnegative_float, positive_int
from .metrics import _motion_features, evaluate_motion, fit_motion_classifier
from .models import MotionDenoiser


MODES = ("frozen", "joint", "joint_no_ce")
METRICS = ("task_macro_accuracy", "movement_macro_accuracy", "mse_mean", "mse_best")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_weights(path, value):
    temporary = path.with_suffix(".tmp.pt")
    torch.save(value, temporary)
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class JointMotionFlow(nn.Module):
    """EEG -> trainable four-class probabilities -> pretrained motion flow.

    Keep the pretrained encoder's dropout and running statistics in evaluation
    mode for ALL variants, including joint fine-tuning. Evaluation mode does
    not disable autograd. This isolates parameter updates from differences in
    dropout and batch-normalization behavior on this small dataset.
    """

    def __init__(self):
        super().__init__()
        self.encoder = ConformerEncoder()
        self.head = nn.Sequential(nn.LayerNorm(self.encoder.feature_dim),
                                  nn.Linear(self.encoder.feature_dim, len(CLASS_NAMES)))
        self.flow = MotionDenoiser(len(CLASS_NAMES), width=64, depth=3)

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown training mode: {mode}")
        self.encoder.requires_grad_(mode != "frozen")
        # The original three-movement classifier is unused by this graph.
        self.encoder.network.final_layer.requires_grad_(False)
        self.head.requires_grad_(True)
        self.flow.requires_grad_(True)
        return self

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, eeg):
        logits = self.head(self.encoder.encode(eeg))
        return logits, logits.softmax(dim=-1)


def check_normalization(weights, pairs):
    for key in ("motion_mean", "motion_scale"):
        value = weights.get(key)
        if not isinstance(value, torch.Tensor) or not np.array_equal(value.cpu().numpy(), pairs[key]):
            raise ValueError(f"Checkpoint/data mismatch: {key}")


def load_pretrained(args, pairs, device, seed):
    seed_all(seed)
    model = JointMotionFlow().to(device)
    encoder = torch.load(args.encoder_checkpoint, map_location="cpu", weights_only=True)
    flow = torch.load(args.flow_checkpoint, map_location="cpu", weights_only=True)
    if flow.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Expected the four-condition pretrained action flow")
    check_normalization(flow, pairs)
    model.encoder.load_state_dict(encoder["encoder"])
    model.flow.load_state_dict(flow["flow"])
    return model


def split_tensors(pairs, mask, device):
    return (torch.as_tensor(pairs["x"][mask], dtype=torch.float32, device=device),
            torch.as_tensor(pairs["y"][mask], dtype=torch.float32, device=device),
            torch.as_tensor(pairs["label"][mask], dtype=torch.long, device=device))


def make_loader(tensors, batch_size, seed=None):
    rng = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size,
                      shuffle=seed is not None, generator=rng)


@torch.no_grad()
def encode_conditions(model, eeg, batch_size):
    model.eval()
    return torch.cat([model(batch)[1].cpu() for batch in eeg.split(batch_size)])


def recognition_scores(probabilities, labels):
    predicted = np.asarray(probabilities).argmax(axis=-1)
    labels = np.asarray(labels)
    by_class = {name: float((predicted[labels == i] == i).mean())
                for i, name in enumerate(CLASS_NAMES) if np.any(labels == i)}
    return {"task_accuracy": float((predicted == labels).mean()),
            "task_macro_accuracy": float(np.mean(list(by_class.values()))),
            "movement_macro_accuracy": float(np.mean([v for k, v in by_class.items() if k != "rest"])),
            "by_class": by_class}


def warm_head(model, train, validation, weights, args, seed, device):
    """Only train the new head; do not use labels as generator conditions."""
    model.set_mode("frozen").eval()
    with torch.no_grad():
        features = [torch.cat([model.encoder.encode(x) for x in data[0].split(args.batch_size)])
                    for data in (train, validation)]
    loader = make_loader((features[0], train[2]), args.batch_size, seed)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.head_warmup_lr)
    best_loss, best_state, best_epoch = float("inf"), None, 0
    history = []
    for epoch in range(1, args.head_epochs + 1):
        model.head.train()
        for feature, label in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model.head(feature), label, weight=weights)
            loss.backward()
            optimizer.step()
        model.head.eval()
        with torch.no_grad():
            logits = model.head(features[1])
            val_loss = F.cross_entropy(logits, validation[2], weight=weights).item()
        if not np.isfinite(val_loss):
            raise FloatingPointError("Non-finite head warmup validation loss")
        history.append({"epoch": epoch, "validation_ce": val_loss})
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, cpu_state(model.head), epoch
    model.head.load_state_dict(best_state)
    print(f"seed {seed} head warmup: best epoch {best_epoch}, validation CE {best_loss:.4f}", flush=True)
    return {"best_epoch": best_epoch, "validation_ce": best_loss, "history": history}


def gradient_check(model, batch, weights, seed, device):
    """Check the GENERATION loss alone reaches encoder, head and flow."""
    model.set_mode("joint").train()
    eeg, target, labels = (x[:8] for x in batch)
    rng = torch.Generator(device=device).manual_seed(seed)
    _, probabilities = model(eeg)
    loss = flow_loss(model.flow, probabilities, target, labels, weights, None, 0.0, rng=rng)
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, [p for _, p in parameters], allow_unused=True)
    norms = {name: 0.0 for name in ("encoder", "head", "flow")}
    for (name, _), grad in zip(parameters, grads, strict=True):
        if grad is not None:
            if not torch.isfinite(grad).all():
                raise FloatingPointError(f"Non-finite gradient: {name}")
            norms[name.split(".")[0]] += float(grad.square().sum().item())
    norms = {key: value ** 0.5 for key, value in norms.items()}
    if any(value <= 0 for value in norms.values()):
        raise RuntimeError(f"Broken generation gradient path: {norms}")
    print(f"seed {seed} generation-only gradient norms: {norms}", flush=True)
    return norms


def quick_motion_scores(clips, target, labels, classifier):
    errors = np.square(clips - target[:, None]).mean(axis=(-1, -2), dtype=np.float64)
    predicted = classifier.predict(_motion_features(clips).reshape(-1, 3 * clips.shape[-1]))
    correct = predicted.reshape(clips.shape[:2]) == labels[:, None]
    recall = {name: float(correct[labels == i].mean())
              for i, name in enumerate(CLASS_NAMES) if np.any(labels == i)}
    return {"task_macro_accuracy": float(np.mean(list(recall.values()))),
            "movement_macro_accuracy": float(np.mean([v for k, v in recall.items() if k != "rest"])),
            "task_accuracy": float(correct.mean()),
            "mse_mean": float(errors.mean()), "mse_best": float(errors.min(axis=1).mean()),
            "by_class": recall,
            "class_counts": {name: int(np.sum(labels == i)) for i, name in enumerate(CLASS_NAMES)}}


@torch.no_grad()
def validate(model, data, weights, classifier, args, seed, device):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed + 5000)
    total_flow, total_ce = 0.0, 0.0
    for eeg, target, labels in make_loader(data, args.batch_size):
        logits, probabilities = model(eeg)
        total_flow += flow_loss(model.flow, probabilities, target, labels, weights, None, 0.0,
                                rng=rng).item() * len(eeg)
        total_ce += F.cross_entropy(logits, labels, weight=weights, reduction="none").sum().item()
    conditions = encode_conditions(model, data[0], args.batch_size)
    sampling = SimpleNamespace(seed=args.eval_seed, batch_size=args.batch_size,
                               samples=args.validation_samples, steps=args.steps)
    clips = sample_flow(model.flow.eval(), conditions, sampling, device)
    result = quick_motion_scores(clips, data[1].cpu().numpy(), data[2].cpu().numpy(), classifier)
    result.update(flow_loss=total_flow / len(data[0]), ce_loss=total_ce / len(data[0]))
    result["eeg"] = recognition_scores(conditions.numpy(), data[2].cpu().numpy())
    return result


def fit_variant(initial_state, train, validation, weights, classifier, args, seed, mode, ce_weight, device, out):
    model = JointMotionFlow().to(device)
    model.load_state_dict(initial_state)
    model.set_mode(mode)
    seed_all(seed)
    groups = [{"params": list(model.head.parameters()) + list(model.flow.parameters()), "lr": args.lr}]
    encoder_parameters = [p for p in model.encoder.parameters() if p.requires_grad]
    if encoder_parameters:
        groups.append({"params": encoder_parameters, "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(groups)
    loader = make_loader(train, args.batch_size, seed)
    rng = torch.Generator(device=device).manual_seed(seed + 1000)
    trainable = [p for p in model.parameters() if p.requires_grad]
    first = validate(model, validation, weights, classifier, args, seed, device)
    history = [{"epoch": 0, "validation": first}]
    # Selection only sees validation motion: macro accuracy, then mean MSE.
    best_rank = (first["task_macro_accuracy"], -first["mse_mean"])
    best_state, best_epoch, best_scores = cpu_state(model), 0, first
    start = time.perf_counter()
    first_step_encoder_change = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = np.zeros(3)
        for eeg, target, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits, probabilities = model(eeg)
            generation = flow_loss(model.flow, probabilities, target, labels, weights, None, 0.0, rng=rng)
            classification = F.cross_entropy(logits, labels, weight=weights)
            loss = generation + ce_weight * classification
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss: {mode}, seed {seed}, epoch {epoch}")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            totals += np.array([generation.item(), classification.item(), norm.item()]) * len(labels)
            if first_step_encoder_change is None:
                first_step_encoder_change = max(
                    float((value.detach().cpu() - initial_state["encoder." + key]).abs().max().item())
                    for key, value in model.encoder.state_dict().items() if value.is_floating_point())
                if (mode == "frozen") != (first_step_encoder_change == 0):
                    raise RuntimeError(f"Encoder update invariant failed: {mode}, {first_step_encoder_change}")
        record = {"epoch": epoch, "train_flow_loss": float(totals[0] / len(train[0])),
                  "train_ce_loss": float(totals[1] / len(train[0])),
                  "gradient_norm": float(totals[2] / len(train[0]))}
        if epoch % args.validate_every == 0 or epoch in (1, args.epochs):
            scores = validate(model, validation, weights, classifier, args, seed, device)
            record["validation"] = scores
            rank = (scores["task_macro_accuracy"], -scores["mse_mean"])
            if rank > best_rank:
                best_rank, best_state, best_epoch, best_scores = rank, cpu_state(model), epoch, scores
            print(f"seed {seed} {mode} CE={ce_weight:g} {epoch:>3}/{args.epochs}: "
                  f"val macro {scores['task_macro_accuracy']:.2%}, "
                  f"movement {scores['movement_macro_accuracy']:.2%}, "
                  f"MSE {scores['mse_mean']:.4f}, best epoch {best_epoch}, "
                  f"elapsed {time.perf_counter() - start:.0f}s", flush=True)
        history.append(record)
    result = {"mode": mode, "seed": seed, "ce_weight": ce_weight, "best_epoch": best_epoch,
              "validation": best_scores, "history": history,
              "first_step_encoder_max_change": first_step_encoder_change,
              "training_seconds": time.perf_counter() - start}
    save_weights(out / "model.pt", {"schema": "joint-motion-flow-v1", "protocol": PROTOCOL_NAME,
                 "class_names": list(CLASS_NAMES), "state": best_state,
                 "motion_mean": torch.from_numpy(args.motion_mean),
                 "motion_scale": torch.from_numpy(args.motion_scale),
                 "selection": {k: v for k, v in result.items() if k != "history"}})
    write_json(out / "training.json", result)
    return result


def load_joint(path, pairs, device):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights.get("schema") != "joint-motion-flow-v1" or weights.get("protocol") != PROTOCOL_NAME:
        raise ValueError("Expected a joint-motion-flow-v1 midway checkpoint")
    if weights.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Checkpoint class names do not match")
    check_normalization(weights, pairs)
    model = JointMotionFlow().to(device)
    model.load_state_dict(weights["state"])
    return model.eval(), weights["selection"]


@torch.no_grad()
def evaluate_variant(path, pairs, test, classifier, args, seed, device):
    model, selection = load_joint(path / "model.pt", pairs, device)
    data = split_tensors(pairs, test, device)
    conditions = encode_conditions(model, data[0], args.batch_size)
    shuffle = shuffled_indices(pairs["subject"][test], args.eval_seed)
    sampling = SimpleNamespace(seed=args.eval_seed, batch_size=args.batch_size,
                               samples=args.samples, steps=args.steps)
    results = {}
    saved = {"target": pairs["y"][test], "labels": pairs["label"][test],
             "subject": pairs["subject"][test], "window_indices": np.flatnonzero(test),
             "shuffle": shuffle, "probabilities": conditions.numpy(),
             "motion_mean": pairs["motion_mean"], "motion_scale": pairs["motion_scale"]}
    for name, features, with_eeg in (("matched", conditions, True),
                                     ("shuffled", conditions[shuffle], True),
                                     ("no_eeg", conditions, False)):
        clips = sample_flow(model.flow, features, sampling, device, with_eeg=with_eeg)
        scores = evaluate_motion(clips, pairs["y"][test], pairs["label"][test],
                                 pairs["motion_mean"], pairs["motion_scale"], classifier)
        scores["by_subject"] = {}
        for subject in np.unique(pairs["subject"][test]):
            keep = pairs["subject"][test] == subject
            scores["by_subject"][str(subject)] = quick_motion_scores(
                clips[keep], pairs["y"][test][keep], pairs["label"][test][keep], classifier)
        results[name] = scores
        saved[name] = clips
        print(f"TEST seed {seed} {selection['mode']} {name}: "
              f"macro {scores['task_macro_accuracy']:.2%}, "
              f"movement {scores['movement_macro_accuracy']:.2%}, MSE {scores['mse_mean']:.4f}", flush=True)
    np.savez_compressed(path / "predictions.npz", **saved)
    results["eeg"] = recognition_scores(conditions.numpy(), pairs["label"][test])
    write_json(path / "test.json", results)
    return results


def variant_dir(root, seed, mode, weight):
    return root / f"seed-{seed}" / f"{mode}-ce-{weight:g}"


def suite(args):
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    device = device_for(args.device)
    pairs = load_pairs(args.pairs)
    if not np.isfinite(pairs["x"]).all() or not np.isfinite(pairs["y"]).all():
        raise ValueError("Non-finite paired EEG or motion data")
    train_mask, val_mask = pairs["rep"] <= TRAIN_LAST_REP, pairs["rep"] == VAL_REP
    test_mask = pairs["rep"] > VAL_REP
    for mask in (train_mask, val_mask, test_mask):
        if set(pairs["label"][mask]) != set(range(len(CLASS_NAMES))):
            raise ValueError("All splits must contain all four conditions")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key != "resume"}
    config["device_resolved"] = str(device)
    source_paths = [Path(__file__).with_name(name) for name in
                    ("joint_learning.py", "conformer_encoder.py", "eeg_flow.py", "eeg_guidance.py",
                     "models.py", "metrics.py", "data.py", "experiment.py")]
    config["sha256"] = {str(path): file_hash(path) for path in
                        (args.pairs, args.encoder_checkpoint, args.flow_checkpoint, *source_paths)}
    config["versions"] = {name: importlib.metadata.version(name) for name in
                          ("torch", "braindecode", "numpy", "scipy", "scikit-learn")}
    config_path = args.out / "config.json"
    if config_path.exists():
        if not args.resume or json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Output already exists; --resume requires exactly the same configuration and inputs")
    else:
        write_json(config_path, config)
    args.motion_mean, args.motion_scale = pairs["motion_mean"], pairs["motion_scale"]
    print(f"Device: {device}; splits: {train_mask.sum()}/{val_mask.sum()}/{test_mask.sum()}", flush=True)
    train, validation = (split_tensors(pairs, mask, device) for mask in (train_mask, val_mask))
    counts = train[2].bincount(minlength=len(CLASS_NAMES)).float()
    weights = counts.sum() / (len(CLASS_NAMES) * counts)
    classifier = fit_motion_classifier(pairs["y"][train_mask], pairs["label"][train_mask])
    initial_states, fit_cache = {}, {}

    def initial(seed):
        if seed not in initial_states:
            directory = args.out / f"seed-{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "initial.pt"
            if args.resume and path.exists():
                initial_states[seed] = torch.load(path, map_location="cpu", weights_only=True)["state"]
            else:
                model = load_pretrained(args, pairs, device, seed)
                info = warm_head(model, train, validation, weights, args, seed, device)
                gradients = gradient_check(model, train, weights, seed, device)
                initial_states[seed] = cpu_state(model)
                save_weights(path, {"state": initial_states[seed], "warmup": info, "gradients": gradients})
                write_json(directory / "warmup.json", {"warmup": info, "generation_gradient_norms": gradients})
        return initial_states[seed]

    def fit_one(seed, mode, weight):
        cache_key = (seed, mode, weight)
        if cache_key in fit_cache:
            return fit_cache[cache_key]
        directory = variant_dir(args.out, seed, mode, weight)
        directory.mkdir(parents=True, exist_ok=True)
        if args.resume and (directory / "training.json").is_file() and (directory / "model.pt").is_file():
            result = json.loads((directory / "training.json").read_text(encoding="utf-8"))
        else:
            result = fit_variant(initial(seed), train, validation, weights, classifier,
                                 args, seed, mode, weight, device, directory)
        fit_cache[cache_key] = result
        return result

    # Symmetric validation tuning: both frozen and joint get both CE weights.
    # Choose one common weight by their average validation macro accuracy.
    tuning_seed = args.seeds[0]
    tuning = {}
    for weight in args.ce_weights:
        tuning[str(weight)] = {mode: fit_one(tuning_seed, mode, weight) for mode in ("frozen", "joint")}
    selected_weight = max(args.ce_weights, key=lambda weight: (
        np.mean([tuning[str(weight)][mode]["validation"]["task_macro_accuracy"] for mode in ("frozen", "joint")]),
        -np.mean([tuning[str(weight)][mode]["validation"]["mse_mean"] for mode in ("frozen", "joint")]),
        -weight))
    write_json(args.out / "selection.json", {"tuning_seed": tuning_seed,
               "rule": "maximum average frozen/joint validation macro accuracy; tie: lower mean MSE, then smaller CE",
               "selected_ce_weight": selected_weight,
               "candidates": {weight: {mode: {"best_epoch": value["best_epoch"], "validation": value["validation"]}
                            for mode, value in variants.items()} for weight, variants in tuning.items()}})
    print(f"Validation selected common CE weight: {selected_weight:g}", flush=True)
    runs = []
    for seed in args.seeds:
        for mode in MODES:
            weight = 0.0 if mode == "joint_no_ce" else selected_weight
            trained = fit_one(seed, mode, weight)
            runs.append((seed, mode, weight, trained))

    # Hyperparameters are locked above. No fitting or model selection below.
    results = []
    for seed, mode, weight, trained in runs:
        directory = variant_dir(args.out, seed, mode, weight)
        test_path = directory / "test.json"
        if args.resume and test_path.exists() and (directory / "predictions.npz").exists():
            scores = json.loads(test_path.read_text(encoding="utf-8"))
        else:
            scores = evaluate_variant(directory, pairs, test_mask, classifier, args, seed, device)
        results.append({"seed": seed, "mode": mode, "ce_weight": weight,
                        "directory": str(directory), "best_epoch": trained["best_epoch"],
                        "validation": trained["validation"], "test": scores})
        write_json(args.out / "results.json", {"primary_metric": "task_macro_accuracy",
                   "selected_ce_weight": selected_weight, "runs": results})
    from .joint_report import make_report
    make_report(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--encoder-checkpoint", type=Path, default=DEFAULT_RUN / "eeg_encoder_comparison_conformer.pt")
    parser.add_argument("--flow-checkpoint", type=Path, default=DEFAULT_RUN / "eeg_method_comparison_action_flow.pt")
    parser.add_argument("--out", type=Path, default=Path("runs/motion-joint-conformer"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval-seed", type=int, default=100)
    parser.add_argument("--epochs", type=positive_int, default=60)
    parser.add_argument("--head-epochs", type=positive_int, default=40)
    parser.add_argument("--head-warmup-lr", type=nonnegative_float, default=1e-3)
    parser.add_argument("--encoder-lr", type=nonnegative_float, default=1e-5)
    parser.add_argument("--lr", type=nonnegative_float, default=3e-4)
    parser.add_argument("--ce-weights", type=nonnegative_float, nargs="+", default=[0.1, 0.5])
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--steps", type=positive_int, default=20)
    parser.add_argument("--samples", type=positive_int, default=10)
    parser.add_argument("--validation-samples", type=positive_int, default=4)
    parser.add_argument("--validate-every", type=positive_int, default=10)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(x < 0 for x in args.seeds) or len(set(args.seeds)) != len(args.seeds) or args.eval_seed < 0:
        parser.error("Seeds must be unique nonnegative integers")
    if not all(value > 0 for value in (args.encoder_lr, args.lr, args.head_warmup_lr, *args.ce_weights)):
        parser.error("Learning rates and candidate CE weights must be positive")
    if len(set(args.ce_weights)) != len(args.ce_weights):
        parser.error("Candidate CE weights must be unique")
    try:
        suite(args)
    except (ValueError, FileNotFoundError, FloatingPointError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

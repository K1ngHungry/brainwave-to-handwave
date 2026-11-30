"""Four controlled feature-fusion/continuous-condition joint-learning experiments."""

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .action_decoder import _fit
from .data import CLASS_NAMES, DEFAULT_PAIRS, PROTOCOL_NAME, TRAIN_LAST_REP, VAL_REP
from .eeg_flow import flow_loss, sample_flow
from .eeg_guidance import shuffled_indices
from .experiment import DEFAULT_RUN, device_for, load_pairs, nonnegative_float, positive_int
from .joint_fusion import (LATENT_DIM, MODES, SCHEMA, FusedMotionFlow, fit_motion_probe,
                           load_fusion, training_objective)
from .joint_learning import (check_normalization, cpu_state, encode_conditions, file_hash, make_loader,
                             quick_motion_scores, recognition_scores, save_weights, seed_all,
                             split_tensors, write_json)
from .metrics import evaluate_motion, fit_motion_classifier


def checkpoint(model_state, pairs, selection):
    return {"schema": SCHEMA, "protocol": PROTOCOL_NAME, "class_names": list(CLASS_NAMES),
            "state": model_state, "selection": selection,
            "motion_mean": torch.from_numpy(pairs["motion_mean"]),
            "motion_scale": torch.from_numpy(pairs["motion_scale"])}


def initialize_fusion(args, pairs, train, validation, device):
    """Fit exactly the legacy global C=0.1 fused decoder, on training data only."""
    seed_all(0)
    model = FusedMotionFlow("continuous").to(device).eval()
    saved_encoder = torch.load(args.encoder_checkpoint, map_location="cpu", weights_only=True)
    saved_flow = torch.load(args.flow_checkpoint, map_location="cpu", weights_only=True)
    if saved_flow.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Expected the four-class pretrained action flow")
    check_normalization(saved_flow, pairs)
    model.encoder.load_state_dict(saved_encoder["encoder"])
    model.load_action_flow(saved_flow["flow"])
    with torch.no_grad():
        features = [torch.cat([model.raw_features(x) for x in data[0].split(args.batch_size)]).cpu().numpy()
                    for data in (train, validation)]
    decoder = _fit(features[0], train[2].cpu().numpy(), args.decoder_c)
    scaler, logistic = decoder.steps[0][1], decoder.steps[1][1]
    if not np.array_equal(logistic.classes_, np.arange(len(CLASS_NAMES))):
        raise ValueError("Unexpected fused decoder class order")
    with torch.no_grad():
        model.feature_mean.copy_(torch.from_numpy(scaler.mean_).to(device))
        model.feature_scale.copy_(torch.from_numpy(scaler.scale_).to(device))
        model.head.weight.copy_(torch.from_numpy(logistic.coef_).to(device))
        model.head.bias.copy_(torch.from_numpy(logistic.intercept_).to(device))
        actual = encode_conditions(model, validation[0], args.batch_size).numpy()[:, :4]
    expected = decoder.predict_proba(features[1])
    difference = float(np.abs(expected - actual).max())
    if difference > 1e-4:
        raise RuntimeError(f"Torch/sklearn initialization mismatch: {difference}")
    info = {"decoder_c": args.decoder_c, "max_probability_difference_from_sklearn": difference,
            "validation_eeg": recognition_scores(actual, validation[2].cpu().numpy()),
            "feature_layout": {"log_band_power": 128, "conformer": 32, "channel_correlations": 496}}
    print(f"Fused decoder initialized; max probability difference {difference:.2g}; "
          f"validation EEG movement macro {info['validation_eeg']['movement_macro_accuracy']:.2%}", flush=True)
    return cpu_state(model), info


def generation_gradients(model, batch, weights, seed, device):
    model.train()
    rng = torch.Generator(device=device).manual_seed(seed + 99000)
    inputs = tuple(x[:8] for x in batch)
    loss, _ = training_objective(model, *inputs, weights, rng, ce_weight=0.0)
    parameters = [(key, p) for key, p in model.named_parameters() if p.requires_grad]
    gradients = torch.autograd.grad(loss, [p for _, p in parameters], allow_unused=True)
    norms = {key: 0.0 for key in ("encoder", "head", "latent", "flow")}
    for (name, _), grad in zip(parameters, gradients, strict=True):
        if grad is not None:
            if not torch.isfinite(grad).all():
                raise FloatingPointError(f"Non-finite generation gradient: {name}")
            norms[name.split(".")[0]] += float(grad.square().sum().item())
    return {key: value ** 0.5 for key, value in norms.items()}


@torch.no_grad()
def validate(model, data, weights, classifier, args, device):
    model.eval()
    total = 0.0
    rng = torch.Generator(device=device).manual_seed(args.eval_seed + 5000)
    for eeg, target, labels in make_loader(data, args.batch_size):
        _, context = model(eeg)
        total += flow_loss(model.flow, context, target, labels, weights, None, 0.0, rng=rng).item() * len(eeg)
    context = encode_conditions(model, data[0], args.batch_size)
    sampling = SimpleNamespace(seed=args.eval_seed, steps=args.steps, samples=args.validation_samples,
                               batch_size=args.batch_size)
    clips = sample_flow(model.flow, context, sampling, device)
    scores = quick_motion_scores(clips, data[1].cpu().numpy(), data[2].cpu().numpy(), classifier)
    scores["flow_loss"] = total / len(data[0])
    scores["eeg"] = recognition_scores(context.numpy()[:, :4], data[2].cpu().numpy())
    return scores


def selection_rank(scores):
    return (scores["movement_macro_accuracy"], scores["task_macro_accuracy"], -scores["mse_mean"])


def eligible(scores, initial, args):
    # Predeclared safeguards prevent improving movement recall by sacrificing
    # rest recognition or substantially increasing reconstruction error.
    return (scores["task_macro_accuracy"] + 1e-12 >= initial["task_macro_accuracy"] - args.macro_tolerance
            and scores["mse_mean"] <= initial["mse_mean"] * (1 + args.mse_tolerance))


def train_one(initial, pairs, train, validation, weights, classifier, probe, amplitudes,
              args, seed, mode, aux_weight, device, directory):
    model = FusedMotionFlow(mode).to(device)
    model.load_state_dict(initial)
    model.set_mode(mode)
    seed_all(seed)
    groups = [{"params": model.head.parameters(), "lr": args.head_lr},
              {"params": model.flow.parameters(), "lr": args.lr}]
    if mode != "frozen":
        groups.append({"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": args.encoder_lr})
    if model.use_continuous:
        groups.append({"params": model.latent.parameters(), "lr": args.lr})
    optimizer = torch.optim.AdamW(groups)
    parameters = [p for p in model.parameters() if p.requires_grad]
    loader = make_loader(train, args.batch_size, seed)
    rng = torch.Generator(device=device).manual_seed(seed + 1000)
    aux_rng = torch.Generator(device=device).manual_seed(seed + 2000)
    first = validate(model, validation, weights, classifier, args, device)
    best_scores, best_epoch, best_state = first, 0, cpu_state(model)
    history = [{"epoch": 0, "validation": first, "eligible": True}]
    first_change, after_update_gradients = None, None
    initial_gradients = generation_gradients(model, train, weights, seed, device)
    for component in (("head", "flow") if mode == "frozen" else ("encoder", "head", "flow")):
        if initial_gradients[component] <= 0:
            raise RuntimeError(f"Disconnected generation gradient: {mode}, {component}")
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {key: 0.0 for key in ("flow", "ce", "action", "amplitude")}
        for eeg, target, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, parts = training_objective(model, eeg, target, labels, weights, rng,
                ce_weight=args.ce_weight, probe=probe, amplitude_prototypes=amplitudes,
                aux_weight=aux_weight, aux_rng=aux_rng, aux_steps=args.aux_steps,
                aux_batch_size=args.aux_batch_size)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {mode} loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            for key, value in parts.items():
                sums[key] += value.detach().item() * len(labels)
            if first_change is None:
                first_change = max(float((value.detach().cpu() - initial["encoder." + key]).abs().max().item())
                                   for key, value in model.encoder.state_dict().items() if value.is_floating_point())
                if (mode == "frozen") != (first_change == 0):
                    raise RuntimeError(f"Encoder update invariant failed: {mode}")
                after_update_gradients = generation_gradients(model, train, weights, seed, device)
                if model.use_continuous and after_update_gradients["latent"] <= 0:
                    raise RuntimeError("Continuous branch did not activate after the first optimizer update")
        record = {"epoch": epoch, **{"train_" + key: value / len(train[0]) for key, value in sums.items()}}
        if epoch % args.validate_every == 0 or epoch in (1, args.epochs):
            scores = validate(model, validation, weights, classifier, args, device)
            admissible = eligible(scores, first, args)
            record.update(validation=scores, eligible=admissible)
            if admissible and selection_rank(scores) > selection_rank(best_scores):
                best_scores, best_epoch, best_state = scores, epoch, cpu_state(model)
            print(f"seed {seed} {mode} aux={aux_weight:g} {epoch:>3}/{args.epochs}: "
                  f"val movement {scores['movement_macro_accuracy']:.2%}, "
                  f"four-class {scores['task_macro_accuracy']:.2%}, MSE {scores['mse_mean']:.4f}, "
                  f"eligible={admissible}, best={best_epoch}, {time.perf_counter() - start:.0f}s", flush=True)
        history.append(record)
    selection = {"seed": seed, "mode": mode, "aux_weight": aux_weight, "best_epoch": best_epoch,
                 "validation": best_scores, "initial_validation": first}
    save_weights(directory / "model.pt", checkpoint(best_state, pairs, selection))
    result = {**selection, "history": history, "generation_gradients_initial": initial_gradients,
              "generation_gradients_after_first_update": after_update_gradients,
              "first_step_encoder_max_change": first_change,
              "training_seconds": time.perf_counter() - start}
    write_json(directory / "training.json", result)
    return result


@torch.no_grad()
def evaluate_model(model, pairs, mask, classifier, args, device, directory, *, hard=False):
    directory.mkdir(parents=True, exist_ok=True)
    eeg = torch.as_tensor(pairs["x"][mask], device=device)
    context = encode_conditions(model, eeg, args.batch_size)
    if hard:
        categorical = torch.nn.functional.one_hot(context[:, :4].argmax(dim=1), num_classes=4).float()
        context = torch.cat((categorical, torch.zeros_like(context[:, 4:])), dim=1)
    permutation = shuffled_indices(pairs["subject"][mask], args.eval_seed)
    sampling = SimpleNamespace(seed=args.eval_seed, steps=args.steps, samples=args.samples, batch_size=args.batch_size)
    saved = {"target": pairs["y"][mask], "labels": pairs["label"][mask], "subject": pairs["subject"][mask],
             "window_indices": np.flatnonzero(mask), "shuffle": permutation, "conditions": context.numpy(),
             "probabilities": context[:, :4].numpy(), "motion_mean": pairs["motion_mean"], "motion_scale": pairs["motion_scale"]}
    results = {}
    for name, condition, with_eeg in (("matched", context, True), ("shuffled", context[permutation], True),
                                     ("no_eeg", context, False)):
        clips = sample_flow(model.flow.eval(), condition, sampling, device, with_eeg=with_eeg)
        scores = evaluate_motion(clips, pairs["y"][mask], pairs["label"][mask],
                                 pairs["motion_mean"], pairs["motion_scale"], classifier)
        scores["by_subject"] = {}
        for subject in np.unique(pairs["subject"][mask]):
            own = pairs["subject"][mask] == subject
            scores["by_subject"][str(subject)] = quick_motion_scores(clips[own], pairs["y"][mask][own],
                                                                  pairs["label"][mask][own], classifier)
        results[name], saved[name] = scores, clips
        print(f"TEST {directory.name} {name}: movement {scores['movement_macro_accuracy']:.2%}, "
              f"four-class {scores['task_macro_accuracy']:.2%}, MSE {scores['mse_mean']:.4f}", flush=True)
    results["eeg"] = recognition_scores(context.numpy()[:, :4], pairs["label"][mask])
    np.savez_compressed(directory / "predictions.npz", **saved)
    write_json(directory / "test.json", results)
    return results


def run_directory(root, seed, mode, weight):
    return root / f"seed-{seed}" / f"{mode}-aux-{weight:g}"


def suite(args):
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    device = device_for(args.device)
    pairs = load_pairs(args.pairs)
    if not np.isfinite(pairs["x"]).all() or not np.isfinite(pairs["y"]).all():
        raise ValueError("Paired data must be finite")
    train_mask, val_mask, test_mask = pairs["rep"] <= TRAIN_LAST_REP, pairs["rep"] == VAL_REP, pairs["rep"] > VAL_REP
    for mask in (train_mask, val_mask, test_mask):
        if set(pairs["label"][mask]) != set(range(len(CLASS_NAMES))):
            raise ValueError("Every split must contain all four classes")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"}
    sources = [Path(__file__).with_name(name) for name in ("joint_fusion.py", "joint_fusion_experiment.py",
               "joint_learning.py", "conformer_encoder.py", "action_decoder.py", "models.py", "eeg_flow.py", "metrics.py", "data.py", "experiment.py", "eeg_guidance.py")]
    config["sha256"] = {str(path): file_hash(path) for path in (args.pairs, args.encoder_checkpoint, args.flow_checkpoint, *sources)}
    config["versions"] = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "scipy", "scikit-learn", "braindecode")}
    config["runtime"] = {"python": sys.version, "platform": platform.platform(), "device": str(device),
                          "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    config_path = args.out / "config.json"
    if config_path.exists():
        if not args.resume or json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Output exists; --resume requires identical configuration, inputs, sources and versions")
    else:
        write_json(config_path, config)
    train, validation = (split_tensors(pairs, mask, device) for mask in (train_mask, val_mask))
    counts = train[2].bincount(minlength=4).float()
    weights = counts.sum() / (4 * counts)
    classifier = fit_motion_classifier(pairs["y"][train_mask], pairs["label"][train_mask])
    print(f"Device {device}; train/val/test {train_mask.sum()}/{val_mask.sum()}/{test_mask.sum()}", flush=True)
    common_path = args.out / "initial_fusion.pt"
    if args.resume and common_path.exists():
        common = torch.load(common_path, map_location="cpu", weights_only=True)["state"]
    else:
        common, info = initialize_fusion(args, pairs, train, validation, device)
        save_weights(common_path, checkpoint(common, pairs, {"mode": "continuous", "best_epoch": 0}))
        write_json(args.out / "initialization.json", info)
    seed_all(10000)
    probe_path = args.out / "motion_probe.pt"
    if args.resume and probe_path.exists():
        from .eeg_flow import ActionProbe
        saved = torch.load(probe_path, map_location="cpu", weights_only=True)
        probe = ActionProbe().to(device)
        probe.load_state_dict(saved["state"])
        probe.eval().requires_grad_(False)
        amplitudes = saved["amplitude_prototypes"].to(device)
    else:
        probe, amplitudes, info = fit_motion_probe(train, validation, weights, args, device)
        save_weights(probe_path, {"state": cpu_state(probe), "amplitude_prototypes": amplitudes.cpu()})
        write_json(args.out / "motion_probe.json", info)
        print(f"Motion teacher validation macro {info['validation']['task_macro_accuracy']:.2%}", flush=True)
    initial_states, cached = {}, {}

    def initial(seed):
        if seed not in initial_states:
            seed_all(seed)
            model = FusedMotionFlow("continuous").to(device)
            missing, unexpected = model.load_state_dict({key: value for key, value in common.items() if not key.startswith("latent.")}, strict=False)
            if unexpected or any(not key.startswith("latent.") for key in missing):
                raise RuntimeError("Unexpected initialization state mismatch")
            initial_states[seed] = cpu_state(model)
        return initial_states[seed]

    def fit_one(seed, mode, aux_weight):
        key = (seed, mode, aux_weight)
        if key not in cached:
            directory = run_directory(args.out, seed, mode, aux_weight)
            directory.mkdir(parents=True, exist_ok=True)
            if args.resume and (directory / "training.json").exists() and (directory / "model.pt").exists():
                cached[key] = json.loads((directory / "training.json").read_text(encoding="utf-8"))
            else:
                cached[key] = train_one(initial(seed), pairs, train, validation, weights, classifier,
                    probe, amplitudes, args, seed, mode, aux_weight, device, directory)
        return cached[key]

    tuning_seed = args.seeds[0]
    for mode in MODES[:-1]:
        fit_one(tuning_seed, mode, 0.0)
    candidates = {str(weight): fit_one(tuning_seed, "continuous_aux", weight) for weight in args.aux_weights}
    selected_aux = max(args.aux_weights, key=lambda weight: (*selection_rank(candidates[str(weight)]["validation"]), -weight))
    write_json(args.out / "selection.json", {"primary_metric": "movement_macro_accuracy", "selected_aux_weight": selected_aux,
        "rule": "max validation movement macro; tie: four-class macro, lower MSE, smaller auxiliary weight",
        "safeguards": {"four_class_macro_tolerance": args.macro_tolerance, "relative_mse_tolerance": args.mse_tolerance},
        "candidates": {key: {"best_epoch": value["best_epoch"], "validation": value["validation"]} for key, value in candidates.items()}})
    print(f"Validation selected auxiliary weight {selected_aux:g}", flush=True)
    runs = []
    for seed in args.seeds:
        for mode in MODES:
            weight = selected_aux if mode == "continuous_aux" else 0.0
            trained = fit_one(seed, mode, weight)
            runs.append((seed, mode, weight, trained))

    # All training/selection is complete. Only fixed test evaluations below.
    results = []
    for seed, mode, weight, trained in runs:
        directory = run_directory(args.out, seed, mode, weight)
        if args.resume and (directory / "test.json").exists() and (directory / "predictions.npz").exists():
            scores = json.loads((directory / "test.json").read_text(encoding="utf-8"))
        else:
            model, _ = load_fusion(directory / "model.pt", pairs, device)
            scores = evaluate_model(model, pairs, test_mask, classifier, args, device, directory)
        results.append({"seed": seed, "mode": mode, "aux_weight": weight, "directory": str(directory),
                        "best_epoch": trained["best_epoch"], "validation": trained["validation"], "test": scores})
        write_json(args.out / "results.json", {"primary_metric": "movement_macro_accuracy", "selected_aux_weight": selected_aux, "runs": results})
    reference_dir = args.out / "legacy_hard_reference"
    if not (args.resume and (reference_dir / "test.json").exists()):
        model = FusedMotionFlow("frozen").to(device)
        model.load_state_dict(common)
        evaluate_model(model.eval(), pairs, test_mask, classifier, args, device, reference_dir, hard=True)
    from .joint_fusion_report import make_report
    make_report(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--encoder-checkpoint", type=Path, default=DEFAULT_RUN / "eeg_encoder_comparison_conformer.pt")
    parser.add_argument("--flow-checkpoint", type=Path, default=DEFAULT_RUN / "eeg_method_comparison_action_flow.pt")
    parser.add_argument("--out", type=Path, default=Path("runs/motion-joint-fusion"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=positive_int, default=60)
    parser.add_argument("--probe-epochs", type=positive_int, default=30)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--lr", type=nonnegative_float, default=3e-4)
    parser.add_argument("--head-lr", type=nonnegative_float, default=1e-4)
    parser.add_argument("--encoder-lr", type=nonnegative_float, default=1e-5)
    parser.add_argument("--decoder-c", type=nonnegative_float, default=0.1)
    parser.add_argument("--ce-weight", type=nonnegative_float, default=0.1)
    parser.add_argument("--aux-weights", type=nonnegative_float, nargs="+", default=[0.05, 0.1])
    parser.add_argument("--aux-steps", type=positive_int, default=4)
    parser.add_argument("--aux-batch-size", type=positive_int, default=32)
    parser.add_argument("--eval-seed", type=int, default=100)
    parser.add_argument("--steps", type=positive_int, default=20)
    parser.add_argument("--samples", type=positive_int, default=10)
    parser.add_argument("--validation-samples", type=positive_int, default=4)
    parser.add_argument("--validate-every", type=positive_int, default=10)
    parser.add_argument("--macro-tolerance", type=nonnegative_float, default=0.0)
    parser.add_argument("--mse-tolerance", type=nonnegative_float, default=0.05)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(s < 0 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds) or args.eval_seed < 0:
        parser.error("Seeds must be unique nonnegative integers")
    if any(value <= 0 for value in (args.lr, args.head_lr, args.encoder_lr, args.decoder_c, *args.aux_weights)):
        parser.error("Learning rates, decoder C and auxiliary weight candidates must be positive")
    if len(set(args.aux_weights)) != len(args.aux_weights):
        parser.error("Duplicate auxiliary weight candidates")
    try:
        suite(args)
    except (ValueError, FileNotFoundError, FloatingPointError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

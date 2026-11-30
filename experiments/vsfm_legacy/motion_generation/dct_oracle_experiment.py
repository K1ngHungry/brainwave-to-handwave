"""Validation-first label-only DCT generator pilot. No EEG or test outcomes are used."""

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
from sklearn.covariance import LedoitWolf

from .data import CLASS_NAMES, DEFAULT_PAIRS, MOTION_DIM, MOTION_HZ, PROTOCOL_NAME, TRAIN_LAST_REP, VAL_REP
from .dct_oracle import (SCHEMA, VARIANTS, DCTMotionFlow, conditions, fit_temporal_targets,
                         frame_flow_weights, load_dct_model, objective, sample_motion)
from .eeg_flow import ActionProbe, sample_flow
from .experiment import device_for, load_pairs, nonnegative_float, positive_int
from .joint_learning import cpu_state, file_hash, make_loader, save_weights, seed_all, write_json
from .metrics import evaluate_motion, fit_motion_classifier
from .models import MotionDenoiser


def realism(scores):
    by_class = scores["by_class"]
    rest = by_class["rest"]["joints_m"]["amplitude_ratio"]
    amplitude = {name: row["joints_m"]["amplitude_ratio"] for name, row in by_class.items()}
    frequency = float(np.mean([by_class[name]["joints_m"]["dominant_frequency_mae_hz"] for name in CLASS_NAMES[1:]]))
    log_error = float(np.mean([abs(np.log2(max(value, 1e-8))) for value in amplitude.values()]))
    return {"rest_amplitude_ratio": rest, "movement_frequency_mae_hz": frequency,
            "class_amplitude_ratios": amplitude, "mean_amplitude_log2_error": log_error}


def stage_pass(scores):
    r = realism(scores)
    return (scores["movement_macro_accuracy"] >= 0.95 and scores["task_macro_accuracy"] >= 0.90
            and 0.5 <= r["rest_amplitude_ratio"] <= 2.0
            and r["movement_frequency_mae_hz"] < 2.0
            and all(0.5 <= value <= 2.0 for value in r["class_amplitude_ratios"].values()))


def rank(scores):
    r = realism(scores)
    semantic = scores["movement_macro_accuracy"] >= 0.95 and scores["task_macro_accuracy"] >= 0.90
    penalty = 10 * max(0, 0.95 - scores["movement_macro_accuracy"]) + 10 * max(0, 0.90 - scores["task_macro_accuracy"])
    cost = r["movement_frequency_mae_hz"] + abs(np.log2(max(r["rest_amplitude_ratio"], 1e-8))) + r["mean_amplitude_log2_error"] + penalty
    return (stage_pass(scores), semantic, -cost, -scores["mse_mean"])


def evaluate(clips, data, pairs, classifier):
    scores = evaluate_motion(clips, data[0].cpu().numpy(), data[1].cpu().numpy(),
                             pairs["motion_mean"], pairs["motion_scale"], classifier)
    scores["realism"] = realism(scores)
    scores["stage_pass"] = stage_pass(scores)
    return scores


def brief(name, scores):
    r = scores["realism"]
    print(f"{name}: movement {scores['movement_macro_accuracy']:.2%}, four-class {scores['task_macro_accuracy']:.2%}, "
          f"rest amplitude {r['rest_amplitude_ratio']:.3f}x, frequency MAE {r['movement_frequency_mae_hz']:.3f} Hz, "
          f"MSE {scores['mse_mean']:.4f}, pass={scores['stage_pass']}", flush=True)


def model_checkpoint(model, pairs, selection):
    return {"schema": SCHEMA, "protocol": PROTOCOL_NAME, "class_names": list(CLASS_NAMES),
            "components": model.codec.components, "state": cpu_state(model), "selection": selection,
            "motion_mean": torch.from_numpy(pairs["motion_mean"]),
            "motion_scale": torch.from_numpy(pairs["motion_scale"])}


def fit_gaussian(codec, motion, labels):
    # Correlation shrinkage preserves each coefficient's class-specific variance.
    z = codec.encode(motion).detach().cpu().numpy().reshape(len(motion), -1).astype(np.float64)
    means, factors = [], []
    for label in range(4):
        own = z[labels.cpu().numpy() == label]
        mean, scale = own.mean(0), np.maximum(own.std(0), 1e-5)
        covariance = LedoitWolf().fit((own - mean) / scale).covariance_
        factor = np.linalg.cholesky(covariance + np.eye(len(mean)) * 1e-6) * scale[:, None]
        means.append(torch.from_numpy(mean).float())
        factors.append(torch.from_numpy(factor).float())
    return {"mean": torch.stack(means), "factor": torch.stack(factors)}


@torch.no_grad()
def sample_gaussian(codec, gaussian, labels, args, device):
    rng = torch.Generator(device=device).manual_seed(args.eval_seed)
    mean, factor = gaussian["mean"].to(device), gaussian["factor"].to(device)
    outputs = []
    for batch in labels.repeat_interleave(args.draws).split(args.batch_size):
        noise = torch.randn((len(batch), MOTION_HZ, MOTION_DIM), device=device, generator=rng)
        standard = codec.raw_encode(noise).flatten(1)
        z = mean[batch] + torch.bmm(factor[batch], standard[..., None]).squeeze(-1)
        outputs.append(codec.decode(z.reshape(len(batch), codec.components, MOTION_DIM)).cpu())
    return torch.cat(outputs).reshape(len(labels), args.draws, MOTION_HZ, MOTION_DIM).numpy()


def rollout_steps(variant, epoch, epochs):
    if variant == "flow":
        return 0
    if variant == "spectral_4":
        return 4
    return 4 if epoch <= max(1, epochs // 4) else 8 if epoch <= max(2, epochs // 2) else 20


def train_variant(initial_state, pairs, training, validation, weights, targets, probe, classifier,
                  args, device, variant, directory):
    model = DCTMotionFlow(args.components).to(device)
    model.load_state_dict(initial_state)
    seed_all(args.seed)
    optimizer = torch.optim.AdamW(model.flow.parameters(), lr=args.lr)
    encoded = model.codec.encode(training[0]).detach()
    loader = make_loader((encoded, training[1]), args.batch_size, args.seed)
    rng = torch.Generator(device=device).manual_seed(args.seed + 1000)
    aux_rng = torch.Generator(device=device).manual_seed(args.seed + 2000)
    mean = torch.as_tensor(pairs["motion_mean"], device=device)
    scale = torch.as_tensor(pairs["motion_scale"], device=device)
    aux_weight = 0.0 if variant == "flow" else args.aux_weight
    history, best_scores, best_state, best_epoch = [], None, None, 0
    start = time.perf_counter()
    for epoch in range(args.epochs + 1):
        parts_sum = {key: 0.0 for key in ("flow", "action", "amplitude", "spectrum", "quaternion")}
        steps = rollout_steps(variant, epoch, args.epochs)
        if epoch > 0:
            model.train()
            for coefficients, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                loss, parts = objective(model, coefficients, labels, weights, rng,
                    auxiliary_weight=aux_weight, probe=probe, temporal_targets=targets,
                    motion_mean=mean, motion_scale=scale, auxiliary_rng=aux_rng,
                    auxiliary_steps=max(1, steps), auxiliary_batch=args.aux_batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite DCT loss: {variant}, epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.flow.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                for key, value in parts.items():
                    parts_sum[key] += value.detach().item() * len(labels)
        row = {"epoch": epoch, "auxiliary_steps": steps,
               **{"train_" + key: value / len(training[0]) for key, value in parts_sum.items()}}
        if epoch % args.validate_every == 0 or epoch in (1, args.epochs):
            model.eval()
            clips = sample_motion(model, validation[1], steps=args.eval_steps, draws=args.draws,
                                  batch_size=args.batch_size, seed=args.eval_seed)
            scores = evaluate(clips, validation, pairs, classifier)
            row["validation"] = scores
            if best_scores is None or rank(scores) > rank(best_scores):
                best_scores, best_state, best_epoch = scores, cpu_state(model), epoch
            brief(f"{variant} {epoch}/{args.epochs}, best={best_epoch}, elapsed={time.perf_counter()-start:.0f}s", scores)
        history.append(row)
    model.load_state_dict(best_state)
    selection = {"variant": variant, "seed": args.seed, "epoch": best_epoch, "validation": best_scores}
    save_weights(directory / "model.pt", model_checkpoint(model, pairs, selection))
    write_json(directory / "training.json", {**selection, "history": history, "seconds": time.perf_counter() - start})
    return selection


def suite(args):
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    device = device_for(args.device)
    pairs = load_pairs(args.pairs)
    train_mask, val_mask = pairs["rep"] <= TRAIN_LAST_REP, pairs["rep"] == VAL_REP
    # Intentionally do not construct a test split or read its outcomes in this pilot.
    training, validation = [(torch.as_tensor(pairs["y"][mask], device=device),
                             torch.as_tensor(pairs["label"][mask], device=device)) for mask in (train_mask, val_mask)]
    for data in (training, validation):
        if set(data[1].cpu().numpy()) != set(range(4)):
            raise ValueError("Training and validation must contain all four classes")
        if not torch.isfinite(data[0]).all():
            raise ValueError("Non-finite motion clips")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"}
    source_names = ("dct_oracle.py", "dct_oracle_experiment.py", "joint_learning.py", "eeg_flow.py", "metrics.py", "models.py", "experiment.py", "data.py")
    sources = [Path(__file__).with_name(name) for name in source_names]
    config["sha256"] = {str(path): file_hash(path) for path in (args.pairs, args.checkpoint, args.probe, *sources)}
    config["versions"] = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "scipy", "scikit-learn")}
    config["runtime"] = {"python": sys.version, "platform": platform.platform(), "device": str(device), "cuda": torch.version.cuda}
    path = args.out / "config.json"
    if path.exists():
        if not args.resume or json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Output exists; resume requires unchanged inputs, sources, versions and configuration")
    else:
        write_json(path, config)
    print(f"Label-only validation pilot; train={len(training[0])}, validation={len(validation[0])}, device={device}", flush=True)
    counts = training[1].bincount(minlength=4).float()
    weights = counts.sum() / (4 * counts)
    classifier = fit_motion_classifier(pairs["y"][train_mask], pairs["label"][train_mask])
    seed_all(args.seed)
    frame_weights = frame_flow_weights(args.checkpoint, pairs)
    model = DCTMotionFlow(args.components).to(device)
    model.initialize_trunk(frame_weights)
    model.codec.fit(training[0])
    initial = cpu_state(model)
    save_weights(args.out / "initial.pt", model_checkpoint(model, pairs, {"variant": "initial", "epoch": 0}))
    mean, scale = (torch.as_tensor(pairs[key], device=device) for key in ("motion_mean", "motion_scale"))
    targets = fit_temporal_targets(training[0], training[1], mean, scale)
    probe = ActionProbe().to(device)
    probe_state = torch.load(args.probe, map_location="cpu", weights_only=True)
    probe.load_state_dict(probe_state["state"])
    probe.eval().requires_grad_(False)
    save_weights(args.out / "temporal_targets.pt", {key: value.cpu() for key, value in targets.items()})

    # Representation loss and strong statistical reference use training statistics only.
    reference_path = args.out / "references.json"
    if args.resume and reference_path.exists():
        references = json.loads(reference_path.read_text(encoding="utf-8"))
    else:
        frame = MotionDenoiser(4, width=64, depth=3).to(device).eval()
        frame.load_state_dict(frame_weights)
        references, predictions = {}, {}
        for steps in args.reference_steps:
            sampling = SimpleNamespace(seed=args.eval_seed, steps=steps, samples=args.draws, batch_size=args.batch_size)
            clips = sample_flow(frame, conditions(validation[1]).cpu(), sampling, device)
            key = f"frame_{steps}"
            references[key] = evaluate(clips, validation, pairs, classifier)
            predictions[key] = clips
            brief(key, references[key])
            if steps == args.eval_steps:
                filtered = model.codec.project(torch.as_tensor(clips, device=device)).cpu().numpy()
                references["frame_filtered"] = evaluate(filtered, validation, pairs, classifier)
                predictions["frame_filtered"] = filtered
                brief("frame_filtered", references["frame_filtered"])
        real_projection = model.codec.project(validation[0]).cpu().numpy()
        references["real_projection"] = evaluate(real_projection, validation, pairs, classifier)
        gaussian = fit_gaussian(model.codec, training[0], training[1])
        save_weights(args.out / "gaussian.pt", {**gaussian, "codec": cpu_state(model.codec)})
        generated = sample_gaussian(model.codec, gaussian, validation[1], args, device)
        references["gaussian"] = evaluate(generated, validation, pairs, classifier)
        predictions["gaussian"] = generated
        brief("class_gaussian_DCT_reference", references["gaussian"])
        np.savez_compressed(args.out / "reference_predictions.npz", **predictions,
            target=validation[0].cpu().numpy(), labels=validation[1].cpu().numpy(),
            motion_mean=pairs["motion_mean"], motion_scale=pairs["motion_scale"])
        write_json(reference_path, references)
    selections = []
    for variant in args.variants:
        directory = args.out / variant
        directory.mkdir(exist_ok=True)
        if args.resume and (directory / "training.json").exists() and (directory / "model.pt").exists():
            saved = json.loads((directory / "training.json").read_text(encoding="utf-8"))
            chosen = {key: saved[key] for key in ("variant", "seed", "epoch", "validation")}
        else:
            chosen = train_variant(initial, pairs, training, validation, weights, targets, probe,
                                   classifier, args, device, variant, directory)
        selections.append(chosen)
    # Select once from validation. Sampling-step sweep below never changes the choice.
    best = max(selections, key=lambda row: rank(row["validation"]))
    selected_model, saved = load_dct_model(args.out / best["variant"] / "model.pt", device, pairs)
    save_weights(args.out / "selected_model.pt", saved)
    results = {"selection": best, "variants": selections, "sampling_steps": {}}
    for steps in args.reference_steps:
        clips = sample_motion(selected_model, validation[1], steps=steps, draws=args.draws,
                              batch_size=args.batch_size, seed=args.eval_seed)
        scores = evaluate(clips, validation, pairs, classifier)
        results["sampling_steps"][str(steps)] = scores
        brief(f"selected_DCT_steps_{steps}", scores)
        if steps == args.eval_steps:
            np.savez_compressed(args.out / "selected_predictions.npz", generated=clips,
                target=validation[0].cpu().numpy(), labels=validation[1].cpu().numpy(),
                motion_mean=pairs["motion_mean"], motion_scale=pairs["motion_scale"])
    write_json(args.out / "results.json", results)
    from .dct_oracle_report import make_report
    make_report(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/motion-joint-fusion/selected_model.pt"))
    parser.add_argument("--probe", type=Path, default=Path("runs/motion-joint-fusion/motion_probe.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/motion-dct-oracle"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--components", type=positive_int, default=12)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=positive_int, default=40)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--lr", type=nonnegative_float, default=3e-4)
    parser.add_argument("--aux-weight", type=nonnegative_float, default=0.25)
    parser.add_argument("--aux-batch", type=positive_int, default=16)
    parser.add_argument("--draws", type=positive_int, default=4)
    parser.add_argument("--eval-steps", type=positive_int, default=20)
    parser.add_argument("--reference-steps", type=positive_int, nargs="+", default=[4,20,100])
    parser.add_argument("--eval-seed", type=int, default=100)
    parser.add_argument("--validate-every", type=positive_int, default=5)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.components > MOTION_HZ or args.seed < 0 or args.eval_seed < 0 or args.lr <= 0:
        parser.error("Invalid DCT size, seed or learning rate")
    if args.eval_steps not in args.reference_steps or len(set(args.variants)) != len(args.variants):
        parser.error("Reference steps must include evaluation steps; variants must be unique")
    try:
        suite(args)
    except (ValueError, FileNotFoundError, FloatingPointError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

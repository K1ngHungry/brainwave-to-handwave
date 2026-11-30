"""Train, evaluate, or sample the EEG-to-hand-motion models."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import (
    CLASS_NAMES, DEFAULT_PAIRS, EEG_BAND, EEG_CHANNELS, EEG_HZ, JOINT_VALUES, MOTION_DIM,
    MOTION_HZ, MOVEMENT_CLASSES, PROTOCOL_NAME, REST_LABEL, TEST_LAST_REP, TRAIN_LAST_REP, VAL_REP,
)
from .band_power import DEFAULT_POWER, band_power_condition, load_band_power
from .models import EEGEncoder, MotionDenoiser, MotionDiffusion, MotionRegressor, motion_loss


DEFAULT_RUN = Path("runs/motion-midway-3label")
ENCODERS = ("eegnet", "bandpower")
# What the diffusion model is conditioned on: the encoder's features ("eeg"), nothing ("none", an
# unconditional control), or the true one-hot class ("label", an upper bound).
CONDITIONS = ("eeg", "none", "label")


def load_pairs(path):
    with np.load(path, allow_pickle=False) as archive:
        pairs = {key: archive[key] for key in (
            "x", "y", "label", "subject", "rep", "start_s", "motion_mean", "motion_scale",
        )}
        if "protocol" in archive and archive["protocol"].item() != PROTOCOL_NAME:
            raise ValueError(f"Expected the {EEG_BAND} Hz midway paired dataset")
    n = len(pairs["label"])
    if pairs["x"].shape != (n, EEG_CHANNELS, EEG_HZ) or pairs["y"].shape != (n, MOTION_HZ, MOTION_DIM):
        raise ValueError(f"Expected x (N, 32, 256) and y (N, 30, {MOTION_DIM}) in the paired dataset")
    if not all(pairs[key].shape == (n,) for key in ("label", "subject", "rep", "start_s")):
        raise ValueError("Each paired window needs one label, subject, repetition, and start time")
    n_classes = len(CLASS_NAMES)
    if not np.isin(pairs["label"], range(n_classes)).all() or not np.isin(
        pairs["rep"], range(1, TEST_LAST_REP + 1)
    ).all():
        raise ValueError(f"Expected labels 0–{n_classes - 1} and repetitions 1–8")
    for key in ("motion_mean", "motion_scale"):
        if pairs[key].shape != (MOTION_DIM,) or not np.isfinite(pairs[key]).all():
            raise ValueError(f"Expected {MOTION_DIM} finite values for {key}")
    if np.any(pairs["motion_scale"] <= 0):
        raise ValueError("Motion scales must be positive")
    return pairs


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def batches(first, second, batch_size, shuffle=False):
    return DataLoader(TensorDataset(first, second), batch_size=batch_size, shuffle=shuffle)


def fit(model, name, train, val, loss, epochs, lr, device, on_epoch=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        for inputs, targets in train:
            optimizer.zero_grad(set_to_none=True)
            error = loss(model, inputs.to(device), targets.to(device), None)
            if not torch.isfinite(error):
                raise FloatingPointError(f"{name}: non-finite training loss at epoch {epoch}")
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_total += error.detach().item() * len(inputs)

        model.eval()
        # Use the same validation noise each epoch to make checkpoint selection comparable.
        rng = torch.Generator(device=device).manual_seed(0)
        val_total = 0.0
        with torch.no_grad():
            for inputs, targets in val:
                error = loss(model, inputs.to(device), targets.to(device), rng)
                val_total += error.item() * len(inputs)
        val_loss = val_total / len(val.dataset)
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"{name}: non-finite validation loss at epoch {epoch}")
        if val_loss < best:
            best = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{name} {epoch:>3}/{epochs}: train {train_total / len(train.dataset):.4f}"
                  f"  val {val_loss:.4f}  best {best:.4f}", flush=True)
        if on_epoch is not None:
            on_epoch(epoch, model)
    model.load_state_dict(best_state)
    return best_state


@torch.no_grad()
def encode(encoder, x, batch_size, device):
    encoder.eval()
    return torch.cat([encoder.encode(batch.to(device)).cpu() for batch in x.split(batch_size)])


def make_models(feature_dim=None, condition="eeg"):
    """EEGNet and both generators. Pass `feature_dim` when the condition does not come from EEGNet.

    A "label" diffusion model is conditioned on the one-hot class instead of the features.
    """
    encoder = EEGEncoder() if feature_dim is None else None
    feature_dim = feature_dim or encoder.feature_dim
    diffusion_dim = len(CLASS_NAMES) if condition == "label" else feature_dim
    return encoder, MotionRegressor(feature_dim), MotionDenoiser(diffusion_dim)


def diffusion_condition(condition, features, labels, denoiser):
    """The diffusion model's input for each window: the features, the one-hot class, or the null token."""
    if condition == "label":
        return F.one_hot(torch.as_tensor(labels).long(), len(CLASS_NAMES)).float()
    if condition == "none":
        # This model only ever saw the null token, so every guidance weight gives the same unconditional output.
        return denoiser.null_condition.detach().cpu().expand(len(features), -1).clone()
    return features


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def save_checkpoint(path, pairs, encoder_part, condition, regression_state, diffusion_state):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"protocol": PROTOCOL_NAME, **encoder_part, "diffusion_condition": condition,
                "regression": regression_state, "diffusion": diffusion_state,
                "motion_mean": torch.from_numpy(pairs["motion_mean"]),
                "motion_scale": torch.from_numpy(pairs["motion_scale"])}, path)


def train(args, pairs, device):
    train_mask, val_mask = pairs["rep"] <= TRAIN_LAST_REP, pairs["rep"] == VAL_REP
    if not train_mask.any() or not val_mask.any():
        raise ValueError("Both train (rep 1–5) and validation (rep 6) windows are required")
    x_train, x_val = (torch.from_numpy(pairs["x"][mask]).float() for mask in (train_mask, val_mask))
    y_train, y_val = (torch.from_numpy(pairs["y"][mask]).float() for mask in (train_mask, val_mask))
    labels = torch.from_numpy(pairs["label"]).long()
    train_labels, val_labels = labels[train_mask], labels[val_mask]
    move_train, move_val = train_labels != REST_LABEL, val_labels != REST_LABEL
    if move_train.all() or not move_val.any():
        raise ValueError("Expected rest in the generator training split and movements in encoder validation")
    # The paired archive reserves label 0 for rest. EEGNet has only three outputs.
    encoder_train_labels = train_labels[move_train] - 1
    encoder_val_labels = val_labels[move_val] - 1
    counts = encoder_train_labels.bincount(minlength=len(MOVEMENT_CLASSES)).to(device)
    if (counts == 0).any():
        raise ValueError(f"EEGNet training requires all {len(MOVEMENT_CLASSES)} executed movements")
    class_weight = counts.sum() / (len(counts) * counts)
    condition = None
    if args.init_from is not None:
        # Keep an earlier run's conditions (frozen EEGNet or band power) and regression; train only diffusion.
        condition, regression, _ = load_models(args.init_from, pairs, device, args.batch_size)
        source = torch.load(args.init_from, map_location="cpu", weights_only=True)
        encoder_part = {key: source[key] for key in ("encoder_kind", "encoder_classes", "encoder", "condition")
                        if key in source}
        regression_state = cpu_state(regression)
        print(f"Reusing the encoder and regression from {args.init_from}", flush=True)
    elif args.encoder == "bandpower":
        condition = torch.from_numpy(band_power_condition(pairs, load_band_power(args.band_power, pairs)))
    encoder, fresh_regression, denoiser = make_models(None if condition is None else condition.shape[1],
                                                      args.condition)
    if args.init_from is None:
        regression = fresh_regression
    regression, denoiser = regression.to(device), denoiser.to(device)
    schedule = MotionDiffusion().to(device)
    # "none" replaces every condition with the null token, in training and validation alike.
    train_dropout, val_dropout = (1.0, 1.0) if args.condition == "none" else (0.1, 0.0)

    def encoder_loss(model, x, label, _rng):
        return (F.cross_entropy(model(x), label, reduction="none") * class_weight[label]).mean()

    def regression_loss(model, features, motion, _rng):
        return motion_loss(model(features), motion, args.velocity_weight)

    def diffusion_loss(model, features, motion, rng):
        return schedule.loss(model, motion, features, velocity_weight=args.velocity_weight,
                             condition_dropout=train_dropout if model.training else val_dropout, generator=rng)

    if condition is None:
        encoder.to(device)
        encoder_state = fit(encoder, "EEGNet (three movements)",
                            batches(x_train[move_train], encoder_train_labels, args.batch_size, True),
                            batches(x_val[move_val], encoder_val_labels, args.batch_size), encoder_loss,
                            args.encoder_epochs, args.lr, device)
        encoder.requires_grad_(False)
        # The frozen encoder supplies features for both rest and movement windows.
        c_train = encode(encoder, x_train, args.batch_size, device)
        c_val = encode(encoder, x_val, args.batch_size, device)
        encoder_part = {"encoder_kind": "eegnet", "encoder_classes": list(MOVEMENT_CLASSES), "encoder": encoder_state}
    else:
        # Band-power conditions are fixed per window, so the checkpoint stores them for every window.
        c_train, c_val = condition[train_mask], condition[val_mask]
        if args.init_from is None:
            encoder_part = {"encoder_kind": "bandpower", "condition": condition}
    train_loader = batches(c_train, y_train, args.batch_size, True)
    val_loader = batches(c_val, y_val, args.batch_size)
    if args.init_from is None:
        regression_state = fit(regression, "Regression", train_loader, val_loader, regression_loss,
                               args.regression_epochs, args.lr, device)
    if args.condition == "label":
        n_classes = len(CLASS_NAMES)
        train_loader = batches(F.one_hot(train_labels, n_classes).float(), y_train, args.batch_size, True)
        val_loader = batches(F.one_hot(val_labels, n_classes).float(), y_val, args.batch_size)

    def snapshot(epoch, model):
        if args.save_every and epoch % args.save_every == 0:
            path = args.checkpoint.with_name(f"{args.checkpoint.stem}_epoch{epoch}{args.checkpoint.suffix}")
            save_checkpoint(path, pairs, encoder_part, args.condition, regression_state, cpu_state(model))

    diffusion_state = fit(denoiser, f"Diffusion ({args.condition})", train_loader, val_loader, diffusion_loss,
                          args.diffusion_epochs, args.lr, device, on_epoch=snapshot)

    save_checkpoint(args.checkpoint, pairs, encoder_part, args.condition, regression_state, diffusion_state)
    print(f"Saved {args.checkpoint}")


def load_models(path, pairs, device, batch_size=256):
    """Return the condition vector of every paired window and the two trained generators."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights.get("protocol") != PROTOCOL_NAME:
        raise ValueError("Expected a checkpoint trained on the midway paired dataset")
    kind = weights.get("encoder_kind", "eegnet")  # checkpoints from before the band-power encoder have no kind
    if kind == "eegnet" and weights.get("encoder_classes") != list(MOVEMENT_CLASSES):
        raise ValueError("Expected a checkpoint with the three-movement EEG encoder")
    for key in ("motion_mean", "motion_scale"):
        if not np.array_equal(weights[key].numpy(), pairs[key]):
            raise ValueError("The checkpoint and paired dataset have different motion normalization")
    if kind == "bandpower":
        features = weights["condition"]
        if len(features) != len(pairs["label"]):
            raise ValueError("The checkpoint's band-power conditions do not match the paired dataset")
    encoder, regression, denoiser = make_models(None if kind == "eegnet" else features.shape[1],
                                                checkpoint_condition(path, weights))
    for model, key in ((encoder, "encoder"), (regression, "regression"), (denoiser, "diffusion")):
        if model is not None:
            model.load_state_dict(weights[key])
            model.to(device).eval()
    if kind == "eegnet":
        features = encode(encoder, torch.from_numpy(pairs["x"]).float(), batch_size, device)
    return features, regression, denoiser


def checkpoint_condition(path, weights=None):
    """The diffusion condition a checkpoint was trained with. Checkpoints from before the option are "eeg"."""
    if weights is None:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    condition = weights.get("diffusion_condition", "eeg")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown diffusion condition {condition!r} in {path}")
    return condition


@torch.no_grad()
def sample_diffusion(denoiser, features, guidance, args, device):
    # Identical seed, examples, and batching for each guidance value.
    rng = torch.Generator(device=device).manual_seed(args.seed)
    schedule = MotionDiffusion().to(device)
    clips = []
    for batch in features.repeat_interleave(args.samples, dim=0).split(args.batch_size):
        clips.append(schedule.sample(denoiser, batch.to(device), steps=args.steps,
                                     guidance=guidance, generator=rng).cpu())
    return torch.cat(clips).reshape(len(features), args.samples, denoiser.frames, denoiser.motion_dim).numpy()


@torch.no_grad()
def evaluate(args, pairs, device):
    from .metrics import evaluate_motion, fit_motion_classifier

    test_mask = pairs["rep"] > VAL_REP
    train_mask = pairs["rep"] <= TRAIN_LAST_REP
    if not test_mask.any():
        raise ValueError("No test windows in repetitions 7–8")
    if not train_mask.any():
        raise ValueError("No training windows for the motion classifier")
    features, regression, denoiser = load_models(args.checkpoint, pairs, device, args.batch_size)
    features = features[torch.from_numpy(test_mask)]
    target = pairs["y"][test_mask]
    labels = pairs["label"][test_mask]
    condition = checkpoint_condition(args.checkpoint)
    diffusion_input = diffusion_condition(condition, features, labels, denoiser)
    classifier = fit_motion_classifier(pairs["y"][train_mask], pairs["label"][train_mask])
    regression_clips = torch.cat([regression(batch.to(device)).cpu() for batch in features.split(args.batch_size)])
    metric_args = (target, labels, pairs["motion_mean"], pairs["motion_scale"], classifier)
    results = {
        "protocol": PROTOCOL_NAME, "eeg_band_hz": EEG_BAND,
        "motion_features_per_frame": MOTION_DIM, "class_names": CLASS_NAMES,
        "encoder_classes": MOVEMENT_CLASSES, "condition_features": features.shape[1],
        "diffusion_condition": condition,
        "test_windows": len(target), "seed": args.seed,
        "ddim_steps": args.steps, "diffusion_samples_per_window": args.samples,
        "regression": evaluate_motion(regression_clips.numpy(), *metric_args),
        "diffusion": {},
    }
    for guidance in args.guidance:
        print(f"Evaluating DDIM guidance {guidance:g}", flush=True)
        clips = sample_diffusion(denoiser, diffusion_input, guidance, args, device)
        results["diffusion"][str(guidance)] = evaluate_motion(clips, *metric_args)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


@torch.no_grad()
def sample(args, pairs, device):
    if args.window is not None:
        index = args.window
    elif args.movement is not None:
        # The test window of this class with the median fingertip motion: a typical example, not an outlier.
        test = np.flatnonzero((pairs["rep"] > VAL_REP) & (pairs["label"] == CLASS_NAMES.index(args.movement)))
        if not len(test):
            raise ValueError(f"No test window of class {args.movement}")
        motion = pairs["y"][test, :, :JOINT_VALUES].std(axis=1).mean(axis=1)
        index = int(test[np.argsort(motion)[len(test) // 2]])
    else:
        test = np.flatnonzero(pairs["rep"] > VAL_REP)
        if not len(test):
            raise ValueError("No test window found. Select a paired window with --window.")
        index = int(test[0])
    if not 0 <= index < len(pairs["x"]):
        raise ValueError("--window must be a valid zero-based index in the paired dataset")

    features, regression, denoiser = load_models(args.checkpoint, pairs, device, args.batch_size)
    features = features[index:index + 1]
    condition = checkpoint_condition(args.checkpoint)
    diffusion_input = diffusion_condition(condition, features, pairs["label"][index:index + 1], denoiser)

    def physical(clip):
        return clip * pairs["motion_scale"] + pairs["motion_mean"]

    guided = [sample_diffusion(denoiser, diffusion_input, w, args, device)[0] for w in args.guidance]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as output:
        np.savez_compressed(output, window=index, subject=pairs["subject"][index], rep=pairs["rep"][index],
                            label=pairs["label"][index], start_s=pairs["start_s"][index], fps=MOTION_HZ,
                            protocol=PROTOCOL_NAME, condition=condition,
                            guidance=args.guidance, target=physical(pairs["y"][index]),
                            regression=physical(regression(features.to(device))[0].cpu().numpy()),
                            diffusion=physical(np.stack(guided)))
    print(f"Saved window {index} to {args.out}")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative_float(value):
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    common.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="holds models.pt, metrics.json, sample.npz")
    common.add_argument("--checkpoint", type=Path, help="default: <run-dir>/models.pt")
    common.add_argument("--batch-size", type=positive_int, default=32)
    common.add_argument("--device", default="auto", help="auto, cpu, cuda, or a device such as cuda:1")
    common.add_argument("--seed", type=int, default=0)

    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", parents=[common], help="Train EEGNet, regression, and diffusion")
    trainer.add_argument("--encoder", choices=ENCODERS, default="eegnet",
                         help="eegnet: frozen three-action EEGNet (midway). bandpower: see band_power.py")
    trainer.add_argument("--band-power", type=Path, default=DEFAULT_POWER)
    trainer.add_argument("--encoder-epochs", type=positive_int, default=40)
    trainer.add_argument("--regression-epochs", type=positive_int, default=100)
    trainer.add_argument("--diffusion-epochs", type=positive_int, default=200)
    trainer.add_argument("--lr", type=float, default=3e-4)
    trainer.add_argument("--velocity-weight", type=nonnegative_float, default=1.0)
    trainer.add_argument("--condition", choices=CONDITIONS, default="eeg",
                         help="Diffusion input: the encoder's features (default), none (unconditional control), "
                              "or label (true class, an upper bound)")
    trainer.add_argument("--init-from", type=Path,
                         help="Reuse this checkpoint's encoder and regression; train only the diffusion model")
    trainer.add_argument("--save-every", type=positive_int,
                         help="Also save a full checkpoint every N diffusion epochs (<checkpoint>_epochN.pt)")

    sampling = argparse.ArgumentParser(add_help=False)
    sampling.add_argument("--samples", type=positive_int, default=10, help="Diffusion samples per EEG window")
    sampling.add_argument("--steps", type=positive_int, default=50, help="DDIM denoising steps")
    sampling.add_argument("--guidance", nargs="+", type=nonnegative_float, default=[0.0, 1.0, 2.0, 3.0])
    evaluator = commands.add_parser("evaluate", parents=[common, sampling], help="Run the E1/E2 test comparison")
    evaluator.add_argument("--out", type=Path, help="default: <run-dir>/metrics.json")
    sampler = commands.add_parser("sample", parents=[common, sampling], help="Export one window's motion clips")
    picked = sampler.add_mutually_exclusive_group()
    picked.add_argument("--window", type=int, help="Zero-based source index (defaults to the first test window)")
    picked.add_argument("--class", dest="movement", choices=CLASS_NAMES,
                        help="Use the typical (median-motion) test window of this class")
    sampler.add_argument("--out", type=Path, help="default: <run-dir>/sample.npz")

    args = parser.parse_args()
    if args.command == "train" and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    if args.command != "train" and args.steps > 1000:
        parser.error("--steps cannot exceed the 1000 training diffusion steps")
    args.checkpoint = args.checkpoint or args.run_dir / "models.pt"
    if args.command == "train" and args.init_from and args.init_from.resolve() == args.checkpoint.resolve():
        parser.error("--init-from and --checkpoint must differ so the source checkpoint is not overwritten")
    if args.command != "train":
        args.out = args.out or args.run_dir / {"evaluate": "metrics.json", "sample": "sample.npz"}[args.command]
    torch.manual_seed(args.seed)
    try:
        command = {"train": train, "evaluate": evaluate, "sample": sample}[args.command]
        command(args, load_pairs(args.pairs), device_for(args.device))
    except (FileNotFoundError, ValueError, ModuleNotFoundError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

"""Diffusion conditioned on the EEG's belief about the movement, plus a subject token.

The condition has two parts. The EEG part is the belief, four probabilities for rest and the three
actions decoded from the window's band power (band_power.condition_belief). The subject part is a
one-hot code, so the model can learn each person's hand pose. Guidance acts on the EEG part only:
w = 0 drops the EEG and keeps the subject, which is the no-EEG control.

Two ways to train the EEG part (--condition):

  belief  The diffusion model sees the soft belief, as decoded, in training and at sampling.
  label   It sees the true condition in training. At sampling, each draw gets a condition drawn
          from the belief (sharpened by --temperature; 0 takes the most likely one).

    uv run python -m motion_generation.belief_diffusion train
    uv run python -m motion_generation.belief_diffusion evaluate
    uv run python -m motion_generation.belief_diffusion sample --window 2591

Controls for `evaluate`: --control shuffled permutes beliefs among each subject's windows, and
--control label replaces the belief with the true condition (the ceiling for this generator).
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .band_power import DEFAULT_POWER, condition_belief, load_band_power
from .data import CLASS_NAMES, DEFAULT_PAIRS, MOTION_HZ, PROTOCOL_NAME, TRAIN_LAST_REP, VAL_REP
from .experiment import batches, device_for, fit, load_pairs, nonnegative_float, positive_int
from .models import MotionDenoiser, MotionDiffusion, MotionRegressor, motion_loss

DEFAULT_RUN = Path("runs/motion-belief")
EEG_DIM = len(CLASS_NAMES)
SPLITS = {"val": lambda rep: rep == VAL_REP, "test": lambda rep: rep > VAL_REP}


def encode_belief(belief):
    """Probabilities (or one-hot labels) as roughly unit-scale condition values."""
    return (torch.as_tensor(belief, dtype=torch.float32) - 1 / EEG_DIM) * 2


def subject_code(subject, subjects):
    return torch.from_numpy((subject[:, None] == np.asarray(subjects)[None]).astype(np.float32))


@torch.no_grad()
def validation_loss(model, schedule, condition, clean, draws=16):
    """Denoising loss with the same noise and evenly spread noise levels on every call."""
    rng = torch.Generator(device=clean.device).manual_seed(0)
    total = 0.0
    for draw in range(draws):
        timestep = (torch.arange(len(clean), device=clean.device) * 997 + draw * 61) % schedule.timesteps + 1
        alpha = schedule.alpha_bar[timestep, None, None]
        noise = torch.randn(clean.shape, device=clean.device, generator=rng)
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
        total += motion_loss(model(noisy, timestep, condition), clean).item()
    return total / draws


def train(args, pairs, device):
    belief = condition_belief(pairs, load_band_power(args.band_power, pairs))
    subjects = np.unique(pairs["subject"]).tolist()
    code = subject_code(pairs["subject"], subjects)
    soft = encode_belief(belief)
    true = encode_belief(np.eye(EEG_DIM)[pairs["label"]])
    train_mask = torch.from_numpy(pairs["rep"] <= TRAIN_LAST_REP)
    val_mask = torch.from_numpy(pairs["rep"] == VAL_REP)
    motion = torch.from_numpy(pairs["y"]).float()

    # Regression always sees the decoded belief: it is the deterministic EEG-to-motion baseline.
    decoded = torch.cat([soft, code], dim=1)
    regression = MotionRegressor(decoded.shape[1]).to(device)
    regression_state = fit(
        regression, "Regression", batches(decoded[train_mask], motion[train_mask], args.batch_size, True),
        batches(decoded[val_mask], motion[val_mask], args.batch_size),
        lambda model, condition, clip, _rng: motion_loss(model(condition), clip, args.velocity_weight),
        args.regression_epochs, args.lr, device)

    eeg = true if args.condition == "label" else soft
    eeg_train, code_train, clean_train = (x[train_mask].to(device) for x in (eeg, code, motion))
    val_condition = torch.cat([eeg, code], dim=1)[val_mask].to(device)
    clean_val = motion[val_mask].to(device)
    denoiser = MotionDenoiser(decoded.shape[1]).to(device)
    schedule = MotionDiffusion().to(device)
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=args.lr)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    average = copy.deepcopy(denoiser).requires_grad_(False)  # exponential moving average of the weights
    best, diffusion_state = float("inf"), None
    for step in range(1, args.steps + 1):
        denoiser.train()
        rows = torch.randint(len(clean_train), (args.batch_size,), device=device)
        dropped = torch.rand((args.batch_size, 1), device=device) < args.eeg_dropout
        condition = torch.cat([torch.where(dropped, denoiser.null_condition[:EEG_DIM], eeg_train[rows]),
                               code_train[rows]], dim=1)
        loss = schedule.loss(denoiser, clean_train[rows], condition, args.velocity_weight, condition_dropout=0.0)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Diffusion: non-finite training loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
        optimizer.step()
        decay.step()
        keep = min(args.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for slow, fast in zip(average.parameters(), denoiser.parameters()):
                slow.lerp_(fast, 1 - keep)
        if step % 500 == 0 or step == args.steps:
            average.eval()
            val = validation_loss(average, schedule, val_condition, clean_val)
            if val < best:
                best, diffusion_state = val, {k: v.detach().cpu().clone() for k, v in average.state_dict().items()}
            if step % 5000 == 0 or step == args.steps:
                print(f"Diffusion {step:>6}/{args.steps}: train {loss.item():.4f}  val {val:.4f}  best {best:.4f}",
                      flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "belief", "protocol": PROTOCOL_NAME, "condition": args.condition, "subjects": subjects,
                "belief": torch.from_numpy(belief), "regression": regression_state, "diffusion": diffusion_state,
                "motion_mean": torch.from_numpy(pairs["motion_mean"]),
                "motion_scale": torch.from_numpy(pairs["motion_scale"])}, args.checkpoint)
    print(f"Saved {args.checkpoint}")


class BeliefGenerator:
    """A trained checkpoint: regress or draw standardized clips for windows of the paired archive."""

    def __init__(self, path, pairs, device):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if weights.get("kind") != "belief" or weights.get("protocol") != PROTOCOL_NAME:
            raise ValueError(f"{path} is not a belief-diffusion checkpoint for the midway paired dataset")
        for key in ("motion_mean", "motion_scale"):
            if not np.array_equal(weights[key].numpy(), pairs[key]):
                raise ValueError("The checkpoint and paired dataset have different motion normalization")
        self.belief = weights["belief"].numpy()
        if len(self.belief) != len(pairs["label"]):
            raise ValueError("The checkpoint's beliefs do not match the paired dataset")
        self.condition, self.device = weights["condition"], device
        self.code = subject_code(pairs["subject"], weights["subjects"])
        width = EEG_DIM + self.code.shape[1]
        self.regression, self.denoiser = MotionRegressor(width), MotionDenoiser(width)
        for model, key in ((self.regression, "regression"), (self.denoiser, "diffusion")):
            model.load_state_dict(weights[key])
            model.to(device).eval()
        self.schedule = MotionDiffusion().to(device)

    @torch.no_grad()
    def regress(self, windows, belief=None):
        belief = self.belief[windows] if belief is None else belief
        condition = torch.cat([encode_belief(belief), self.code[windows]], dim=1)
        return torch.cat([self.regression(c.to(self.device)).cpu() for c in condition.split(1024)]).numpy()

    @torch.no_grad()
    def draw(self, windows, guidance, *, draws=10, steps=50, temperature=1.0, seed=0, belief=None,
             batch_size=4096):
        """(windows, draws, frames, features). `belief` overrides the decoded belief, for controls."""
        belief = self.belief[windows] if belief is None else np.asarray(belief, dtype=np.float32)
        if self.condition == "label":  # one condition per draw, from the sharpened belief
            if temperature > 0:
                sharp = belief.astype(np.float64) ** (1 / temperature)
            else:
                sharp = (belief == belief.max(axis=1, keepdims=True)).astype(np.float64)
            cumulative = np.cumsum(sharp / sharp.sum(axis=1, keepdims=True), axis=1)
            uniform = np.random.default_rng(seed).random((len(belief), draws, 1))
            chosen = (uniform > cumulative[:, None, :]).sum(axis=-1).clip(max=EEG_DIM - 1)
            eeg = encode_belief(np.eye(EEG_DIM)[chosen.reshape(-1)])
        else:
            eeg = encode_belief(belief).repeat_interleave(draws, dim=0)
        code = self.code[windows].repeat_interleave(draws, dim=0)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        clips = []
        for part, subject in zip(eeg.split(batch_size), code.split(batch_size)):
            part, subject = part.to(self.device), subject.to(self.device)
            no_eeg = torch.cat([self.denoiser.null_condition[:EEG_DIM].expand(len(part), -1), subject], dim=1)
            clips.append(self.schedule.sample(self.denoiser, torch.cat([part, subject], dim=1), steps=steps,
                                              guidance=guidance, generator=rng, unconditional=no_eeg).cpu())
        return torch.cat(clips).reshape(len(belief), draws, *clips[0].shape[1:]).numpy()


def evaluate(args, pairs, device):
    from .metrics import evaluate_motion, fit_motion_classifier

    generator = BeliefGenerator(args.checkpoint, pairs, device)
    windows = np.flatnonzero(SPLITS[args.split](pairs["rep"]))
    train_mask = pairs["rep"] <= TRAIN_LAST_REP
    labels = pairs["label"][windows]
    belief = generator.belief[windows]
    if args.control == "shuffled":  # same beliefs, paired with the wrong windows of the same subject
        rng = np.random.default_rng(args.seed)
        for subject in np.unique(pairs["subject"]):
            rows = np.flatnonzero(pairs["subject"][windows] == subject)
            belief[rows] = belief[rng.permutation(rows)]
    elif args.control == "label":
        belief = np.eye(EEG_DIM, dtype=np.float32)[labels]
    classifier = fit_motion_classifier(pairs["y"][train_mask], pairs["label"][train_mask])
    metric_args = (pairs["y"][windows], labels, pairs["motion_mean"], pairs["motion_scale"], classifier)
    results = {
        "protocol": PROTOCOL_NAME, "condition": generator.condition, "control": args.control,
        "split": args.split, "windows": len(windows), "seed": args.seed, "ddim_steps": args.steps,
        "diffusion_samples_per_window": args.samples, "temperature": args.temperature,
        "class_names": CLASS_NAMES,
        "regression": evaluate_motion(generator.regress(windows, belief), *metric_args),
        "diffusion": {},
    }
    for guidance in args.guidance:
        print(f"Evaluating DDIM guidance {guidance:g}", flush=True)
        clips = generator.draw(windows, guidance, draws=args.samples, steps=args.steps,
                               temperature=args.temperature, seed=args.seed, belief=belief)
        results["diffusion"][str(guidance)] = evaluate_motion(clips, *metric_args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


def sample(args, pairs, device):
    generator = BeliefGenerator(args.checkpoint, pairs, device)
    index = int(np.flatnonzero(pairs["rep"] > VAL_REP)[0]) if args.window is None else args.window
    if not 0 <= index < len(pairs["label"]):
        raise ValueError("--window must be a valid zero-based index in the paired dataset")

    def physical(clip):
        return clip * pairs["motion_scale"] + pairs["motion_mean"]

    guided = [generator.draw([index], w, draws=args.samples, steps=args.steps, temperature=args.temperature,
                             seed=args.seed)[0] for w in args.guidance]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as output:
        np.savez_compressed(output, window=index, subject=pairs["subject"][index], rep=pairs["rep"][index],
                            label=pairs["label"][index], start_s=pairs["start_s"][index], fps=MOTION_HZ,
                            protocol=PROTOCOL_NAME, guidance=args.guidance, belief=generator.belief[index],
                            target=physical(pairs["y"][index]), regression=physical(generator.regress([index])[0]),
                            diffusion=physical(np.stack(guided)))
    print(f"Saved window {index} to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    common.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="holds models.pt, metrics.json, sample.npz")
    common.add_argument("--checkpoint", type=Path, help="default: <run-dir>/models.pt")
    common.add_argument("--device", default="auto", help="auto, cpu, cuda, or a device such as cuda:1")
    common.add_argument("--seed", type=int, default=0)

    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", parents=[common], help="Train regression and diffusion")
    trainer.add_argument("--condition", choices=("belief", "label"), default="belief")
    trainer.add_argument("--band-power", type=Path, default=DEFAULT_POWER)
    trainer.add_argument("--steps", type=positive_int, default=45000, help="diffusion optimizer steps")
    trainer.add_argument("--regression-epochs", type=positive_int, default=100)
    trainer.add_argument("--batch-size", type=positive_int, default=32)
    trainer.add_argument("--lr", type=float, default=3e-4)
    trainer.add_argument("--ema", type=float, default=0.999, help="weight-averaging decay")
    trainer.add_argument("--eeg-dropout", type=float, default=0.1, help="chance of training without the EEG part")
    trainer.add_argument("--velocity-weight", type=nonnegative_float, default=1.0)

    sampling = argparse.ArgumentParser(add_help=False)
    sampling.add_argument("--samples", type=positive_int, default=10, help="Diffusion samples per EEG window")
    sampling.add_argument("--steps", type=positive_int, default=50, help="DDIM denoising steps")
    sampling.add_argument("--guidance", nargs="+", type=nonnegative_float, default=[0.0, 1.0, 2.0, 3.0])
    sampling.add_argument("--temperature", type=nonnegative_float, default=1.0,
                          help="label checkpoints: sharpen the belief before drawing a condition (0 = most likely)")
    evaluator = commands.add_parser("evaluate", parents=[common, sampling], help="Score generated motion")
    evaluator.add_argument("--split", choices=tuple(SPLITS), default="test")
    evaluator.add_argument("--control", choices=("none", "shuffled", "label"), default="none")
    evaluator.add_argument("--out", type=Path, help="default: <run-dir>/metrics[_<split>][_<control>].json")
    sampler = commands.add_parser("sample", parents=[common, sampling], help="Export one window's motion clips")
    sampler.add_argument("--window", type=int, help="Zero-based source index (defaults to the first test window)")
    sampler.add_argument("--out", type=Path, help="default: <run-dir>/sample.npz")

    args = parser.parse_args()
    args.checkpoint = args.checkpoint or args.run_dir / "models.pt"
    if args.command == "evaluate" and args.out is None:
        suffix = ("" if args.split == "test" else f"_{args.split}") + ("" if args.control == "none" else f"_{args.control}")
        args.out = args.run_dir / f"metrics{suffix}.json"
    if args.command == "sample" and args.out is None:
        args.out = args.run_dir / "sample.npz"
    torch.manual_seed(args.seed)
    try:
        command = {"train": train, "evaluate": evaluate, "sample": sample}[args.command]
        command(args, load_pairs(args.pairs), device_for(args.device))
    except (FileNotFoundError, ValueError, ModuleNotFoundError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

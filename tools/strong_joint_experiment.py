"""Controlled A/B/C joint-learning pilot with a gap-safe pretrained generator."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reproduce_team_final import COMMIT, digest
from strong_joint_common import OUT, load_upstream, lock, prepare_development, write_json
from strong_joint_model import BandPowerEncoder, cpu_state, encode_condition, straight_through


SETTINGS = {
    "train_reps": [1, 2, 3, 4], "gap_rep": 5, "validation_rep": 6, "no_test_rows": True,
    "encoder": "trainable per-subject two-stage linear decoder + zero-initialized shared 192→64→4 residual",
    "input": "six continuous-filtered log-power bands spanning 1–45 Hz; no motion-derived encoder inputs",
    "warm_epochs": 20, "epochs": 30, "batch_size": 64, "check_every": 5,
    "encoder_head_lr": 1e-4, "encoder_residual_lr": 3e-4, "generator_lr": 1e-5,
    "weight_decay": 1e-3, "classification_weight": 1., "generation_weight": 1., "anchor_weight": 1.,
    "gumbel_temperature": 1., "validation_steps": 50, "selection_draws": 4, "final_draws": 10,
    "modes": {"A": "classification only, frozen generator", "B": "classification + generation, frozen generator",
              "C": "joint encoder/generator, classification + generation + true-label anchor"},
    "selection": "max validation pure-three-action balanced accuracy, then four-class, rest/movement, then CE; epoch zero eligible",
    "encoder_guards": "four-class and rest/movement no more than 1 pp below initial",
    "generator_guards": "all physical/diversity checks; oracle movement/four-class no more than 1 pp below initial",
    "expand_rule": "B or C at least +2 pp pure-three-action over A, four-class and rest/movement >= A minus 1 pp, G guards pass",
    "interpretation": "single-seed pilot is a development screen, not evidence of generalization",
}


def rank(metrics):
    return (metrics["actions"], metrics["conditions"], metrics["rest_vs_movement"], -metrics["cross_entropy"])


def encoder_ok(metrics, initial):
    return all(metrics[k] >= initial[k] - .01 for k in ("conditions", "rest_vs_movement"))


def generator_ok(scores, initial):
    physical = scores["quality"]["checks"]
    return (all(v for k, v in physical.items() if k not in ("movement_class", "four_classes"))
            and all(scores["scores"][k] >= initial["scores"][k] - .01
                    for k in ("movement_macro_accuracy", "task_macro_accuracy")))


@torch.no_grad()
def encoder_metrics(encoder, power, subjects, labels):
    from motion_generation.eeg_classifier import scores
    encoder.eval()
    logits = encoder(power, subjects)
    p = logits.softmax(1).cpu().numpy()
    result = scores(p, labels.cpu().numpy(), 4)
    result["cross_entropy"] = float(F.cross_entropy(logits, labels))
    return result, p


@torch.no_grad()
def draw(denoiser, schedule, probability, subjects, known, *, draws, seed, policy="argmax", guidance=1.):
    p = torch.as_tensor(probability, dtype=torch.float32, device=known.device)
    if policy == "argmax":
        belief = F.one_hot(p.argmax(1), 4).float().repeat_interleave(draws, dim=0)
    else:
        rng = torch.Generator(device=p.device).manual_seed(seed + 10000)
        selected = torch.multinomial(p, draws, replacement=True, generator=rng)
        belief = F.one_hot(selected.flatten(), 4).float()
    subject = subjects.repeat_interleave(draws)
    condition = encode_condition(belief, subject, known)
    no_eeg = torch.cat((denoiser.null_condition[:4].expand(len(condition), -1), condition[:, 4:]), dim=1)
    rng = torch.Generator(device=known.device).manual_seed(seed)
    clips = []
    denoiser.eval()
    for part, empty in zip(condition.split(1024), no_eeg.split(1024)):
        clips.append(schedule.sample(denoiser, part, steps=50, guidance=guidance, generator=rng,
                                     unconditional=empty).cpu().numpy())
    return np.concatenate(clips).reshape(len(p), draws, 30, 19)


def motion_metrics(clips, pairs, keep, classifier):
    from motion_generation.metrics import evaluate_motion, _motion_features
    from motion_generation.data import CLASS_NAMES
    from audit_team_generator import quality
    labels = pairs["label"][keep]
    scores = evaluate_motion(clips, pairs["y"][keep], labels, pairs["motion_mean"], pairs["motion_scale"], classifier)
    predicted = classifier.predict(_motion_features(clips).reshape(-1, 57)).reshape(len(labels), -1)
    return {
        "scores": scores, "quality": quality(clips, scores, pairs["y"][keep], labels, CLASS_NAMES),
        "rest_false_move_rate": float((predicted[labels == 0] != 0).mean()),
        "movement_false_rest_rate": float((predicted[labels != 0] == 0).mean()),
    }


def denoising_losses(encoder, denoiser, schedule, power, subjects, labels, motion, known, noise_rng, choice_rng, anchor):
    from motion_generation.models import motion_loss
    logits = encoder(power, subjects)
    belief = straight_through(logits, choice_rng, SETTINGS["gumbel_temperature"])
    condition = encode_condition(belief, subjects, known)
    timestep = torch.randint(1, schedule.timesteps + 1, (len(power),), device=power.device, generator=noise_rng)
    alpha = schedule.alpha_bar[timestep, None, None]
    noise = torch.randn(motion.shape, device=power.device, generator=noise_rng)
    noisy = alpha.sqrt() * motion + (1 - alpha).sqrt() * noise
    generation = motion_loss(denoiser(noisy, timestep, condition), motion)
    truth = encode_condition(F.one_hot(labels, 4).float(), subjects, known)
    anchored = motion_loss(denoiser(noisy, timestep, truth), motion) if anchor else generation.new_zeros(())
    return logits, generation, anchored


def gradient_check(encoder, denoiser, schedule, tensors, known, seed):
    e, g = copy.deepcopy(encoder), copy.deepcopy(denoiser).requires_grad_(False)
    device = tensors[0].device
    noise_rng = torch.Generator(device=device).manual_seed(seed + 700)
    choice_rng = torch.Generator(device=device).manual_seed(seed + 701)
    _, generation, _ = denoising_losses(e, g, schedule, *(x[:32] for x in tensors), known, noise_rng, choice_rng, False)
    gradients = torch.autograd.grad(generation, tuple(e.parameters()), allow_unused=True)
    norms = {name: float(value.norm()) if value is not None else 0.
             for (name, _), value in zip(e.named_parameters(), gradients)}
    if not all(np.isfinite(v) for v in norms.values()) or sum(norms.values()) <= 1e-8:
        raise AssertionError("Generation-only gradient did not reach EEG encoder")
    return {"generation_loss": float(generation.detach()), "generation_only_encoder_gradient_norms": norms}


def save_model(path, encoder, denoiser, pairs, mode, seed, epoch):
    temporary = path.with_suffix(".tmp.pt")
    torch.save({"schema": "strong-bandpower-joint-v1", "source_commit": COMMIT,
                "encoder": cpu_state(encoder), "diffusion": cpu_state(denoiser),
                "subjects": encoder.subjects.cpu(), "mode": mode, "seed": seed, "epoch": epoch,
                "motion_mean": torch.from_numpy(pairs["motion_mean"]),
                "motion_scale": torch.from_numpy(pairs["motion_scale"])}, temporary)
    temporary.replace(path)


def warm(encoder, tensors, validation, weights, seed, folder):
    cache = folder / "warm_encoder.pt"
    cache_settings = {"seed": seed, "settings": SETTINGS,
                      "pairs_sha256": digest(OUT / "development/pairs.npz"),
                      "power_sha256": digest(OUT / "development/band_power.npz"),
                      "trainer_sha256": digest(Path(__file__)),
                      "model_sha256": digest(Path(__file__).with_name("strong_joint_model.py"))}
    if cache.exists():
        saved = json.loads((folder / "encoder_warmup.json").read_text(encoding="utf-8"))
        if saved["cache_settings"] != cache_settings or digest(cache) != saved["cache_sha256"]:
            raise ValueError("Warmed encoder cache changed")
        encoder.load_state_dict(torch.load(cache, map_location="cpu", weights_only=True))
        return encoder
    initial, _ = encoder_metrics(encoder, *validation)
    best, state, selected = initial, cpu_state(encoder), 0
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-4, weight_decay=SETTINGS["weight_decay"])
    rng = torch.Generator(device=tensors[0].device).manual_seed(seed + 5)
    history = [{"epoch": 0, "eeg": initial}]
    for epoch in range(1, SETTINGS["warm_epochs"] + 1):
        encoder.train()
        order = torch.randperm(len(tensors[0]), device=tensors[0].device, generator=rng)
        for rows in order.split(SETTINGS["batch_size"]):
            logits = encoder(tensors[0][rows], tensors[1][rows])
            loss = F.cross_entropy(logits, tensors[2][rows], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.)
            optimizer.step()
        metrics, _ = encoder_metrics(encoder, *validation)
        history.append({"epoch": epoch, "eeg": metrics})
        if encoder_ok(metrics, initial) and rank(metrics) > rank(best):
            best, state, selected = metrics, cpu_state(encoder), epoch
    encoder.load_state_dict(state)
    torch.save(state, cache)
    write_json(folder / "encoder_warmup.json", {"selected_epoch": selected, "history": history,
                                               "cache_settings": cache_settings, "cache_sha256": digest(cache)})
    return encoder


def prepare_encoder(seed):
    load_upstream()
    from motion_generation.band_power import load_band_power
    from motion_generation.experiment import load_pairs
    pairs_path, power_path = prepare_development()
    pairs = load_pairs(pairs_path)
    power = load_band_power(power_path, pairs)
    fit, val = pairs["rep"] <= 4, pairs["rep"] == 6
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    encoder = BandPowerEncoder(np.unique(pairs["subject"])).initialize(power, pairs["subject"], pairs["label"], fit).cuda()
    arrays = [torch.as_tensor(x, device="cuda") for x in (power, pairs["subject"], pairs["label"], pairs["y"])]
    train_tensors = tuple(x[fit] for x in arrays)
    validation = tuple(x[val] for x in arrays[:3])
    weights = torch.as_tensor(fit.sum() / (4 * np.bincount(pairs["label"][fit])), dtype=torch.float32, device="cuda")
    folder = OUT / f"pilot/seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    warm(encoder, train_tensors, validation, weights, seed, folder)
    metrics, _ = encoder_metrics(encoder, *validation)
    print("Shared warmed EEG encoder ready:", metrics, flush=True)


def run(seed):
    load_upstream()
    from motion_generation.band_power import load_band_power
    from motion_generation.experiment import load_pairs
    from motion_generation.eeg_classifier import predict
    from motion_generation.metrics import fit_motion_classifier
    from motion_generation.models import MotionDenoiser, MotionDiffusion

    pairs_path, power_path = prepare_development()
    checkpoint = OUT / f"pretrain/retrained-label-seed{seed}/models.pt"
    if not checkpoint.exists() or not checkpoint.with_name("training_complete.json").exists():
        raise FileNotFoundError("Complete gap-safe generator pretraining first")
    policy = json.loads((OUT / "inference/validation_selection.json").read_text(encoding="utf-8"))["selected"]
    folder = OUT / f"pilot/seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    protocol_hash = lock(folder / "protocol.json", {**SETTINGS, "seed": seed, "policy": policy,
        "generator_sha256": digest(checkpoint), "pairs_sha256": digest(pairs_path), "power_sha256": digest(power_path),
        "code_sha256": {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("strong_joint_model.py"))}})
    if (folder / "results.json").exists():
        print("Pilot already complete:", folder)
        return
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    pairs = load_pairs(pairs_path)
    power = load_band_power(power_path, pairs)
    train, val = pairs["rep"] <= 4, pairs["rep"] == 6
    assert not np.isin(pairs["rep"], [5, 7, 8]).any()
    encoder = BandPowerEncoder(np.unique(pairs["subject"])).initialize(power, pairs["subject"], pairs["label"], train).to(device)
    all_power = torch.as_tensor(power, device=device)
    all_subjects = torch.as_tensor(pairs["subject"], dtype=torch.long, device=device)
    all_labels = torch.as_tensor(pairs["label"], dtype=torch.long, device=device)
    all_motion = torch.as_tensor(pairs["y"], device=device)
    validation = all_power[val], all_subjects[val], all_labels[val]
    tensors = all_power[train], all_subjects[train], all_labels[train], all_motion[train]
    upstream = predict(power, pairs["subject"], pairs["label"], train, val)[val]
    _, p = encoder_metrics(encoder, *validation)
    np.testing.assert_allclose(p, upstream, atol=5e-6, rtol=5e-5)
    initialized, _ = encoder_metrics(encoder, *validation)
    encoder = warm(encoder, tensors, validation, torch.as_tensor(1 / np.bincount(pairs["label"][train]) * train.sum() / 4,
                                                                   dtype=torch.float32, device=device), seed, folder)
    encoder_state = cpu_state(encoder)
    weights = torch.as_tensor(1 / np.bincount(pairs["label"][train]) * train.sum() / 4, dtype=torch.float32, device=device)
    pretrained = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("motion_mean", "motion_scale"):
        np.testing.assert_array_equal(pretrained[key].numpy(), pairs[key])
    known = torch.as_tensor(pretrained["subjects"], dtype=torch.long, device=device)
    torch.testing.assert_close(known, encoder.subjects)
    generator_state = pretrained["diffusion"]
    denoiser = MotionDenoiser(4 + len(known)).to(device)
    denoiser.load_state_dict(generator_state)
    schedule = MotionDiffusion().to(device)
    save_model(folder / "initial_model.pt", encoder, denoiser, pairs, "initial", seed, 0)
    scorer = fit_motion_classifier(pairs["y"][train], pairs["label"][train])
    initial_eeg, _ = encoder_metrics(encoder, *validation)
    oracle_p = np.eye(4)[pairs["label"][val]]
    baseline_clips = draw(denoiser, schedule, oracle_p, all_subjects[val], known, draws=4, seed=seed + 100)
    initial_g = motion_metrics(baseline_clips, pairs, val, scorer)
    gradient = gradient_check(encoder, denoiser, schedule, tensors, known, seed)
    write_json(folder / "initial.json", {"sklearn_initialization_matches": True, "initial_linear_eeg": initialized,
               "initial_eeg": initial_eeg, "initial_oracle": initial_g, "gradient_check": gradient})
    print("Initial EEG:", initial_eeg, "generation gradient verified", flush=True)
    results = {"protocol_sha256": protocol_hash, "seed": seed, "initial_eeg": initial_eeg, "modes": {}}
    for mode in ("A", "B", "C"):
        mode_folder = folder / mode
        mode_folder.mkdir(exist_ok=True)
        encoder.load_state_dict(encoder_state)
        denoiser.load_state_dict(generator_state)
        denoiser.requires_grad_(mode == "C")
        optimizer = torch.optim.AdamW([
            {"params": [p for n, p in encoder.named_parameters() if not n.startswith("residual")], "lr": 1e-4},
            {"params": encoder.residual.parameters(), "lr": 3e-4},
            {"params": denoiser.parameters(), "lr": 1e-5 if mode == "C" else 0.},
        ], weight_decay=SETTINGS["weight_decay"])
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, SETTINGS["epochs"] * math.ceil(train.sum() / 64))
        order_rng = torch.Generator(device=device).manual_seed(seed + 10)
        noise_rng = torch.Generator(device=device).manual_seed(seed + 20)
        choice_rng = torch.Generator(device=device).manual_seed(seed + 30)
        best_e, best_g, best_epoch = initial_eeg, initial_g, 0
        selected_e, selected_g = encoder_state, generator_state
        history = [{"epoch": 0, "eeg": initial_eeg, "oracle": initial_g, "selected": True}]
        for epoch in range(1, SETTINGS["epochs"] + 1):
            encoder.train()
            denoiser.train(mode == "C")
            order = torch.randperm(train.sum(), device=device, generator=order_rng)
            losses = []
            for index in order.split(64):
                batch = [x[index] for x in tensors]
                if mode == "A":
                    logits = encoder(batch[0], batch[1])
                    generation = anchor = logits.new_zeros(())
                else:
                    logits, generation, anchor = denoising_losses(encoder, denoiser, schedule, *batch, known,
                                                                 noise_rng, choice_rng, mode == "C")
                classification = F.cross_entropy(logits, batch[2], weight=weights)
                loss = classification + generation + anchor
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite joint objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.)
                if mode == "C":
                    torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.)
                optimizer.step()
                decay.step()
                losses.append([float(v.detach()) for v in (classification, generation, anchor)])
            if epoch % 5 == 0 or epoch == SETTINGS["epochs"]:
                metrics, _ = encoder_metrics(encoder, *validation)
                row = {"epoch": epoch, "eeg": metrics, "mean_losses": np.mean(losses, axis=0).tolist(), "selected": False}
                eligible = encoder_ok(metrics, initial_eeg) and rank(metrics) > rank(best_e)
                if eligible and mode == "C":
                    clips = draw(denoiser, schedule, oracle_p, all_subjects[val], known, draws=4, seed=seed + 100)
                    row["oracle"] = motion_metrics(clips, pairs, val, scorer)
                    eligible = generator_ok(row["oracle"], initial_g)
                if eligible:
                    best_e, best_epoch = metrics, epoch
                    best_g = row.get("oracle", initial_g)
                    selected_e, selected_g = cpu_state(encoder), cpu_state(denoiser)
                    row["selected"] = True
                history.append(row)
                write_json(mode_folder / "training.json", {"history": history})
                print(f"seed {seed} {mode} epoch {epoch}: actions={metrics['actions']:.4f}, four={metrics['conditions']:.4f}, selected={best_epoch}", flush=True)
        last_g_delta = float(sum((denoiser.state_dict()[k].detach().cpu() - generator_state[k]).square().sum() for k in generator_state))
        if (mode != "C" and last_g_delta != 0.) or (mode == "C" and last_g_delta <= 0.):
            raise AssertionError("Unexpected generator parameter updates")
        encoder.load_state_dict(selected_e)
        denoiser.load_state_dict(selected_g)
        save_model(mode_folder / "model.pt", encoder, denoiser, pairs, mode, seed, best_epoch)
        metrics, probability = encoder_metrics(encoder, *validation)
        np.savez_compressed(mode_folder / "encoder_predictions.npz", probability=probability,
                            label=pairs["label"][val], subject=pairs["subject"][val], rep=pairs["rep"][val])
        generated = draw(denoiser, schedule, probability, all_subjects[val], known, draws=10, seed=seed + 200, policy=policy)
        oracle = draw(denoiser, schedule, oracle_p, all_subjects[val], known, draws=10, seed=seed + 200)
        shuffled = probability.copy()
        rng = np.random.default_rng(seed + 300)
        for s in np.unique(pairs["subject"]):
            own = np.flatnonzero(pairs["subject"][val] == s)
            shuffled[own] = shuffled[rng.permutation(own)]
        shuffled_clips = draw(denoiser, schedule, shuffled, all_subjects[val], known, draws=10, seed=seed + 200, policy=policy)
        null_clips = draw(denoiser, schedule, probability, all_subjects[val], known, draws=10, seed=seed + 200, policy=policy, guidance=0.)
        np.savez_compressed(mode_folder / "motion_predictions.npz", eeg=generated, oracle=oracle,
                            label=pairs["label"][val], subject=pairs["subject"][val], rep=pairs["rep"][val])
        entry = {"selected_epoch": best_epoch, "eeg": metrics, "generation": motion_metrics(generated, pairs, val, scorer),
                 "oracle": motion_metrics(oracle, pairs, val, scorer),
                 "shuffled": motion_metrics(shuffled_clips, pairs, val, scorer),
                 "subject_only": motion_metrics(null_clips, pairs, val, scorer),
                 "generator_last_squared_parameter_change": last_g_delta,
                 "selection_oracle": best_g}
        write_json(mode_folder / "results.json", entry)
        results["modes"][mode] = entry
    baseline = results["modes"]["A"]["eeg"]
    expand = []
    for mode in ("B", "C"):
        metrics = results["modes"][mode]["eeg"]
        if (metrics["actions"] >= baseline["actions"] + .02
                and all(metrics[k] >= baseline[k] - .01 for k in ("conditions", "rest_vs_movement"))
                and generator_ok(results["modes"][mode]["selection_oracle"], initial_g)):
            expand.append(mode)
    results["expand_modes"] = expand
    write_json(folder / "results.json", results)
    print("Pilot complete; eligible expansion modes:", expand, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prepare-encoder", action="store_true", help="prepare the shared EEG initialization while G trains")
    args = parser.parse_args()
    if args.prepare_encoder:
        prepare_encoder(args.seed)
    else:
        run(args.seed)

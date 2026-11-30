"""Fixed-gate action learning with enumerated diffusion energies and bounded joint adaptation."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reproduce_team_final import COMMIT, ROOT, digest
from strong_joint_common import OUT as PREVIOUS, load_upstream, lock, prepare_development, write_json
from strong_joint_model import BandPowerEncoder, cpu_state
from strong_joint_experiment import draw, generator_ok, motion_metrics
from marginal_joint_model import (ActionConditionAdapter, candidate_costs, decisions, folded_generator_state,
                                  merge_gradients, mixture_energy, per_clip_loss)

OUT = ROOT / "runs/motion-joint-marginal"
BASE = PREVIOUS / "pilot/seed-0/A/model.pt"
CONFIG = {
    "split": "train reps 1–4, gap 5 excluded, val 6, no test rows",
    "initialization": "all downstream seeds share previous A encoder and gap-safe pretrained G; these are fine-tuning seeds",
    "gate": "frozen previous A four-way rest/movement decision, no true labels used",
    "modes": ["H0", "H1", "H2", "H3"], "epochs": 30, "batch_size": 64, "check_every": 5,
    "head_lr": 1e-4, "residual_lr": 3e-4, "weight_decay": 1e-3, "adapter_lr": 3e-5,
    "auxiliary_norm_cap": .25, "adapter_embedding_fraction": .02, "true_label_anchor": 5., "reference_retention": 10.,
    "noise_bins": [[1,250],[251,500],[501,750],[751,1000]], "calibration_draws": 2,
    "calibration_windows_per_subject_class": 8, "calibration": "training rows only; highest motion-class accuracy, then highest noise bin; temperature median cost std",
    "selection": "validation pure-three-action accuracy, then four-class accuracy, then action CE; four-class guard -1 pp; frozen gate exact",
    "generator_guard": "same physical/diversity gates and <=1 pp oracle consistency decline",
    "sampling": "argmax, 50 DDIM steps; 4 draws for selection, 10 for final validation",
    "expand": "H1/H2/H3 >=2 pp action gain over H0, four-class no worse by >1 pp, G retained",
    "mixture": "exact categorical sum over three heuristic denoising energies; not exact diffusion likelihood",
    "projection": "asymmetric auxiliary projection inspired by PCGrad, capped relative to CE; no validation guarantee",
}


def make_encoder(saved, device):
    model = BandPowerEncoder(saved["subjects"]).to(device)
    model.load_state_dict(saved["encoder"])
    return model


@torch.no_grad()
def evaluate_encoder(encoder, power, subjects, labels, gate):
    encoder.eval()
    logits = encoder(power, subjects)[:, 1:]
    action = logits.softmax(1)
    prediction, probability = decisions(action, gate)
    y, pred, act = labels.cpu().numpy(), prediction.cpu().numpy(), action.argmax(1).cpu().numpy() + 1
    balanced = lambda truth, guess, classes: float(np.mean([(truth[truth == c] == guess[truth == c]).mean() for c in classes]))
    metrics = {"actions": balanced(y, act, (1,2,3)), "conditions": balanced(y, pred, range(4)),
        "rest_vs_movement": balanced(y != 0, pred != 0, (False,True)),
        "cross_entropy": float(F.cross_entropy(logits[labels != 0], labels[labels != 0] - 1))}
    return metrics, probability.cpu().numpy(), action.cpu().numpy()


@torch.no_grad()
def calibrate(reference, schedule, motion, subjects, labels, known):
    rng = np.random.default_rng(900)
    selected = []
    for subject in np.unique(subjects.cpu()):
        for label in (1,2,3):
            rows = np.flatnonzero(((subjects == int(subject)) & (labels == label)).cpu().numpy())
            selected.extend(rng.choice(rows, min(8, len(rows)), replace=False).tolist())
    selected = torch.tensor(selected, device=motion.device)
    rows = []
    for low, high in CONFIG["noise_bins"]:
        noise_rng = torch.Generator(device=motion.device).manual_seed(901)
        costs = []
        for _ in range(2):
            parts = []
            for index in selected.split(64):
                value, _, _ = candidate_costs(reference, schedule, motion[index], subjects[index], known, noise_rng, low, high)
                parts.append(value.cpu())
            costs.append(torch.cat(parts).numpy())
        costs = np.mean(costs, axis=0)
        truth = labels[selected].cpu().numpy()
        predicted = costs.argmin(1) + 1
        accuracy = float(np.mean([(predicted[truth == c] == c).mean() for c in (1,2,3)]))
        rows.append({"low": low, "high": high, "motion_teacher_accuracy": accuracy,
                     "temperature": max(float(np.median(costs.std(axis=1))), 1e-4)})
    chosen = max(rows, key=lambda r: (r["motion_teacher_accuracy"], r["low"]))
    return {"training_windows": len(selected), "bins": rows, "selected": chosen}


def checkpoint(path, encoder, gate_encoder, generator, seed, mode, epoch, pairs):
    saved = {"schema": "strong-hierarchical-marginal-v1", "source_commit": COMMIT,
        "encoder": cpu_state(encoder), "gate_encoder": cpu_state(gate_encoder),
        "diffusion": folded_generator_state(generator), "subjects": encoder.subjects.cpu(),
        "seed": seed, "mode": mode, "epoch": epoch,
        "motion_mean": torch.from_numpy(pairs["motion_mean"]), "motion_scale": torch.from_numpy(pairs["motion_scale"])}
    temporary = path.with_suffix(".tmp.pt")
    torch.save(saved, temporary)
    for attempt in range(30):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(.1)


def run(seed):
    load_upstream()
    from motion_generation.band_power import load_band_power
    from motion_generation.experiment import load_pairs
    from motion_generation.models import MotionDenoiser, MotionDiffusion
    from motion_generation.metrics import fit_motion_classifier
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    pairs_path, power_path = prepare_development()
    folder = OUT / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    protocol_hash = lock(folder / "protocol.json", {**CONFIG, "seed": seed, "base_sha256": digest(BASE),
        "pairs_sha256": digest(pairs_path), "power_sha256": digest(power_path),
        "code_sha256": {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("marginal_joint_model.py"))}})
    if (folder / "results.json").exists():
        print("Already complete", folder)
        return
    pairs = load_pairs(pairs_path)
    power = load_band_power(power_path, pairs)
    assert not np.isin(pairs["rep"], [5,7,8]).any()
    device = torch.device("cuda")
    saved = torch.load(BASE, map_location="cpu", weights_only=True)
    for key in ("motion_mean", "motion_scale"):
        np.testing.assert_array_equal(saved[key].numpy(), pairs[key])
    known = saved["subjects"].to(device)
    gate_encoder = make_encoder(saved, device).requires_grad_(False).eval()
    reference = MotionDenoiser(4 + len(known)).to(device).eval()
    reference.load_state_dict(saved["diffusion"])
    reference.requires_grad_(False)
    schedule = MotionDiffusion().to(device)
    all_power = torch.as_tensor(power, device=device)
    subjects = torch.as_tensor(pairs["subject"], dtype=torch.long, device=device)
    labels = torch.as_tensor(pairs["label"], dtype=torch.long, device=device)
    motion = torch.as_tensor(pairs["y"], device=device)
    fit, val = pairs["rep"] <= 4, pairs["rep"] == 6
    moving = fit & (pairs["label"] != 0)
    with torch.no_grad():
        frozen_gate = gate_encoder(all_power, subjects).argmax(1) != 0
    validation = all_power[val], subjects[val], labels[val], frozen_gate[val]
    starting_encoder = make_encoder(saved, device)
    initial_eeg, _, _ = evaluate_encoder(starting_encoder, *validation)
    calibration_path = OUT / "calibration.json"
    if calibration_path.exists():
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    else:
        calibration = calibrate(reference, schedule, motion[fit], subjects[fit], labels[fit], known)
        write_json(calibration_path, calibration)
    low, high, temperature = (calibration["selected"][k] for k in ("low", "high", "temperature"))
    print("Training-only calibration:", calibration["selected"], flush=True)
    scorer = fit_motion_classifier(pairs["y"][fit], pairs["label"][fit])
    truth_probability = np.eye(4)[pairs["label"][val]]
    oracle_clips = draw(reference, schedule, truth_probability, subjects[val], known, draws=4, seed=100)
    initial_oracle = motion_metrics(oracle_clips, pairs, val, scorer)
    write_json(folder / "initial.json", {"eeg": initial_eeg, "oracle": initial_oracle, "calibration": calibration,
        "frozen_gate_sha256": digest(BASE)})
    results = {"protocol_sha256": protocol_hash, "seed": seed, "initial_eeg": initial_eeg, "modes": {}}
    train_index = torch.as_tensor(np.flatnonzero(moving), device=device)
    weights = torch.as_tensor(moving.sum() / (3 * np.bincount(pairs["label"][moving], minlength=4)[1:]), dtype=torch.float32, device=device)
    for mode in CONFIG["modes"]:
        destination = folder / mode
        destination.mkdir(exist_ok=True)
        encoder = make_encoder(saved, device)
        encoder.move_weight.requires_grad_(False)
        encoder.move_bias.requires_grad_(False)
        parameters = [p for p in encoder.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW([
            {"params": [p for n,p in encoder.named_parameters() if p.requires_grad and not n.startswith("residual")], "lr": 1e-4},
            {"params": encoder.residual.parameters(), "lr": 3e-4}], weight_decay=1e-3)
        generator = copy.deepcopy(reference)
        adapter = None
        if mode == "H3":
            adapter = ActionConditionAdapter(generator.condition, generator.null_condition[:4])
            generator.condition = adapter
            optimizer_g = torch.optim.AdamW([adapter.offset], lr=3e-5, weight_decay=0.)
        total_steps = CONFIG["epochs"] * math.ceil(len(train_index) / 64)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)
        if adapter is not None:
            decay_g = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_g, total_steps)
        order_rng = torch.Generator(device=device).manual_seed(seed + 1000)
        noise_rng = torch.Generator(device=device).manual_seed(seed + 2000)
        best, best_epoch = initial_eeg, 0
        best_e, best_g = cpu_state(encoder), folded_generator_state(generator)
        history = [{"epoch": 0, "eeg": initial_eeg, "selected": True}]
        for epoch in range(1, CONFIG["epochs"] + 1):
            encoder.train()
            generator.eval()
            order = train_index[torch.randperm(len(train_index), device=device, generator=order_rng)]
            stats = []
            for index in order.split(64):
                logits = encoder(all_power[index], subjects[index])[:, 1:]
                classification = F.cross_entropy(logits, labels[index] - 1, weight=weights)
                ce_grad = torch.autograd.grad(classification, parameters, retain_graph=mode != "H0", allow_unused=True)
                ce_grad = [g if g is not None else torch.zeros_like(p) for g,p in zip(ce_grad, parameters)]
                diagnostic = {"conflict": 0., "auxiliary_scale": 0.}
                mixture = classification.new_zeros(())
                if mode != "H0":
                    with torch.set_grad_enabled(adapter is not None):
                        costs, prediction, inputs = candidate_costs(generator, schedule, motion[index], subjects[index], known, noise_rng, low, high)
                    mixture = mixture_energy(logits, costs, temperature)
                    aux_grad = torch.autograd.grad(mixture, parameters, retain_graph=adapter is not None, allow_unused=True)
                    aux_grad = [g if g is not None else torch.zeros_like(p) for g,p in zip(aux_grad, parameters)]
                    merged, diagnostic = merge_gradients(ce_grad, aux_grad, project=mode in ("H2","H3"))
                    if adapter is not None:
                        noisy, timestep, condition = inputs
                        with torch.no_grad():
                            baseline = reference(noisy.repeat_interleave(3,0), timestep.repeat_interleave(3), condition)
                        retention = per_clip_loss(prediction, baseline).mean()
                        anchor = costs.gather(1, (labels[index] - 1)[:,None]).mean()
                        objective_g = temperature * mixture + 5 * anchor + 10 * retention
                        g_grad, = torch.autograd.grad(objective_g, (adapter.offset,))
                else:
                    merged = ce_grad
                optimizer.zero_grad(set_to_none=True)
                for p,g in zip(parameters, merged):
                    if not bool(torch.isfinite(g).all()):
                        raise FloatingPointError("Non-finite encoder gradient")
                    p.grad = g.detach()
                torch.nn.utils.clip_grad_norm_(parameters, 1.)
                optimizer.step()
                decay.step()
                if adapter is not None:
                    optimizer_g.zero_grad(set_to_none=True)
                    adapter.offset.grad = g_grad.detach()
                    torch.nn.utils.clip_grad_norm_([adapter.offset], 1.)
                    optimizer_g.step()
                    decay_g.step()
                    adapter.constrain()
                stats.append([float(classification.detach()), float(mixture.detach()), diagnostic["conflict"], diagnostic["auxiliary_scale"]])
            if epoch % 5 == 0:
                metrics, _, _ = evaluate_encoder(encoder, *validation)
                assert metrics["rest_vs_movement"] == initial_eeg["rest_vs_movement"]
                row = {"epoch": epoch, "eeg": metrics, "loss_ce_mix_conflict_scale": np.mean(stats,axis=0).tolist(), "selected": False}
                key = lambda m:(m["actions"],m["conditions"],-m["cross_entropy"])
                eligible = metrics["conditions"] >= initial_eeg["conditions"] - .01 and key(metrics) > key(best)
                if eligible and adapter is not None:
                    oracle = draw(generator, schedule, truth_probability, subjects[val], known, draws=4, seed=100)
                    row["oracle"] = motion_metrics(oracle, pairs, val, scorer)
                    eligible = generator_ok(row["oracle"], initial_oracle)
                if eligible:
                    best, best_epoch = metrics, epoch
                    best_e, best_g = cpu_state(encoder), folded_generator_state(generator)
                    row["selected"] = True
                history.append(row)
                write_json(destination / "training.json", {"history": history})
                print(f"seed {seed} {mode} epoch {epoch}: actions={metrics['actions']:.4f}, four={metrics['conditions']:.4f}, selected={best_epoch}", flush=True)
        trained_adapter_norm = float(adapter.effective().detach().norm()) if adapter is not None else 0.
        encoder.load_state_dict(best_e)
        selected_generator = copy.deepcopy(reference)
        selected_generator.load_state_dict(best_g)
        checkpoint(destination / "model.pt", encoder, gate_encoder, selected_generator, seed, mode, best_epoch, pairs)
        metrics, probability, action_probability = evaluate_encoder(encoder, *validation)
        np.savez_compressed(destination / "encoder_predictions.npz", probability=probability,
            action_probability=action_probability, gate=frozen_gate[val].cpu().numpy(), label=pairs["label"][val], subject=pairs["subject"][val])
        actual = draw(selected_generator, schedule, probability, subjects[val], known, draws=10, seed=seed+3000)
        oracle = draw(selected_generator, schedule, truth_probability, subjects[val], known, draws=10, seed=seed+3000)
        shuffled = probability.copy()
        rng = np.random.default_rng(seed + 4000)
        for s in np.unique(pairs["subject"]):
            own = np.flatnonzero(pairs["subject"][val] == s)
            shuffled[own] = shuffled[rng.permutation(own)]
        shuffled_clips = draw(selected_generator, schedule, shuffled, subjects[val], known, draws=10, seed=seed+3000)
        null_clips = draw(selected_generator, schedule, probability, subjects[val], known, draws=10, seed=seed+3000, guidance=0.)
        np.savez_compressed(destination / "motion_predictions.npz", eeg=actual, oracle=oracle, label=pairs["label"][val], subject=pairs["subject"][val])
        result = {"selected_epoch": best_epoch, "eeg": metrics, "generation": motion_metrics(actual,pairs,val,scorer),
            "oracle": motion_metrics(oracle,pairs,val,scorer), "shuffled": motion_metrics(shuffled_clips,pairs,val,scorer),
            "subject_only": motion_metrics(null_clips,pairs,val,scorer), "trained_adapter_norm": trained_adapter_norm}
        write_json(destination / "results.json", result)
        results["modes"][mode] = result
    baseline = results["modes"]["H0"]["eeg"]
    results["expand_modes"] = [mode for mode in ("H1","H2","H3")
        if results["modes"][mode]["eeg"]["actions"] >= baseline["actions"]+.02
        and results["modes"][mode]["eeg"]["conditions"] >= baseline["conditions"]-.01]
    write_json(folder / "results.json", results)
    print("Complete. Expansion modes:", results["expand_modes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.seed)

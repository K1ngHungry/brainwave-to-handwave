"""Controlled one-second MIRepNet transfer pilot; no historical test access."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from foundation_mirepnet import (OUT, ROOT, MODES, SubjectClassifier, action_score,
    configure_training, gate_probabilities, new_backbone, prepare_data, verify_pretrained)
from reproduce_team_final import digest
from strong_joint_common import lock, write_json
from strong_joint_model import BandPowerEncoder


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


@torch.no_grad()
def features(backbone, x, batch=128):
    backbone.eval()
    return torch.cat([backbone(chunk, return_features=True)["features"] for chunk in x.split(batch)]).cpu().numpy()


@torch.no_grad()
def probability(model, x, subject, batch=128):
    model.eval()
    return torch.cat([model(a, b).softmax(1) for a, b in zip(x.split(batch), subject.split(batch))]).cpu().numpy()


def metrics(prob, label, gate):
    movement = label > 0
    four = gate_probabilities(prob, gate)
    prediction = four.argmax(1)
    return {"actions": action_score(prob[movement], label[movement]),
            "conditions": float(np.mean([(prediction[label == c] == c).mean() for c in range(4)])),
            "rest_vs_movement": float(np.mean([(gate[label == 0] == 0).mean(), (gate[label > 0] == 1).mean()])),
            "action_cross_entropy": float(-np.log(np.maximum(prob[movement, label[movement] - 1], 1e-12)).mean())}


def frozen_gate(data, device):
    base = ROOT / "runs/motion-joint-marginal/recommended_model.pt"
    saved = torch.load(base, map_location="cpu", weights_only=True)
    model = BandPowerEncoder(saved["subjects"].numpy()).to(device).eval()
    model.load_state_dict(saved["gate_encoder"], strict=True)
    with np.load(ROOT / "runs/motion-joint-strong/development/band_power.npz") as archive:
        np.testing.assert_array_equal(archive["subject"], data["subject"])
        np.testing.assert_array_equal(archive["start_s"], data["start_s"])
        power = torch.tensor(archive["log_power"], device=device)
    with torch.no_grad():
        gate = model(power, torch.tensor(data["subject"], device=device)).argmax(1).cpu().numpy() != 0
    return gate, saved, digest(base)


def train(seed, epochs=30, only=None):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this controlled pilot")
    device = torch.device("cuda")
    data_path = prepare_data()
    provenance = verify_pretrained()
    with np.load(data_path) as archive:
        data = {key: archive[key] for key in archive.files}
    fit = (data["rep"] <= 4) & (data["label"] > 0)
    val = data["rep"] == 6
    assert not np.isin(data["rep"], [5, 7, 8]).any()
    gate, base, gate_hash = frozen_gate(data, device)
    settings = {"seeds": [0, 1, 2], "epochs": epochs, "batch_size": 64,
        "methods": list(MODES), "train_reps": [1, 2, 3, 4], "excluded_gap": 5, "validation_rep": 6,
        "test_reps_never_loaded": [7, 8], "waveforms_sha256": digest(data_path), "pretrained": provenance,
        "gate_checkpoint_sha256": gate_hash, "upstream_commit": subprocess.check_output(
            ["git", "-C", str(OUT / "upstream"), "rev-parse", "HEAD"], text=True).strip(),
        "classification": "per-participant three-action linear head; reset original class semantics",
        "probe": {"C": .03, "scaling": "training-only per-participant feature standardization"},
        "partial": {"blocks": "last two Transformer blocks", "backbone_lr": 1e-5, "head_lr": 3e-4},
        "full": {"backbone_lr": 1e-4, "head_lr": 3e-4},
        "optimizer": "AdamW", "weight_decay": .001, "gradient_clip": 1.,
        "backbone_mode": "eval throughout; frozen BN statistics; gradients enabled in selected parameters",
        "selection": "max validation three-action balanced accuracy; tie lower CE; epoch zero eligible",
        "unchanged_generator": True, "data_context": "1 second; pretrained source used 4 seconds",
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "braindecode", "mne", "numpy", "scikit-learn")},
        "gpu": torch.cuda.get_device_name(0),
        "source_sha256": {name: digest(ROOT / "tools" / name) for name in ("foundation_mirepnet.py", "finetune_mirepnet.py")}}
    lock(OUT / "protocol.json", settings)
    x = torch.tensor(data["x"], device=device)
    subject = torch.tensor(data["subject"], device=device)
    label = torch.tensor(data["label"] - 1, device=device)
    train_rows = torch.tensor(np.flatnonzero(fit), device=device)
    xv, sv, lv, gv = x[val], subject[val], data["label"][val], gate[val]
    folder = OUT / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    for pretrained in (False, True):
        prefix = "pretrained" if pretrained else "random"
        modes = [name for name in MODES if name.startswith(prefix) and (only is None or name in only)]
        if not modes:
            continue
        backbone = new_backbone(pretrained, seed).to(device).eval()
        initial_features = features(backbone, x)
        model = SubjectClassifier(backbone, data["subjects"]).to(device)
        model.fit_probe(initial_features, data["subject"], data["label"], fit)
        initial = cpu_state(model)
        for mode in modes:
            output = folder / mode
            output.mkdir(exist_ok=True)
            if (output / "result.json").exists():
                print("Already complete", seed, mode, flush=True)
                continue
            started = time.perf_counter()
            model.load_state_dict(initial, strict=True)
            names = configure_training(model, mode)
            initial_probability = probability(model, xv, sv)
            best_probability = initial_probability
            best_metrics = metrics(initial_probability, lv, gv)
            initial_metrics = dict(best_metrics)
            best_state, best_epoch = cpu_state(model), 0
            history = [{"epoch": 0, **best_metrics}]
            print(f"seed={seed} {mode} epoch=0 actions={best_metrics['actions']:.4f}", flush=True)
            if not mode.endswith("probe"):
                backbone_lr = 1e-5 if mode.endswith("partial") else 1e-4
                trainable_backbone = [p for p in model.backbone.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW([
                    {"params": [model.weight, model.bias], "lr": 3e-4},
                    {"params": trainable_backbone, "lr": backbone_lr}], weight_decay=.001)
                rng = torch.Generator(device=device).manual_seed(1000 + seed)
                weights = torch.bincount(label[train_rows], minlength=3).float().reciprocal()
                weights /= weights.mean()
                for epoch in range(1, epochs + 1):
                    model.eval()
                    order = train_rows[torch.randperm(len(train_rows), device=device, generator=rng)]
                    losses = []
                    for rows in order.split(64):
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(x[rows], subject[rows])
                        loss = F.cross_entropy(logits, label[rows], weight=weights)
                        if not torch.isfinite(loss):
                            raise ValueError("Non-finite training loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                        optimizer.step()
                        losses.append(float(loss.detach()))
                    p = probability(model, xv, sv)
                    result = metrics(p, lv, gv)
                    record = {"epoch": epoch, "train_ce": float(np.mean(losses)), **result}
                    history.append(record)
                    if (result["actions"], -result["action_cross_entropy"]) > (best_metrics["actions"], -best_metrics["action_cross_entropy"]):
                        best_state, best_probability = cpu_state(model), p
                        best_metrics, best_epoch = result, epoch
                    if epoch % 5 == 0:
                        print(f"seed={seed} {mode} epoch={epoch} train_ce={np.mean(losses):.4f} val_actions={result['actions']:.4f} best={best_metrics['actions']:.4f}", flush=True)
            final_state = cpu_state(model)
            frozen = [name for name, _ in model.named_parameters() if name not in names]
            frozen += [name for name, _ in model.named_buffers()]
            assert all(torch.equal(final_state[name], initial[name]) for name in frozen)
            trained_delta = sum(float((final_state[name].double() - initial[name].double()).square().sum()) for name in names) ** .5
            selected_delta = sum(float((best_state[name].double() - initial[name].double()).square().sum()) for name in names) ** .5
            np.savez_compressed(output / "predictions.npz", action_probability=best_probability,
                initial_probability=initial_probability, probability=gate_probabilities(best_probability, gv),
                label=lv, subject=data["subject"][val], rep=data["rep"][val], start_s=data["start_s"][val],
                gate=gv, row=np.flatnonzero(val))
            checkpoint = {"schema": "mirepnet-motion-action-v1", "state": best_state,
                "subjects": torch.tensor(data["subjects"]), "seed": seed, "mode": mode,
                "epoch": best_epoch, "pretrained": pretrained, "waveform_protocol": settings["waveforms_sha256"],
                "gate_encoder": base["gate_encoder"], "preprocessing": {
                    name: torch.tensor(data[name]) for name in ("alignment", "channel_mapping", "good_masks")}}
            torch.save(checkpoint, output / "model.pt")
            write_json(output / "history.json", history)
            write_json(output / "result.json", {"seed": seed, "mode": mode, "selected_epoch": best_epoch,
                "metrics": best_metrics, "initial_metrics": initial_metrics, "elapsed_seconds": time.perf_counter() - started,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "trainable_names": names, "frozen_parameters_and_buffers_unchanged": True,
                "trained_parameter_delta": trained_delta, "selected_parameter_delta": selected_delta,
                "checkpoint_sha256": digest(output / "model.pt")})
            print(f"DONE seed={seed} {mode} selected={best_epoch} actions={best_metrics['actions']:.4f}", flush=True)
    print("SEED COMPLETE", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--modes", nargs="+", choices=MODES)
    args = parser.parse_args()
    train(args.seed, args.epochs, args.modes)

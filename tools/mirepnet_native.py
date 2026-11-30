"""Native four-second input check with matched scratch and spectral controls.

This is a separate, exploratory follow-up to the locked one-second pilot.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time

import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F

from foundation_mirepnet import (OUT as FIRST, ROOT, SubjectClassifier, action_score,
    channel_matrix, fit_alignment, gate_probabilities, new_backbone, verify_pretrained)
from finetune_mirepnet import cpu_state, features, frozen_gate, metrics, probability
from reproduce_team_final import digest
from strong_joint_common import lock, write_json

OUT = ROOT / "runs/foundation-mirepnet-native"
MODES = ("random_probe", "pretrained_probe", "random_full", "pretrained_full")
BANDS = ((1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45))


def context_start(start, onset):
    """Keep four seconds inside the same six-second cued block."""
    return np.clip(start - 1.5, onset, onset + 2.)


def prepare():
    import mne
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "waveforms.npz"
    if path.exists():
        saved = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
        assert saved["sha256"] == digest(path)
        return path
    with np.load(FIRST / "data/waveforms.npz") as archive:
        data = {key: archive[key] for key in ("label", "subject", "rep", "start_s", "subjects")}
    assert not np.isin(data["rep"], [5, 7, 8]).any()
    spec = importlib.util.spec_from_file_location("native_channel_template", FIRST / "upstream/utils/channel_list.py")
    template = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(template)
    from braindecode.models.mirepnet import MIREPNET_CHANNEL_ORDER
    x = np.empty((len(data["label"]), 45, 1000), dtype=np.float32)
    power = np.empty((len(x), 6, 32), dtype=np.float32)
    context, cue = np.empty(len(x)), np.empty(len(x))
    alignments, mappings, masks = [], [], []
    records = {}
    for subject in data["subjects"]:
        raw = mne.io.read_raw_fif(ROOT / f"data/processed/clean/Subj_{subject:02d}_clean_raw.fif", preload=True, verbose="ERROR")
        good = np.array([name not in raw.info["bads"] for name in raw.ch_names])
        names = [name for name, keep in zip(raw.ch_names, good) if keep]
        rows = np.flatnonzero(data["subject"] == subject)
        allowed = np.isin(raw.annotations.description, ["REST_oc", "REST_wp", "REST_ft", "OPEN_CLOSE_HAND", "WRIST_ROTATION", "FINGER_GRIP"])
        onsets = raw.annotations.onset[allowed]
        selected_onsets = onsets[np.searchsorted(onsets, data["start_s"][rows], side="right") - 1]
        # The paired one-second builder rounds cue onsets to the 256 Hz grid.
        cue[rows] = np.rint((selected_onsets - raw.first_time) * 256) / 256 + raw.first_time
        context[rows] = context_start(data["start_s"][rows], cue[rows])
        assert np.all(context[rows] + 4 <= cue[rows] + 6.001)
        assert np.all(context[rows] <= data["start_s"][rows])
        assert np.all(context[rows] + 4 >= data["start_s"][rows] + 1 - 1e-6)
        starts = np.rint((context[rows] - raw.first_time) * 256).astype(int)
        continuous = raw.get_data() * 1e6
        continuous[~good] = 0
        # Controls have the same four-second context, without pretrained features.
        for i, band in enumerate(BANDS):
            filtered = sosfiltfilt(butter(4, band, btype="bandpass", fs=256, output="sos"), continuous, axis=-1)
            power[rows, i] = np.stack([np.log(np.var(filtered[:, start:start + 1024], axis=1) + 1e-12) for start in starts])
        filtered = sosfiltfilt(butter(4, (8, 30), btype="bandpass", fs=256, output="sos"), continuous[good], axis=-1)
        clips = np.stack([filtered[:, start:start + 1024] for start in starts])
        clips = resample_poly(clips, 125, 128, axis=-1)
        clips -= clips.mean(axis=-1, keepdims=True)
        fit = (data["rep"][rows] <= 4) & (data["label"][rows] > 0)
        alignment = fit_alignment(clips[fit])
        mapping = channel_matrix(names, MIREPNET_CHANNEL_ORDER, template.channel_positions)
        x[rows] = np.einsum("oc,nct->not", mapping @ alignment, clips)
        a, w = np.zeros((32, 32)), np.zeros((45, 32))
        a[np.ix_(good, good)], w[:, good] = alignment, mapping
        alignments.append(a)
        mappings.append(w)
        masks.append(good)
        records[str(subject)] = {"good_channels": int(good.sum()), "training_moving_windows": int(fit.sum()),
            "training_moving_cued_blocks": len(np.unique(cue[rows][fit])),
            "validation_cued_blocks": len(np.unique(cue[rows][data["rep"][rows] == 6]))}
        print("Native context prepared", subject, flush=True)
    assert np.isfinite(x).all() and np.isfinite(power).all()
    np.savez_compressed(path, x=x, log_power=power, context_start=context, cue_start=cue,
        alignment=alignments, channel_mapping=mappings, good_masks=masks, **data)
    write_json(OUT / "data_manifest.json", {"sha256": digest(path), "subjects": records,
        "context": "four seconds centered around target 1-second clip, clipped inside its own six-second cued block",
        "no_cross_label_context": True, "fit_statistics": "moving train repetitions 1–4 only"})
    return path


def spectral_controls(data, val):
    out = {}
    fit = (data["rep"] <= 4) & (data["label"] > 0)
    for name, dimensions in (("low_frequency_power", 64), ("all_band_power", 192)):
        x = data["log_power"].reshape(len(data["label"]), -1)[:, :dimensions]
        p = np.empty((val.sum(), 3))
        for subject in data["subjects"]:
            selected = fit & (data["subject"] == subject)
            mean, std = x[selected].mean(0), x[selected].std(0)
            std = np.where(std > 1e-8, std, 1.)
            model = LogisticRegression(C=.03, class_weight="balanced", max_iter=3000).fit((x[selected] - mean) / std, data["label"][selected])
            rows = data["subject"][val] == subject
            p[rows] = model.predict_proba((x[val][rows] - mean) / std)
        out[name] = {"actions": action_score(p[data["label"][val] > 0], data["label"][val][data["label"][val] > 0])}
        np.savez_compressed(OUT / f"{name}.npz", action_probability=p, label=data["label"][val], subject=data["subject"][val])
    write_json(OUT / "spectral_controls.json", out)
    return out


def train(seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    path = prepare()
    with np.load(path) as archive:
        data = {key: archive[key] for key in archive.files}
    device = torch.device("cuda")
    val = data["rep"] == 6
    fit = (data["rep"] <= 4) & (data["label"] > 0)
    gate, base, gate_sha = frozen_gate(data, device)
    protocol = {"followup": "exploratory native-duration check after seed-0 one-second pilot showed weak transfer",
        "seeds": [0, 1, 2], "epochs": 15, "modes": list(MODES), "data_sha256": digest(path),
        "pretrained": verify_pretrained(), "gate_sha256": gate_sha, "input_seconds": 4, "sfreq": 250,
        "train_reps": [1, 2, 3, 4], "gap": 5, "validation_rep": 6, "test_reps_excluded": [7, 8],
        "optimizer": "AdamW", "batch_size": 32, "head_lr": 3e-4, "backbone_lr": 1e-4,
        "weight_decay": .001, "gradient_clip": 1., "train_mode": "native dropout and BN updates on training only",
        "epoch_selection": "validation three-action balanced accuracy, CE tie-break; epoch 0 eligible",
        "probe": "same train-only per-participant standardization and C=.03 as one-second pilot",
        "source_sha256": digest(__file__)}
    lock(OUT / "protocol.json", protocol)
    spectral_controls(data, val)
    x = torch.tensor(data["x"], device=device)
    subjects = torch.tensor(data["subject"], device=device)
    labels = torch.tensor(data["label"] - 1, device=device)
    train_rows = torch.tensor(np.flatnonzero(fit), device=device)
    xv, sv, lv, gv = x[val], subjects[val], data["label"][val], gate[val]
    for pretrained in (False, True):
        prefix = "pretrained" if pretrained else "random"
        model = SubjectClassifier(new_backbone(pretrained, seed), data["subjects"]).to(device)
        model.fit_probe(features(model.backbone, x, 64), data["subject"], data["label"], fit)
        initial = cpu_state(model)
        for adaptation in ("probe", "full"):
            mode = prefix + "_" + adaptation
            folder = OUT / f"seed-{seed}/{mode}"
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "result.json").exists():
                continue
            started = time.perf_counter()
            model.load_state_dict(initial, strict=True)
            model.requires_grad_(True)
            p = probability(model, xv, sv, 64)
            best = metrics(p, lv, gv)
            best_state, best_p, best_epoch = cpu_state(model), p, 0
            history = [{"epoch": 0, **best}]
            if adaptation == "full":
                optimizer = torch.optim.AdamW([
                    {"params": [model.weight, model.bias], "lr": 3e-4},
                    {"params": model.backbone.parameters(), "lr": 1e-4}], weight_decay=.001)
                rng = torch.Generator(device=device).manual_seed(2000 + seed)
                torch.manual_seed(3000 + seed)
                torch.cuda.manual_seed_all(3000 + seed)
                for epoch in range(1, 16):
                    model.train()
                    order = train_rows[torch.randperm(len(train_rows), device=device, generator=rng)]
                    losses = []
                    for rows in order.split(32):
                        optimizer.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(model(x[rows], subjects[rows]), labels[rows])
                        assert torch.isfinite(loss)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                        losses.append(float(loss.detach()))
                    p = probability(model, xv, sv, 64)
                    result = metrics(p, lv, gv)
                    history.append({"epoch": epoch, "train_ce": float(np.mean(losses)), **result})
                    if (result["actions"], -result["action_cross_entropy"]) > (best["actions"], -best["action_cross_entropy"]):
                        best, best_state, best_p, best_epoch = result, cpu_state(model), p, epoch
                    if epoch % 5 == 0:
                        print(f"native seed={seed} {mode} epoch={epoch} actions={result['actions']:.4f} best={best['actions']:.4f}", flush=True)
            np.savez_compressed(folder / "predictions.npz", action_probability=best_p,
                probability=gate_probabilities(best_p, gv), label=lv, subject=data["subject"][val],
                start_s=data["start_s"][val], context_start=data["context_start"][val], cue_start=data["cue_start"][val], gate=gv)
            torch.save({"schema": "mirepnet-native-action-v1", "state": best_state, "subjects": torch.tensor(data["subjects"]),
                "mode": mode, "seed": seed, "epoch": best_epoch,
                "preprocessing": {key: torch.tensor(data[key]) for key in ("alignment", "channel_mapping", "good_masks")}}, folder / "model.pt")
            write_json(folder / "history.json", history)
            write_json(folder / "result.json", {"seed": seed, "mode": mode, "selected_epoch": best_epoch,
                "metrics": best, "elapsed_seconds": time.perf_counter() - started,
                "checkpoint_sha256": digest(folder / "model.pt")})
            print("NATIVE DONE", seed, mode, best_epoch, best["actions"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.seed)

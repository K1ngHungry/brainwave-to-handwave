"""Replicate MOVING's EEGNet binary classification (Mattei et al. 2024, Table 2).

Each task runs under three conditions:
  random    MOVING's split: random 60/20/20 over windows
  rep       our split: repetitions 1-5 train, 6 val, 7-8 test
  shuffled  rep split with shuffled train/val labels (chance level)

Writes MOVING_replication/results/e0_seed{N}.csv, plus weights (.pt) and test predictions (.npz) to runs/e0/.

Usage:
  python MOVING_replication/replicate_moving.py --seed 0
  python MOVING_replication/replicate_moving.py --tasks rest_vs_move --conditions rep
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mne
import numpy as np
import torch
import torch.nn as nn
from braindecode.models import EEGNet
from mne.time_frequency import psd_array_welch

MOVE_OC, MOVE_WR = "OPEN_CLOSE_HAND", "WRIST_ROTATION"
RESTS = ("REST_oc", "REST_wp", "REST_ft")

# Reported in the MOVING paper
SFREQ = 256
WIN = 256                 # 1 s windows
STEP = 128                # 50% overlap
BLOCK_S = 6
MOVE_START_S = 1.0        # windows start 1 s into movement blocks
REST_START_S = 2.0        # and 2 s into rest blocks
N_FFT = 256               # 129 frequency bins
LR = 0.004
WEIGHT_DECAY = 0.001
PATIENCE = 25
LR_FACTOR = 0.2
BATCH_SIZES = (16, 32)
MAX_EPOCHS = 2000

# task: (class 0, class 1, band, baseline subtraction, MOVING accuracy)
TASKS = {
    "rest_vs_move": (RESTS, (MOVE_OC, MOVE_WR), (1.0, 45.0), True, 0.64),
    "rest_vs_oc":   (RESTS, (MOVE_OC,),         (4.0, 8.0),  True, 0.61),
    "rest_vs_wr":   (RESTS, (MOVE_WR,),         (4.0, 8.0),  False, 0.61),
    "oc_vs_wr":     ((MOVE_OC,), (MOVE_WR,),    (4.0, 8.0),  True, 0.55),
}

# Not specified in the paper
BUTTER_ORDER = 4
BASELINE_S = 2.0          # fixation cross before each block; we subtract its mean
MOMENTUM = 0.9
MIN_LR = 1e-5             # stop training below this

# Dataset format
CYCLE_ANCHOR = "REST_oc"  # first block of each repetition


def win_offsets(marker):
    """Window start times within a block, in seconds."""
    first = REST_START_S if marker.startswith("REST") else MOVE_START_S
    return np.arange(first, BLOCK_S - WIN / SFREQ + 1e-9, STEP / SFREQ)


def subject_windows(fif: Path, band, baseline: bool, markers):
    """One subject's windows (N, 32, 256) in uV, with marker names and repetitions."""
    raw = mne.io.read_raw_fif(fif, preload=True)
    bads = [raw.ch_names.index(c) for c in raw.info["bads"]]
    raw.filter(*band, method="iir", iir_params=dict(order=BUTTER_ORDER, ftype="butter"), phase="zero")
    data = raw.get_data() * 1e6
    data[bads] = 0

    ann = raw.annotations
    anchors = np.sort(ann.onset[ann.description == CYCLE_ANCHOR])
    X, names, reps = [], [], []
    for onset, desc in zip(ann.onset, ann.description):
        if desc not in markers:
            continue
        rep = int(np.searchsorted(anchors, onset, side="right"))
        if not 1 <= rep <= 8:
            raise ValueError(f"{fif.name}: {desc} at {onset:.1f}s falls outside repetitions 1-8")
        o = int(round(onset * SFREQ))
        block = data[:, o: o + BLOCK_S * SFREQ]
        if baseline:
            block = block - data[:, o - int(BASELINE_S * SFREQ): o].mean(axis=1, keepdims=True)
        for w in win_offsets(desc):
            s = int(round(w * SFREQ))
            X.append(block[:, s: s + WIN])
            names.append(desc)
            reps.append(rep)
    return np.stack(X), np.array(names), np.array(reps), bads


def log_psd(X, bads):
    """Welch PSD as log10 power; dead channels set to 0."""
    psd, freqs = psd_array_welch(X, sfreq=SFREQ, n_fft=N_FFT, verbose=False)
    out = np.log10(psd + 1e-12).astype(np.float32)
    out[:, bads] = 0
    return out, freqs


def build_task(clean_dir: Path, task: str, seed: int):
    """PSD features, labels, subjects, and repetitions for one task, all subjects."""
    cls0, cls1, band, baseline, _ = TASKS[task]
    feats, labels, subjects, reps = [], [], [], []
    for fif in sorted(clean_dir.glob("Subj_*_clean_raw.fif")):
        X, names, rep, bads = subject_windows(fif, band, baseline, set(cls0) | set(cls1))
        P, freqs = log_psd(X, bads)
        feats.append(P)
        labels.append(np.isin(names, cls1).astype(np.int64))
        subjects.append(np.full(len(P), int(fif.name.split("_")[1])))
        reps.append(rep)
    X, y, subj, rep = map(np.concatenate, (feats, labels, subjects, reps))

    # Balance by undersampling the larger class
    rng = np.random.default_rng(seed)
    n = min((y == 0).sum(), (y == 1).sum())
    keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == k), n, replace=False) for k in (0, 1)]))
    assert X.shape[1:] == (32, len(freqs)) == (32, 129), X.shape
    return X[keep], y[keep], subj[keep], rep[keep]


def make_split(y, rep, condition, seed):
    """'train' / 'validation' / 'test' per window."""
    if condition == "random":
        rng = np.random.default_rng(seed)
        split = np.empty(len(y), dtype=object)
        for k in (0, 1):  # stratified 60/20/20
            idx = rng.permutation(np.flatnonzero(y == k))
            a, b = int(0.6 * len(idx)), int(0.8 * len(idx))
            split[idx[:a]], split[idx[a:b]], split[idx[b:]] = "train", "validation", "test"
        return split
    return np.where(rep <= 5, "train", np.where(rep == 6, "validation", "test"))


def evaluate(model, X, y, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X).to(device))
        loss = nn.functional.cross_entropy(logits, torch.from_numpy(y).to(device)).item()
        acc = (logits.argmax(1).cpu().numpy() == y).mean()
    return loss, float(acc)


def train(Xtr, ytr, Xva, yva, seed, device):
    """Train EEGNet; return the checkpoint with the best validation accuracy."""
    torch.manual_seed(seed)
    model = EEGNet(n_chans=32, n_outputs=2, n_times=Xtr.shape[2], sfreq=SFREQ).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    batch, lr, plateaus = BATCH_SIZES[0], LR, 0
    best_loss, best_acc, best_state, since_best = np.inf, -1.0, None, 0
    Xt, yt = torch.from_numpy(Xtr).to(device), torch.from_numpy(ytr).to(device)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(MAX_EPOCHS):
        model.train()
        for b in torch.randperm(len(Xt), generator=gen).split(batch):
            opt.zero_grad()
            nn.functional.cross_entropy(model(Xt[b]), yt[b]).backward()
            opt.step()
        val_loss, val_acc = evaluate(model, Xva, yva, device)
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_state = val_acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if val_loss < best_loss - 1e-4:
            best_loss, since_best = val_loss, 0
        else:
            since_best += 1

        # On a plateau, cut the LR; the 2nd plateau raises the batch size instead
        if since_best >= PATIENCE:
            plateaus += 1
            since_best = 0
            if plateaus == 2 and batch == BATCH_SIZES[0]:
                batch = BATCH_SIZES[1]
            else:
                lr *= LR_FACTOR
                for g in opt.param_groups:
                    g["lr"] = lr
            if lr < MIN_LR:
                break
    model.load_state_dict(best_state)
    return model, epoch + 1


def run_job(task, cond, X, y, subj, rep, seed, device, runs_dir):
    """One (task, condition) training run."""
    torch.set_num_threads(1)  # EEGNet is tiny; one thread is ~6x faster than eight
    t0 = time.time()
    split = make_split(y, rep, cond, seed)
    tr, va, te = (split == s for s in ("train", "validation", "test"))
    ytr, yva = y[tr].copy(), y[va].copy()
    if cond == "shuffled":
        rng = np.random.default_rng(seed + 1)
        ytr, yva = rng.permutation(ytr), rng.permutation(yva)
    model, epochs = train(X[tr], ytr, X[va], yva, seed, device)
    _, test_acc = evaluate(model, X[te], y[te], device)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X[te]).to(device)), dim=1).cpu().numpy()
    stem = Path(runs_dir) / f"{task}_{cond}_seed{seed}"
    torch.save({"state_dict": model.state_dict(), "task": task, "condition": cond, "seed": seed,
                "n_chans": X.shape[1], "n_times": X.shape[2], "epochs": epochs, "test_acc": test_acc},
               f"{stem}.pt")
    np.savez(f"{stem}.npz", y_true=y[te], probs=probs, subject=subj[te], rep=rep[te])

    return {"task": task, "condition": cond, "moving_acc": TASKS[task][4],
            "test_acc": round(test_acc, 3), "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "n_test": int(te.sum()), "epochs": epochs, "seed": seed,
            "minutes": round((time.time() - t0) / 60, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-dir", default="data/processed/clean")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--conditions", nargs="*", default=["random", "rep", "shuffled"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="results CSV; default MOVING_replication/results/e0_seed{seed}.csv")
    ap.add_argument("--runs-dir", default="runs/e0")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    mne.set_log_level("ERROR")
    out = Path(args.out or f"MOVING_replication/results/e0_seed{args.seed}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(args.runs_dir).mkdir(parents=True, exist_ok=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = []
        for task in args.tasks:
            X, y, subj, rep = build_task(Path(args.clean_dir), task, args.seed)
            for cond in args.conditions:
                futures.append(pool.submit(run_job, task, cond, X, y, subj, rep, args.seed,
                                           args.device, args.runs_dir))
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(row, flush=True)
            rows.sort(key=lambda r: (r["task"], r["condition"]))
            with out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

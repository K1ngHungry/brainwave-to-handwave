"""Per-subject test accuracy for E0, from the saved test predictions in runs/e0/*.npz.

Writes MOVING_replication/results/e0_per_subject.csv: one row per (task, condition, subject),
accuracy averaged over seeds.

Usage:
  python MOVING_replication/per_subject.py
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs/e0")
    ap.add_argument("--out", default="MOVING_replication/results/e0_per_subject.csv")
    args = ap.parse_args()

    # (task, condition, subject) -> per-seed accuracies
    accs = defaultdict(list)
    files = sorted(Path(args.runs_dir).glob("*_seed*.npz"))
    if not files:
        raise SystemExit(f"no predictions in {args.runs_dir}; run replicate_moving.py first")
    for f in files:
        name, _ = f.stem.rsplit("_seed", 1)
        task, cond = name.rsplit("_", 1)
        d = np.load(f)
        pred = d["probs"].argmax(1)
        for s in np.unique(d["subject"]):
            m = d["subject"] == s
            accs[task, cond, int(s)].append((pred[m] == d["y_true"][m]).mean())

    rows = [{"task": t, "condition": c, "subject": s, "test_acc": round(float(np.mean(a)), 3),
             "std": round(float(np.std(a, ddof=1)), 3) if len(a) > 1 else "", "n_seeds": len(a)}
            for (t, c, s), a in sorted(accs.items())]
    out = Path(args.out)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

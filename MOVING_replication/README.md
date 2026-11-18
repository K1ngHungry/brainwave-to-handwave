# MOVING replication (E0)

EEGNet binary classification from MOVING (Mattei et al. 2024, Table 2): log Welch PSD of 1 s windows,
one model pooled over all 11 subjects. Uses the step 1 output of `eeg_processing/`.

```bash
for s in 0 1 2 3 4; do uv run MOVING_replication/replicate_moving.py --seed $s; done
uv run MOVING_replication/per_subject.py   # per-subject accuracy from the saved test predictions
```

Each task runs under three splits:

- `random`: MOVING's 60/20/20 over windows (the paper does not say how windows were assigned)
- `rep`: ours, repetitions 1-5 train, 6 val, 7-8 test
- `shuffled`: `rep` with shuffled train/val labels (control)

Writes `results/e0_seed{N}.csv` (pooled accuracy) and `results/e0_per_subject.csv`; weights and test
predictions go to `runs/e0/`.

## Results (test accuracy, mean ± std over seeds 0-4)

| Task | random | rep | shuffled | MOVING |
|---|---|---|---|---|
| rest vs move | 0.672 ± 0.015 | 0.681 ± 0.013 | 0.507 ± 0.014 | 0.64 |
| rest vs open/close | 0.572 ± 0.045 | 0.545 ± 0.028 | 0.511 ± 0.022 | 0.61 |
| rest vs wrist rotation | 0.567 ± 0.029 | 0.541 ± 0.026 | 0.507 ± 0.009 | 0.61 |
| open/close vs wrist rotation | 0.492 ± 0.015 | 0.477 ± 0.014 | 0.492 ± 0.024 | 0.55 |

## Per subject (`rep` split, mean over seeds 0-4)

The pooled model's test accuracy on each subject's windows.

| Subject | rest vs move | rest vs open/close | rest vs wrist rotation | open/close vs wrist rotation |
|---|---|---|---|---|
| 01 | 0.98 | 0.92 | 0.88 | 0.50 |
| 02 | 0.61 | 0.49 | 0.58 | 0.40 |
| 03 | 0.93 | 0.69 | 0.58 | 0.43 |
| 04 | 0.55 | 0.49 | 0.56 | 0.61 |
| 05 | 0.64 | 0.49 | 0.42 | 0.39 |
| 06 | 0.69 | 0.50 | 0.42 | 0.42 |
| 07 | 0.57 | 0.51 | 0.54 | 0.52 |
| 08 | 0.59 | 0.51 | 0.50 | 0.49 |
| 09 | 0.82 | 0.54 | 0.52 | 0.49 |
| 10 | 0.61 | 0.44 | 0.51 | 0.51 |
| 11 | 0.51 | 0.46 | 0.46 | 0.48 |

All splits are in `results/e0_per_subject.csv`.
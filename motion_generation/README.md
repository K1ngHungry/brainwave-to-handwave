# EEG to hand motion

Each example pairs one second of 32-channel EEG at 256 Hz with 30 hand poses
sampled on the EEG clock. EEG is band-pass filtered at 8–30 Hz. EEGNet is
trained and validated on three executed actions: hand opening/closing, wrist
rotation, and finger tapping. The paired data also retain rest windows. The
frozen encoder supplies EEG features to both generators for all four
conditions, and a separate motion classifier scores the generated clips.
Each pose contains 15 palm-relative fingertip coordinates in meters and a
four-value palm quaternion in `xyzw` order.

## Code layout

| File | Role |
| --- | --- |
| `data.py` | Builds paired EEG and hand windows from filtered FIFs and the Horizontal Leap recordings, with normalization fit on the training data. |
| `models.py` | Implements the shared EEGNet encoder, transformer regression, conditional diffusion, and guided DDIM sampling. |
| `experiment.py` | Trains both generators, evaluates the guidance sweep, and exports motion samples. |
| `metrics.py` | Computes reconstruction error, motion realism, and overall and class-balanced task accuracy. |
| `compare.py`, `gallery.py`, `animate.py` | Compare the conditions as a table, a local results page, or a GIF. |
| `__init__.py` | Identifies the Python package for module commands. |

## Run from the project root

Start with cleaned EEG FIFs in `data/processed/clean/` and the original
Horizontal Leap JSONs under `data/raw/zenodo_vg/virtual_glove/`. See the
[root README](../README.md#data) for the hand-tracking download and
extraction. Filter the cleaned continuous EEG, then build the paired clips:

```bash
uv run eeg_processing/filter_band.py --bands 8-30
uv run python -m motion_generation.data
uv run python -m motion_generation.experiment train
uv run python -m motion_generation.experiment evaluate --batch-size 128
```

`data.py` uses the existing clock offsets and Horizontal Leap parser. It cuts
one-second windows with a half-second stride and subtracts the preceding
fixation baseline from each EEG channel. Bad EEG channels are set to zero.
Fingertip coordinates are interpolated linearly and orientations by spherical
interpolation. A window is dropped when either recording lacks coverage or
when interpolation would bridge a tracking gap greater than 0.2 seconds
(`--max-gap-s`). The clock offsets have about one second of uncertainty,
which limits how precisely a generated frame can be compared with a measured
frame.

Repetitions 1–5 are for training, 6 for validation, and 7–8 for testing.
Only training windows contribute to the per-subject EEG and pooled hand-feature
normalization statistics. This split measures generalization to later
repetitions from the same participants.

The paired archive is `data/processed/motion_pairs_midway.npz`. Training and
evaluation use it by default and write `runs/motion-midway-3label/models.pt` and
`runs/motion-midway-3label/metrics.json`. If the paired archive already exists,
start at training. The default evaluation compares guidance values 0, 1, 2,
and 3.

To export motion from the first test clip:

```bash
uv run python -m motion_generation.experiment sample
```

`--window` selects a zero-based index in the paired archive. The output
`runs/motion-midway-3label/sample.npz` contains the measured clip and regression
prediction as `(30, 19)` arrays, and `diffusion` as
`(guidance, draw, 30, 19)`, with normalization undone. For rendering,
normalize the generated palm quaternion before converting it to a rotation.

Pass `--device cpu` to run without CUDA. For a short execution check, set
`--encoder-epochs 1 --regression-epochs 1 --diffusion-epochs 1` on `train` and
`--steps 2 --samples 2` on `evaluate` or `sample`. Use the standard settings
when comparing models. Use `--pairs` for a different paired archive and
`--checkpoint` for a different model file.

### Comparing conditions

`train --condition none|label` trains an unconditioned or true-label diffusion
model instead of the EEG one (the default, `eeg`). `--init-from` reuses an
existing checkpoint's EEGNet and regression, and `--save-every N` adds epoch
snapshots. Checkpoints record their condition, so `evaluate` and `sample` feed
the matching input.
The trained checkpoints are committed as `models_none.pt` and
`models_label.pt`; copy them to `$R/none/models.pt` and `$R/label/models.pt`
to skip training.

```bash
R=runs/diffusion
mkdir -p $R/eeg && cp motion_generation/models.pt $R/eeg/models.pt
for c in none label; do
  uv run python -m motion_generation.experiment train --condition $c \
      --init-from $R/eeg/models.pt --checkpoint $R/$c/models.pt --save-every 25
done
for c in eeg none label; do
  uv run python -m motion_generation.experiment evaluate --checkpoint $R/$c/models.pt --out $R/$c/metrics.json
done
uv run python -m motion_generation.compare   # writes $R/comparison.md
uv run python -m motion_generation.gallery   # writes $R/gallery.html
```

To animate a window, export it with `experiment sample --class open_close`
from each checkpoint and pass the `.npz` files to `animate --out clip.gif`.

## Midway results

The seed-0 run reused the cleaned FIFs for 10 participants. Pairing retained
3,755 windows (2,375 train, 480 validation, 900 test). EEGNet used the
1,339 training and 270 validation windows for the three executed movements.
The generators used the full splits, including rest. The diffusion
comparisons use ten draws per window, 50 DDIM steps, and the same initial
noise across guidance settings.

| Method | Mean MSE ↓ | Best MSE ↓ | Overall accuracy ↑ | Four-condition macro ↑ | Movement macro ↑ | Rest vs. movement ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regression | 0.968 | 0.968 | 45.9% | 25.0% | 0.0% | 45.9% |
| Diffusion, w=0 (no EEG) | 1.877 | 1.018 | 33.2% | 24.8% | 15.0% | 49.4% |
| Diffusion, w=1 | 1.567 | 0.834 | 38.6% | 27.7% | 14.8% | 54.8% |
| Diffusion, w=2 | 1.544 | 0.949 | 40.7% | 27.9% | 12.8% | 55.2% |
| Diffusion, w=3 | 1.574 | 1.045 | 41.6% | 28.2% | 12.3% | 55.6% |

The accuracy columns score the generated clips with a classifier trained
on real training motion. Overall accuracy includes all four conditions.
Movement macro weights the three executed actions equally. Rest vs.
movement collapses those three labels into one.

Regression has the lowest mean MSE, and the motion classifier labels all
of its outputs as rest. Diffusion at w=1 has the lowest best MSE, which
selects the closest of ten draws using the measured clip. From w=0 to
w=3, binary rest-versus-movement accuracy rises from 49.4% to 55.6%, while
movement macro accuracy falls from 15.0% to 12.3%. These results use held-out
repetitions from the same participants. Per-class scores are in
`runs/motion-midway-3label/metrics.json`.

## Pretrained checkpoint and downstream classification

Use `motion_generation/models.pt` with the original midway paired archive.
For example, pass the published checkpoint to the sample command:

```bash
uv run python -m motion_generation.experiment sample --checkpoint motion_generation/models.pt
```

To try timestep-dependent EEG guidance using the published checkpoint:

```bash
uv run python -m motion_generation.eeg_guidance --checkpoint motion_generation/models.pt
```

The script selects fixed and three-phase guidance weights on repetition 6,
using three-action macro accuracy from a classifier fit only on measured
training clips. It then compares both selected settings with paired and
within-participant shuffled EEG, plus a no-EEG control, on repetitions 7–8.
Each test condition uses the same starting noise. Results go to
`runs/motion-midway-3label/eeg_guidance.json` by default.

## What each model tests

1. **Shared EEG encoder.** Train a time-domain EEGNet with three outputs on
   executed movement windows and select its checkpoint on executed movement
   validation windows. Freeze the encoder and use its penultimate features on
   both movement and rest windows for both generators.
2. **Transformer regression.** Use one learned token per output frame and
   a projection of the EEG vector to predict a single clip. The objective is
   pose MSE plus the MSE of adjacent-frame differences. The second term
   penalizes errors in motion between frames. If the EEG supports multiple
   phases of the same movement, squared error can favor their average and
   reduce the predicted amplitude.
3. **Conditional diffusion.** Add Gaussian noise to a real clip at a random
   level from a 1,000-step cosine schedule. A four-layer transformer of width
   128 sees a token for each noisy frame and uses the EEG and noise-level
   embeddings to set the scale and shift in each layer's normalization. It
   predicts the clean pose sequence, so the same pose and frame-difference
   loss can be applied directly. During training, 10% of examples receive a
   learned null token in place of their EEG features.
4. **Classifier-free guidance.** Start from Gaussian noise and run 50
   deterministic DDIM updates. At each step the clean prediction is
   `unconditional + w * (conditional - unconditional)`. `w=0` gives the
   same model's no-EEG control, `w=1` uses its conditional prediction, and
   higher values amplify the effect of the EEG. Compare different `w` with
   identical starting noise. Each new draw starts from fresh noise, so one
   EEG window can produce several clips.

`evaluate` writes `metrics.json` with average and best-of-10 reconstruction MSE
in standardized features, per-class motion amplitude and dominant-frequency
errors, and action recognition accuracy from a small classifier fit only on
real training motion. It also reports the classifier's accuracy on real test
motion as a reference. `movement_macro_accuracy` averages the three executed
action accuracies equally. `rest_vs_movement_accuracy` scores the binary
distinction between rest and any executed action. Compare regression to
diffusion at `w=1` for E1 and compare the guidance values for E2.

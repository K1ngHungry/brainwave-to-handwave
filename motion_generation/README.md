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
| `band_power.py` | Builds the alternative band-power EEG condition (`--encoder bandpower`): filter-bank log power with pooled and per-subject read-outs. |
| `belief_diffusion.py` | Trains and evaluates the final model: diffusion conditioned on the EEG's belief over the four conditions, with a subject token. |
| `eeg_classifier.py` | Classifies the condition from EEG per subject, with a drift-safe evaluation protocol and a no-signal control. |
| `eeg_limits.py` | Measures what limits the EEG: information in bits, electrodes, learning curve, drift, evaluation protocols, bands, imagined movement. |
| `oracle.py` | Tests the generator with the true condition against regression and real clips, and sweeps the accuracy of the condition. |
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

## Band-power encoder (after midway)

The midway EEGNet encoder is trained on the three actions and reaches chance on held-out repetitions, so
its features carry little about the motion. `band_power.py` replaces it with a condition built from the
same one-second window: log power per channel in six bands over 1–45 Hz, z-scored within subject, then
linear read-outs (one pooled, one per subject) of the four conditions and six motion amplitudes, giving 20
values. Read-outs are cross-fitted over training repetitions. It needs the cleaned FIFs, not the 8–30 Hz
copies.

```bash
uv run python -m motion_generation.band_power
uv run python -m motion_generation.experiment train --encoder bandpower --run-dir runs/motion-midway-bandpower
uv run python -m motion_generation.experiment evaluate --batch-size 128 --run-dir runs/motion-midway-bandpower
```

Linear probes on the condition vector, held-out repetitions (validation / test, balanced accuracy):

| Condition | Rest vs. movement | Four conditions | Three actions | Motion amplitude R² |
| --- | ---: | ---: | ---: | ---: |
| Midway EEGNet (128 values) | 0.59 / 0.57 | 0.30 / 0.26 | 0.39 / 0.31 | 0.05 / −0.02 |
| Band power (20 values) | 0.76 / 0.79 | 0.44 / 0.48 | 0.42 / 0.44 | 0.31 / 0.33 |

Generated motion on the 900 test windows, mean ± std over three generator seeds. The first three rows
were run with a search script on features equivalent to the repo's; the midway row reuses the seed-0
encoder.

| Condition | Guidance | Rest vs. movement ↑ | Four-condition macro ↑ | Movement macro ↑ |
| --- | ---: | ---: | ---: | ---: |
| Midway EEGNet | 3 | 58.0 ± 1.8% | 29.5 ± 0.4% | 18.0 ± 0.6% |
| Band power, shuffled within subject | 3 | 49.6 ± 1.3% | 25.1 ± 0.5% | 14.6 ± 0.8% |
| True condition label (ceiling) | 3 | 99.7 ± 0.0% | 99.4 ± 0.2% | 99.2 ± 0.3% |
| Band power (`--encoder bandpower`) | 1 | 66.4 ± 2.0% | 36.5 ± 1.2% | 24.0 ± 1.9% |
| Band power (`--encoder bandpower`) | 3 | 72.1 ± 1.8% | 40.3 ± 0.8% | 26.9 ± 1.5% |

Caveats: 8–30 Hz power separates rest from movement but not the actions from each other; the action
information sits in 1–8 Hz, mostly separates finger tapping from the other two, and is strongest in
Subj_01, so it may be movement artifact. Rest-vs.-movement accuracy ranges from 0.58 to 0.99 across
subjects. Per-subject read-outs mean the encoder needs training repetitions from each subject.

## Belief diffusion (final model)

`belief_diffusion.py` conditions the diffusion model on two things: the belief, four probabilities for
rest and the three actions decoded from the window's band power, and a one-hot subject code. Guidance
acts on the belief only, so `w=0` keeps the subject and drops the EEG. Training runs 45,000 steps with
a cosine learning rate and keeps an exponential moving average of the weights.

```bash
uv run python -m motion_generation.band_power
uv run python -m motion_generation.belief_diffusion train                      # --condition belief
uv run python -m motion_generation.belief_diffusion train --condition label --run-dir runs/motion-belief-label
uv run python -m motion_generation.belief_diffusion evaluate                   # add --control shuffled | label
```

`--condition belief` feeds the soft belief to the model in training and sampling. `--condition label`
trains on the true condition and, at sampling, draws a condition per clip from the belief
(`--temperature 0` takes the most likely one).

`evaluate` also reports an energy score and a Fréchet distance on the motion classifier's descriptors
(pose, amplitude, and speed per channel), which ignore movement phase. The energy score is lowest when
the draws for a window follow the true distribution of motion given its EEG.

Test windows (repetitions 7–8), mean over three seeds; the midway row is one seed. Settings were chosen
on validation repetition 6.

| Model | Sampling | Rest vs. movement ↑ | Four-condition macro ↑ | Energy ↓ | Mean MSE ↓ | Best MSE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Midway EEGNet | w=1 | 54.6% | 27.6% | 5.73 | 1.57 | 0.83 |
| Band power, 20 values | w=1 | 66.4% | 36.5% | 5.44 | 1.77 | 0.92 |
| Belief | w=0 (no EEG) | 50.8% | 25.0% | 5.20 | 1.45 | 0.67 |
| Belief | w=1 | 69.5% | 36.4% | 4.68 | 1.35 | 0.66 |
| Belief | w=3 | 76.2% | 40.3% | 4.89 | 1.42 | 0.75 |
| Belief, EEG shuffled within subject | w=1 | 49.7% | 24.8% | 5.79 | 1.43 | 0.73 |
| Sampled label | w=1.5 | 70.1% | 36.9% | 4.53 | 1.48 | 0.66 |
| Sampled label, most likely | w=1.5 | 78.1% | 45.4% | 5.65 | 1.31 | 0.85 |
| Sampled label, true condition (ceiling) | w=1.5 | 99.3% | 98.8% | 2.88 | 1.08 | 0.43 |
| Regression on the belief | | 46.4% | 25.7% | 7.93 | 0.84 | 0.84 |

Sampling from the belief gives the best energy score; taking the most likely condition gives the best
accuracy and matches what a decoder gets from the same EEG features (78.6%). The subject code accounts
for most of the drop in MSE and about half of the drop in energy. Within movement windows the EEG
features do not predict motion amplitude (R² < 0), so the EEG informs which kind of motion to generate,
not how it is performed.

Tried and not adopted: guidance only above a noise level, a stochastic sampler with up to 1,000 steps,
3.6 times denser training windows, a wider and deeper denoiser, 100,000 steps, and EEG dropout of 0.2.
None changed validation scores beyond seed noise, and noise-level-limited guidance made them worse.

## EEG condition classifier and how to evaluate it

`eeg_classifier.py` classifies the condition from one second of EEG with two logistic regressions per
subject: rest vs. movement from all six bands, then the action from the two bands below 8 Hz.

```bash
uv run python -m motion_generation.eeg_classifier                    # cv over repetitions 1-6
uv run python -m motion_generation.eeg_classifier --split test       # train 1-5, test 7-8
uv run python -m motion_generation.eeg_classifier --classes 3        # rest / fingers / wrist rotation
uv run python -m motion_generation.eeg_classifier --control drift    # features without EEG: must print chance
```

**The block order is the same in every repetition, so slow drift in the recording predicts the condition.**
Random-walk features with no EEG in them score 35% on the three actions (chance 33%) when features are
z-scored within a repetition (48% if elapsed time is among the features), and 20% (below chance) when
training uses the repetitions next to the held-out one. They score near chance (31%) only when
normalization uses training repetitions and one repetition separates training from test
(`eeg_limits.py`, block 6). The test split used
throughout this README (train 1-5, test 7-8) satisfies that. Validation on repetition 6 does not: it
borders repetition 5, so validation accuracies are biased downward.

Balanced accuracy on test, one second of EEG (± standard error from resampling whole trials):

| Model | Four conditions (chance 25%) | Rest vs. movement | Three actions (chance 33%) |
|---|---|---|---|
| Current belief (`band_power.condition_belief`) | 45.9 ± 3.3% | 79.4 ± 2.4% | 42.7 ± 4.5% |
| `eeg_classifier.py` | 46.7 ± 3.5% | 74.6 ± 2.6% | 45.4 ± 4.3% |
| Random-walk control | 24.0% | 49.7% | 31.1% |

The two classifiers are indistinguishable, so the generator still uses the current belief. With open/close
and finger tapping merged (`--classes 3`), the classifier reaches 59.3 ± 3.2% on three conditions
(chance 33%) and 61.7 ± 4.2% on wrist rotation vs. fingers (chance 50%). With the open/close windows
removed from training and test (`--drop-open-close`), it reaches 63.7 ± 3.9% on rest / wrist rotation /
tapping and 72.8 ± 5.2% on wrist rotation vs. tapping (53.8 ± 2.2% and 62.8 ± 2.9% in cross-validation).
Both three-condition schemes were chosen after seeing the four-condition results.

What the search found, in cross-validation under the calibrated protocol:

- Every pair of actions is about equally hard to separate: 58% for open/close vs. wrist rotation, 58% for
  open/close vs. tapping, 56% for wrist rotation vs. tapping (chance 50%, ± 3%).
- Action information is in 1-8 Hz power only. Power above 45 Hz, including the mains frequencies, is at
  chance once the drift leak is removed.
- Subjects 1, 3 and 8 carry most of the action information. A classifier trained on the
  imagined-movement blocks does not transfer to the executed ones (33%), also for Subject 1 (91% when
  trained on executed blocks, 23% when trained on imagined ones).
- Pooling subjects, shrinkage LDA, an RBF SVM, boosted trees, finer frequency bins, time-domain statistics
  and within-window relative power did not help.

## Final report analyses

```bash
uv run python -m motion_generation.eeg_limits      # runs/eeg-limits/results.json
uv run python -m motion_generation.belief_diffusion train --condition label --run-dir runs/motion-belief-label
uv run python -m motion_generation.oracle          # runs/oracle/results.json and clips.npz
uv run python write-ups/executive_summary_claude_oneshot/make_assets.py   # figures and tables of the executive summary
```

`eeg_limits.py` needs the cleaned recordings and caches band power of every block (rest, imagined, executed)
in `data/processed/band_power_all_blocks.npz`. `oracle.py` expects the three label-conditioned runs
(`runs/motion-belief-label`, `-seed1`, `-seed2`). The write-up is in `write-ups/executive_summary_claude_oneshot/`.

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

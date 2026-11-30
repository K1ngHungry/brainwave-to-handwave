# Historical local experiment documentation

Use `tools/run_vsfm_legacy.py` from the repository root. The original package is isolated here to preserve main's current implementation.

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
| `__init__.py` | Identifies the Python package for module commands. |

## Run from the project root

Start with cleaned EEG FIFs in `data/processed/clean/` and the original
Horizontal Leap JSONs under `data/raw/zenodo_vg/virtual_glove/`. See the
[root README](../README.md#data) for the hand-tracking download and
extraction. Filter the cleaned continuous EEG, then build the paired clips:

```bash
uv run eeg_processing/filter_band.py --bands 8-30
uv run python tools/run_vsfm_legacy.py motion_generation.data
uv run python tools/run_vsfm_legacy.py motion_generation.experiment train
uv run python tools/run_vsfm_legacy.py motion_generation.experiment evaluate --batch-size 128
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
uv run python tools/run_vsfm_legacy.py motion_generation.experiment sample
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
uv run python tools/run_vsfm_legacy.py motion_generation.experiment sample --checkpoint motion_generation/models.pt
```

To try timestep-dependent EEG guidance using the published checkpoint:

```bash
uv run python tools/run_vsfm_legacy.py motion_generation.eeg_guidance --checkpoint motion_generation/models.pt
```

The script selects fixed and three-phase guidance weights on repetition 6,
using three-action macro accuracy from a classifier fit only on measured
training clips. It then compares both selected settings with paired and
within-participant shuffled EEG, plus a no-EEG control, on repetitions 7–8.
Each test condition uses the same starting noise. Results go to
`runs/motion-midway-3label/eeg_guidance.json` by default.

## Joint Conformer and generator fine-tuning

`joint_learning.py` replaces the sklearn/argmax interface with a differentiable
four-class softmax head. It loads the saved Conformer and action-flow weights,
warms the new head, then compares a frozen encoder, joint encoder/generator
fine-tuning with classification supervision, and joint fine-tuning without
classification supervision. The generator always receives predicted EEG
probabilities, including during training. Labels only supply loss supervision.

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_learning
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_learning --resume
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_sample
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Defaults: 40 head-warmup epochs, 60 fine-tuning epochs, seeds 0/1/2, encoder
LR `1e-5`, head/flow LR `3e-4`, and batch size 128. The default pretrained
inputs are `runs/motion-midway-3label/eeg_encoder_comparison_conformer.pt` and
`runs/motion-midway-3label/eeg_method_comparison_action_flow.pt`.
`--encoder-checkpoint` and `--flow-checkpoint` can override them.

Frozen and joint models get the same classification-weight candidates (0.1,
0.5) on the first seed. One common weight is chosen by their average
validation macro accuracy. Checkpoints are selected by generated-motion
four-condition macro accuracy on repetition 6, breaking ties by mean MSE.
Validation uses four draws/window every ten epochs (also epoch zero, epoch
one and the final epoch); test uses ten draws/window, 20 midpoint steps.
All fitting and selection complete before testing repetitions 7–8.

Encoder dropout and batch-normalization running statistics stay in evaluation
mode in all variants. Joint variants still backpropagate through the encoder
and update its parameters. Minibatch ordering, training noise and sampling
noise are paired across variants. The three downstream seeds share the
pretrained weights, so they do not measure pretraining variability.

Results go to `runs/motion-joint-conformer/`: `REPORT.md`, `summary.json`,
comparison/control/learning/trajectory plots, and per-run complete checkpoints,
training histories, test metrics by class and participant, and predictions.
`selected_model.pt` is chosen entirely by validation. Evaluation includes
matched EEG, within-participant shuffled EEG, and the learned null condition.
The null condition differs from the earlier action-prior no-EEG baseline.
Mean and best-of-ten MSE remain in standardized motion units. The sample
command exports physical meters and `xyzw` palm quaternions; normalize the
quaternion before rendering. `--windows` takes indices in the paired archive.

Use a new `--out` directory for a new experiment. `--resume` requires identical
configuration, source hashes, input hashes and dependency versions. A short
end-to-end check uses a separate output directory:

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_learning --out runs/joint-check --seeds 0 --epochs 1 --head-epochs 2 --ce-weights 0.1 --steps 2 --samples 1 --validation-samples 1
```

The local experiment environment uses Python 3.12 and CUDA PyTorch 2.14,
Braindecode 2.0, and scikit-learn 1.9.1. Full recorded versions and input
hashes are saved with each experiment; `environment-freeze.txt` records the
environment used for the full run. The original root dependency pins are
unchanged.

## Fused and continuous-condition joint learning (second experiment)

`joint_fusion_experiment.py` compares four variants: A, fused EEG with a frozen
encoder; B, the same fused model with joint encoder/generator updates; C, B
with a continuous condition; D, C with motion-action and amplitude supervision.

All models fuse 128 log-band-power, 32 Conformer and 496 channel-correlation
features. The Torch descriptors match the original NumPy implementation.
Normalization and the initial balanced logistic head (`C=0.1`) are fit only
on training EEG. The head is converted to a trainable Torch linear layer.
The generator receives predicted class probabilities and, in C/D, a learned
32D latent. Its added projection columns start at zero, preserving the
pretrained generator's initial outputs. The branch becomes active through
gradient descent. Encoder dropout/BN statistics remain fixed as in round one.

D applies auxiliary supervision to differentiable, four-step midpoint
rollouts starting from Gaussian noise. A separate motion CNN is trained on
measured training motion and selected on validation, then frozen. It is
different from the final scoring classifier. Amplitude targets are class
means of training-only log temporal standard deviations. Labels supply loss
supervision; neither labels nor real motion are generator inputs at inference
or in these auxiliary rollouts.

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_fusion_experiment
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_fusion_experiment --resume
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_sample --checkpoint runs/motion-joint-fusion/selected_model.pt --out runs/motion-joint-fusion/sample.npz
```

Defaults: seeds 0/1/2, 60 epochs per variant, 128 clips per batch; encoder
LR `1e-5`, head LR `1e-4`, generator/latent LR `3e-4`, EEG classification loss
weight 0.1. The auxiliary weight is selected from 0.05/0.1 on seed zero's
validation, with an amplitude coefficient half the action coefficient.
There are 13 full training jobs including that extra candidate.

The primary checkpoint criterion is validation three-movement macro
accuracy. Eligible checkpoints must keep four-condition macro at least as
high as initialization and mean MSE within +5%; ties use four-condition
macro and MSE. All variants use the same safeguards and paired noise/batches.
All fitting finishes before test evaluation. A legacy fused/hard-class flow
is re-evaluated with exactly the same sampling settings (20 midpoint steps,
10 draws, noise seed 100). The earlier round-one results remain a reference.
These follow-up experiments reuse the inspected test repetitions and are
exploratory, rather than a new independent confirmation.

Results, full checkpoints, figures, per-class/participant metrics, prediction
archives, version/input/source hashes and validation-only selection go to
`runs/motion-joint-fusion/`. Resume reuses completed jobs and restarts an
incomplete job. A short check uses a fresh directory:

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_fusion_experiment --out runs/fusion-check --seeds 0 --epochs 1 --probe-epochs 2 --aux-weights 0.05 --aux-steps 2 --aux-batch-size 8 --steps 2 --samples 1 --validation-samples 1
```

## Label-only DCT generator pilot

`dct_oracle_experiment.py` isolates motion generation from EEG decoding. True
labels are the only conditions. It trains on repetitions 1–5 and develops on
repetition 6, without evaluating test repetitions 7–8. This is an oracle
generator study, not an EEG decoding result.

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_oracle_experiment
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_oracle_experiment --resume
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_oracle_sample
```

The default pilot is one seed and 40 epochs per variant. An orthonormal DCT
retains 12 of 30 coefficients; coefficient normalization is fitted only on
training motion. The compared neural variants are flow matching alone,
flow with action/amplitude/spectrum constraints using 4-step auxiliary
rollouts, and the same constrained model with 4→8→20 rollout steps. Selection
always evaluates with 20 midpoint steps and four draws per validation window.
The original frame-flow reference is also sampled at 4/20/100 steps.

Auxiliary rollouts start from pure noise and never receive a target motion
clip. The motion CNN is frozen and separate from the final scoring logistic
classifier. Spectrum targets are training-class averages of normalized
non-DC fingertip power. Amplitude targets use physical fingertip log temporal
amplitudes; a small quaternion-unit-norm penalty is included. Class labels
supply the requested oracle condition; no EEG branch is present.

Controls include output-only DCT filtering, projected real validation clips
(representation loss, not a generator), and a fitted class-conditional
Gaussian DCT generator with correlation shrinkage. The Gaussian is explicitly
a statistical reference, rather than a neural learning result.

The predeclared fingertip gate requires movement macro ≥95%, four-class
macro ≥90%, class amplitude ratios within [0.5,2], and frequency MAE <2 Hz.
These are development targets, not a claim of complete hand-motion realism;
palm-orientation diagnostics are retained separately. Pose MSE is secondary
because a class label does not specify the individual pose or movement phase.

Outputs go to `runs/motion-dct-oracle/`. `selected_model.pt` is the best newly
trained DCT model. `recommended_generator.pt` compares it with the fixed-DCT
filtered previous neural flow using the same validation criteria.
`filtered_generator.pt` and `gaussian_generator.pt` are standalone references.
The sample command accepts each checkpoint format and produces physical
meters/raw xyzw quaternions from `--labels 0 1 2 3`; normalize quaternions
before rendering. For the Gaussian reference, for example:

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_oracle_sample --checkpoint runs/motion-dct-oracle/gaussian_generator.pt --out runs/motion-dct-oracle/gaussian_sample.npz
```

Use a fresh output directory for a short execution check:

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_oracle_experiment --out runs/dct-check --epochs 1 --draws 1 --eval-steps 2 --reference-steps 2 --aux-batch 4 --validate-every 1
```

The follow-up `dct_prior.py` addresses collapsed pose diversity. It whitens
training DCT coefficients with the fitted class covariance, uses an analytic
Gaussian bridge, and learns only a small zero-initialized residual velocity.
Validation also checks per-class across-sample diversity and palm-orientation
amplitude/frequency. Epoch zero is eligible; selecting it means that the
statistical prior is useful but neural correction has not shown an improvement.

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_prior
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_oracle_sample --checkpoint runs/motion-dct-prior/selected_model.pt --out runs/motion-dct-prior/sample.npz
```

This follow-up writes `runs/motion-dct-prior/` and needs a fresh `--out` for a
new run. Its report links the original DCT ablations. These remain label-only,
one-training-seed validation experiments. Sampling-seed sensitivity is recorded
separately and must not be described as multiple independent training runs.

## Pinned team-final reproduction

`tools/reproduce_team_final.py` imports an isolated, unmodified checkout of
Jacob's `4a807df5ba3a2675ef34c47fd38dfba96e212f51` branch. It rebuilds six-band
power from the clean continuous FIF recordings, retains the original four
conditions, and reproduces the fixed per-subject classifier and random-walk
controls. The test results match the report at its displayed precision:
belief rest/movement 79.38%, three actions 42.72%; two-stage three actions
45.36% (chance 33.33%). Whole-trial bootstrap intervals and gap cross-validation
results are saved with the predictions. These are within-participant results.

The teammate's original final checkpoints were unavailable, so the generator
is independently retrained with the upstream settings: seeds 0/1/2, 45,000
diffusion steps, EMA, and validation denoising-loss checkpoint selection.
`tools/audit_team_generator.py` compares true-label-plus-subject, decoded EEG,
and subject-only inputs, alongside real training-clip references. Sampling
uses 50 DDIM steps and ten draws. The audit reports motion-class consistency,
physical amplitudes and frequencies, palm orientation, and diversity. High
label-oracle accuracy is not EEG decoding accuracy. All settings are locked
before the generation audit; validation precedes the test audit.

```powershell
.\.venv\Scripts\python.exe tools/reproduce_team_final.py baseline
.\.venv\Scripts\python.exe tools/reproduce_team_final.py train --seed 0
.\.venv\Scripts\python.exe tools/reproduce_team_final.py train --seed 1
.\.venv\Scripts\python.exe tools/reproduce_team_final.py train --seed 2
.\.venv\Scripts\python.exe tools/audit_team_generator.py generate --split val
.\.venv\Scripts\python.exe tools/audit_team_generator.py generate --split test
.\.venv\Scripts\python.exe tools/team_final_report.py --animate
.\.venv\Scripts\python.exe tools/sample_team_final.py --subjects 1 --labels 0 1 2 3
```

The existing isolated checkout is `runs/team-final-reproduction/jacob-4a807df`;
data and model outputs are under `runs/team-final-reproduction/artifacts`.
See its [audit report](../../../reports/vsFM/team-final-reproduction/artifacts/REPORT.md),
`manifest.json`, `generator_protocol.json`, and per-model provenance files.
Existing model files are protected from accidental overwrite.
`sample_team_final.py` exports physical-unit clips from class labels and known
subject IDs without requiring EEG or the paired-data archive; it uses the
checkpoint's motion normalization. Generated quaternions require normalization
before rendering.
The team's test set was already inspected during earlier exploration; this
reproduction does not create a fresh holdout.

## Joint learning with the strong generator

`tools/strong_inference.py` compares probability-sampled labels with argmax,
holding the three reproduced generators and sampling noise fixed. Validation
selects the inference rule before historical-test comparison. Argmax improves
test four-class motion consistency from 36.77% to 45.31%, and reduces real-rest
windows recognized as movement from 32.78% to 10.38%. This changes inference;
no encoder or generator weights learn from this comparison. See the
[inference report](../../../reports/vsFM/motion-joint-strong/inference/REPORT.md).

`tools/strong_joint_experiment.py` then runs a controlled joint-learning pilot:
A trains classification only with frozen G; B adds generation supervision
through frozen G; C jointly fine-tunes E/G and anchors G on true labels.
The shared EEG encoder takes six-band 1–45 Hz log power and initializes to
the exact per-subject two-stage classifier, with a zero-initialized nonlinear
residual. A one-hot forward / relaxed backward interface passes generation
gradients to E. Gumbel choices use a separate RNG from paired diffusion noise.

The joint pilot fits on reps 1–4, leaves rep 5 out as a temporal gap, and
validates on rep 6. Both pretraining and motion normalization obey this split;
test reps 7–8 are absent from the joint input archive. The archive's legacy
waveform arrays are unused. Existing G trained on reps 1–5 is not reused for
this stricter development experiment.

```powershell
.\.venv\Scripts\python.exe tools/strong_joint_common.py
.\.venv\Scripts\python.exe tools/strong_inference.py
.\.venv\Scripts\python.exe tools/reproduce_team_final.py train --seed 0 --pairs runs/motion-joint-strong/development/pairs.npz --power runs/motion-joint-strong/development/band_power.npz --out runs/motion-joint-strong/pretrain
.\.venv\Scripts\python.exe tools/strong_joint_experiment.py --seed 0
.\.venv\Scripts\python.exe tools/strong_joint_report.py
```

Epoch zero is eligible, generator quality is guarded, and a single-seed pilot
must beat A by at least 2 points in pure-three-action EEG balanced accuracy
without materially harming the other endpoints before expanding to three
seeds. This is a development screen, not a significance criterion. The
[combined report](../../../reports/vsFM/motion-joint-strong/REPORT.md) separates splits and
endpoints. Independent recordings are required for confirmation.

The completed seed-zero pilot selected EEG three-action validation accuracies
of A 40.00%, B 39.63%, and C 39.63%. C's updated checkpoints did not satisfy
the combined selection guards, so its selected epoch is zero. The expansion
screen was not met, and no additional seeds were run. The packaged
`runs/motion-joint-strong/recommended_model.pt` therefore exports A.
`tools/sample_strong_joint.py` samples from EEG features and participant IDs
alone; `demonstration_eeg.npz` contains four actual validation inputs and no
motion targets or class labels. See `verification.json` for the five checks,
split isolation, gradient/update verification, and sampler consistency.

## Fixed gate and enumerated energy follow-up

The next experiment reuses the same gap-safe pretrained G and starting A
encoder, keeping repetitions 7–8 out of joint training and selection. A frozen
copy of A supplies the rest/movement decision. The trainable branch predicts
only the three actions, preventing action fine-tuning from shifting the
rest/movement decision. All actual inference inputs are EEG features and
known participant IDs.

`marginal_joint_experiment.py` compares H0 action CE, H1 an exact categorical
sum of three denoising compatibility energies, H2 auxiliary-gradient
projection, and H3 bounded action-condition adaptation of G with anchoring
and output retention. The energy is heuristic, not an exact diffusion
likelihood. Training-only calibration selects its noise band and temperature.
The adapter preserves rest and no-EEG embeddings algebraically and leaves
temporal and participant weights fixed; folding is tested numerically.

Three downstream fine-tuning seeds share one pretrained initialization. The
pilot joint-over-H0 screen failed; the two additional seeds were launched as
exploratory replication after the H0 baseline point estimate improved. H0
reaches 42.96% EEG three-action accuracy and 42.70% generated four-class
consistency, compared with 40.00% and 41.58% from the unchanged starting model
under paired sampling. H1/H2/H3 reach 42.59% EEG action accuracy. The H0 action
gain's participant-bootstrap interval is [-0.37,+7.41] points, so generalization
improvement is not confirmed. This is development validation only.

```powershell
.\.venv\Scripts\python.exe tools/marginal_joint_experiment.py --seed 0
.\.venv\Scripts\python.exe tools/marginal_joint_experiment.py --seed 1
.\.venv\Scripts\python.exe tools/marginal_joint_experiment.py --seed 2
.\.venv\Scripts\python.exe tools/marginal_joint_baseline.py
.\.venv\Scripts\python.exe tools/marginal_joint_report.py
.\.venv\Scripts\python.exe tools/sample_strong_joint.py --checkpoint runs/motion-joint-marginal/recommended_model.pt --power runs/motion-joint-marginal/demonstration_eeg.npz --rows 0 1 2 3 --out runs/motion-joint-marginal/sample.npz
```

The [report](../../../reports/vsFM/motion-joint-marginal/REPORT.md) includes paired uncertainty,
method references, controls, checkpoints and calibration. The seed-zero source
snapshot preserves the code used before a logging-only warning fix. Six new
invariant/gradient tests and the five earlier regression tests pass. The older
checkpoint schema remains supported by the sampler.

## Motor foundation-model transfer: MIRepNet

This pilot uses actual released motor-imagery pretrained parameters from
[MIRepNet](https://github.com/staraink/MIRepNet), rather than training a new
foundation architecture from scratch. The official checkpoint checksum and
converted backbone tensors are verified. The original class head is replaced
with per-participant heads for open/close, wrist rotation, and finger tapping.

Train repetitions 1–4, gap 5, validate on 6; no historical test rows. Actual EEG
waveforms are rebuilt, resampled to 250 Hz, and mapped to the released 45-channel
template. Dead channels are excluded before training-only Euclidean alignment.
Feature standardization is also fitted on training examples only. The earlier
continuous whole-recording cleaning/ICA is inherited from the existing pipeline.

The one-second comparison runs frozen probes, final-two-block adaptation and
full adaptation against matched random initialization, each over three seeds.
Its best pretrained mean three-action balanced accuracy is 33.46%. A separate
native four-second follow-up keeps contexts inside each six-second cued block,
enables native training dropout/BN updates, and compares frozen and fully adapted
models with random and same-context spectral controls. Full pretrained
adaptation reaches 41.60 ± 2.23%, versus frozen pretrained features at 30.37%
and matched scratch adaptation at 38.40 ± 2.17%. These are different recipes,
so their difference is not a pure duration ablation.

The previous one-second H0 candidate remains at 42.96%. Native pretrained
adaptation minus H0 is -1.36 points, paired participant 95% interval
[-9.26, +5.19]. All native adaptation comparison intervals include zero.
The shared validation set has been reused; no confirmed generalization or
unseen-participant improvement is established. The previous default checkpoint
is preserved and the generator is unchanged.

```powershell
.\.venv\Scripts\python.exe tools/fetch_mirepnet.py
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 0
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 1
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 2
.\.venv\Scripts\python.exe tools/mirepnet_report.py
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 0
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 1
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 2
.\.venv\Scripts\python.exe tools/mirepnet_native_report.py
.\.venv\Scripts\python.exe tools/sample_mirepnet.py --checkpoint runs/foundation-mirepnet-native/candidate_model.pt --waveforms runs/foundation-mirepnet-native/demonstration_eeg.npz --out runs/foundation-mirepnet-native/sample.npz
```

The [one-second report](../../../reports/vsFM/foundation-mirepnet/REPORT.md) and
[native-duration report](../../../reports/vsFM/foundation-mirepnet-native/REPORT.md) include
protocols, seed-level results, participant intervals, figures and checkpoints.
Five preprocessing/training invariant checks pass; all 30 exported model
checkpoints reproduce their saved validation predictions on the training GPU.
The standalone action sampler requires only prepared EEG and participant IDs.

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

# Fused EEG encoder and motion generator: second joint-learning experiment

EEG -> log-band-power (128) + Conformer (32) + Fisher channel correlations (496) -> train-only standardization -> four-class probabilities + optional continuous 32D latent -> motion flow.

The categorical head starts from the legacy balanced logistic classifier (global features, C=0.1). The 32 added generator-projection columns are zero at initialization, preserving the pretrained generator's categorical and null-condition outputs. The latent branch starts receiving gradients after the first optimizer update. Frozen/joint categorical controls have zero latent conditions.

Seeds: [0, 1, 2]; 60 epochs per variant. Encoder/head/flow learning rates: 1e-05/0.0001/0.0003; CE weight 0.1. D auxiliary weight selected on the first seed's validation: 0.1. The amplitude coefficient is half the auxiliary action coefficient.

D differentiates through short midpoint rollouts starting from Gaussian noise. Neither real motion nor true action labels are supplied as generator conditions. A separate convolutional motion teacher is trained on real training motion, selected on real validation motion, and frozen. Amplitude prototypes are class means of log temporal standard deviations from training clips only. The final evaluator is the independent motion-feature logistic classifier; it supplies no training gradients.

## Protocol and selection

Train: repetitions 1–5; validation: 6; test: 7–8. Encoder dropout and BN statistics remain in eval mode for every variant; encoder gradients are enabled in B/C/D. All seeds share pretrained weights and the fitted fusion classifier. Continuous-branch initialization and downstream training vary by seed.

Checkpoint primary criterion: validation three-movement macro accuracy. Eligible checkpoints must keep four-class macro within 0.00% of the initial value and MSE within +5%. Ties use higher four-class macro, then lower MSE. Epoch zero is eligible. All training and model selection finish before any new test evaluation.

Validation uses 4 draws; test uses 10 draws/window, 20 midpoint steps and evaluation seed 100. Base training noise, minibatches and test noise are paired. Auxiliary rollouts use a separate RNG, so D cannot change the base noise sequence. Shuffling permutes both probability and latent conditions within participant. No EEG uses the learned null condition.

This reuses the previously inspected test repetitions for an exploratory follow-up. It does not provide a new independent confirmation set or unseen-participant evaluation. Three seeds quantify downstream variability, not full pretraining variability.

## Test results

Mean +/- sample SD over downstream training seeds.

| Variant | Movement macro | Four-class macro | Mean MSE | Best-of-K MSE |
| --- | ---: | ---: | ---: | ---: |
| A: Fused, frozen encoder | 36.362 +/- 0.201% | 30.191 +/- 2.175% | 1.910 +/- 0.048 | 1.076 +/- 0.029 |
| B: Fused joint | 36.465 +/- 0.244% | 30.097 +/- 2.301% | 1.887 +/- 0.049 | 1.055 +/- 0.022 |
| C: Joint + continuous | 36.372 +/- 0.616% | 29.089 +/- 0.414% | 1.716 +/- 0.130 | 0.977 +/- 0.062 |
| D: Continuous + auxiliary | 37.359 +/- 0.296% | 31.734 +/- 1.448% | 1.721 +/- 0.063 | 1.095 +/- 0.034 |
| Legacy fused hard-class flow, same sampling | 37.234% | 30.667% | 1.935 | 1.135 |

Previous Conformer-only joint experiment: movement macro 32.53%, four-class macro 27.93%, mean MSE 1.9573.

## Validation-selected variant

Validation selected D: Continuous + auxiliary. Averaged over its downstream seeds, compared with the re-evaluated legacy hard-class flow: movement macro +0.12 pp [95% participant-bootstrap interval -1.88, +2.19]; four-class macro +1.07 pp; mean MSE -0.2132. The participant-bootstrap interval includes zero, so a reliable movement-macro improvement is not established.

## Paired participant-bootstrap comparisons

Differences are percentage points. Intervals resample participants, keeping overlapping windows together, and average over the fixed downstream seeds.

- joint_minus_frozen: movement_macro_accuracy: +0.10 pp [95% interval -0.17, +0.36]; task_macro_accuracy: -0.09 pp [95% interval -0.36, +0.15]
- continuous_minus_joint: movement_macro_accuracy: -0.09 pp [95% interval -0.63, +0.58]; task_macro_accuracy: -1.01 pp [95% interval -2.08, -0.08]
- continuous_aux_minus_continuous: movement_macro_accuracy: +0.99 pp [95% interval -0.75, +2.64]; task_macro_accuracy: +2.64 pp [95% interval +0.71, +4.75]
- continuous_aux_minus_frozen: movement_macro_accuracy: +1.00 pp [95% interval -0.55, +2.51]; task_macro_accuracy: +1.54 pp [95% interval +0.37, +2.73]

## EEG controls

| Variant | Matched movement macro | Shuffled | No EEG |
| --- | ---: | ---: | ---: |
| A: Fused, frozen encoder | 36.36% | 30.85% | 32.60% |
| B: Fused joint | 36.47% | 31.04% | 32.77% |
| C: Joint + continuous | 36.37% | 31.51% | 32.94% |
| D: Continuous + auxiliary | 37.36% | 30.62% | 33.39% |

## Per-condition recall

| Variant | Rest | Open/close | Wrist rotation | Finger tapping |
| --- | ---: | ---: | ---: | ---: |
| A: Fused, frozen encoder | 11.68% | 32.89% | 36.09% | 40.10% |
| B: Fused joint | 10.99% | 32.80% | 38.78% | 37.82% |
| C: Joint + continuous | 7.24% | 34.00% | 34.72% | 40.39% |
| D: Continuous + auxiliary | 14.86% | 35.30% | 33.31% | 43.46% |

## Motion realism

The amplitude ratio compares physical fingertip temporal amplitudes (ideal 1). Frequency error is averaged equally across the three executed movements, using the existing 1-Hz-bin metric.

| Variant | Rest fingertip amplitude ratio | Movement fingertip frequency MAE (Hz) |
| --- | ---: | ---: |
| A: Fused, frozen encoder | 13.90 | 6.95 |
| B: Fused joint | 13.40 | 6.96 |
| C: Joint + continuous | 13.82 | 7.00 |
| D: Continuous + auxiliary | 13.11 | 6.95 |
| Legacy hard-class flow | 13.90 | 6.96 |

A lower mean pose MSE does not by itself establish realistic motion timing. These diagnostics still show substantial rest jitter and frequency error; waveform realism remains a limitation.

## Artifacts

`selected_model.pt` is chosen by validation: continuous_aux, seed 2, epoch 10.

![Comparison](comparison.png)

![Controls](eeg_controls.png)

![Learning](learning_curves.png)

![Motion trajectories](motion_trajectories.png)

Each evaluated run includes a complete model, training history, gradient/update checks, per-class and per-participant metrics, and all standardized test predictions. Best-of-K uses the target to select a draw and is not available at inference. Normalize exported xyzw quaternions before rendering.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m motion_generation.joint_fusion_experiment --resume
.\.venv\Scripts\python.exe -m motion_generation.joint_sample --checkpoint runs/motion-joint-fusion/selected_model.pt --out runs/motion-joint-fusion/sample.npz
```

Use a new output directory for a fresh run. Resume requires unchanged sources, input hashes, configuration and dependency versions, and reuses completed jobs. Incomplete jobs restart.

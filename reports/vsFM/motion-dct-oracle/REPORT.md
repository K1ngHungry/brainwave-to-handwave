# Label-only DCT generator: validation pilot

Selected neural variant: **spectral_schedule**, epoch 35, seed 0. New-DCT neural fingertip realism gate: **PASS**. Recommended neural pipeline: **spectral_schedule**, gate **PASS**. The recommendation compares the new DCT candidate with the fixed-filter previous neural flow, using the same validation criteria.

This experiment uses true action labels only. It does not evaluate EEG decoding or provide an end-to-end EEG result. Training uses repetitions 1–5; selection and the results below use repetition 6. Test repetitions 7–8 are not evaluated in this pilot. These validation outcomes are for model development, not independent confirmation.

## Design

An orthonormal DCT-II retains 12 of 30 coefficients. Coefficient mean/scale and temporal targets are fitted on training motion only. The flow generates standardized DCT coefficients, decoded to 30 frames. Its attention/time/condition trunk is transferred; coordinate input/output layers and frequency-token positions are reinitialized. The original comparison is the previous flow using true labels and its EEG-dependent latent fixed to zero.

The spectral variants apply constraints to genuine rollouts starting from noise. A frozen motion CNN supplies action supervision; the scoring logistic classifier is independent. Amplitude targets are training-only mean log physical fingertip amplitudes. Spectral targets are class means of per-window normalized, non-DC fingertip power. Spectrum matching is used for executed movements; rest is controlled by amplitude. A small quaternion-unit-norm penalty is also applied.

The fixed variant uses 4-step auxiliary rollouts. The scheduled variant uses 4, then 8, then 20 steps; the selection sampler always uses the fixed evaluation step count. Base corruption noise and minibatches are paired; auxiliary noise has a separate generator.

The Gaussian reference fits a class-conditional correlated Gaussian in DCT coordinates, with correlation shrinkage and class-specific coefficient scales. It is a statistical generator, not a neural training result. It checks whether learned models outperform simple training-set distribution statistics. Output filtering is a separate no-training control.

## Selection and stage gate

The gate requires movement macro ≥95%, four-class macro ≥90%, rest fingertip amplitude ratio in [0.5,2], every movement fingertip amplitude ratio in [0.5,2], and movement fingertip frequency MAE <2 Hz. The ratios are generated/measured temporal amplitude. Eligible models are ranked by frequency/amplitude error, then pose MSE. If none passes, the best diagnostic candidate is exported and explicitly marked as not passing.

Pose MSE is secondary: a class label does not specify the participant, absolute pose or movement phase of a particular validation clip. Waveform matching is not expected from class-only generation. The gate concerns fingertip motion; palm orientation metrics remain in the full JSON and require separate assessment before claiming fully realistic hand motion.

## Validation comparison

| Variant | Movement macro | Four-class macro | Rest amplitude ratio | Frequency MAE (Hz) | Mean MSE | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Previous flow | 99.26% | 92.69% | 3.039 | 6.954 | 1.5798 | no |
| Output filtering | 99.07% | 99.28% | 1.856 | 1.921 | 1.4148 | PASS |
| Gaussian reference | 99.54% | 98.08% | 1.689 | 0.225 | 1.8533 | PASS |
| DCT flow | 87.04% | 85.04% | 5.950 | 0.299 | 2.2203 | no |
| DCT + constraints (4) | 96.30% | 96.81% | 2.253 | 0.239 | 1.8017 | no |
| DCT + constraints (4→20) | 98.80% | 99.07% | 0.981 | 0.235 | 1.6849 | PASS |

The projected-real-motion diagnostic (not a generator) has movement macro 97.41% and projection MSE 0.003973.

## Sampling-step sensitivity

| Model | Steps | Movement macro | Rest amplitude ratio | Frequency MAE (Hz) |
| --- | ---: | ---: | ---: | ---: |
| Previous flow | 4 | 99.35% | 1.283 | 6.831 |
| Selected DCT | 4 | 99.81% | 2.621 | 0.220 |
| Previous flow | 20 | 99.26% | 3.039 | 6.954 |
| Selected DCT | 20 | 98.80% | 0.981 | 0.235 |
| Previous flow | 100 | 98.89% | 3.307 | 6.917 |
| Selected DCT | 100 | 95.93% | 1.298 | 0.243 |

## Artifacts

![Comparison](comparison.png)

![Learning curves](learning_curves.png)

![Motion examples](motion_examples.png)

`selected_model.pt` is the validation-selected neural model; `recommended_generator.pt` is the usable neural pipeline (possibly the previous flow plus fixed DCT projection). `filtered_generator.pt` and `gaussian_generator.pt` are standalone references. The Gaussian is statistical and is not presented as neural learning. Full metrics, representation loss, normalization, source/input hashes, epoch histories and validation predictions are retained. Normalize exported xyzw quaternions before rendering.

```powershell
.\.venv\Scripts\python.exe -m motion_generation.dct_oracle_experiment --resume
.\.venv\Scripts\python.exe -m motion_generation.dct_oracle_sample
```

# Pinned team-final reproduction and motion audit

Jacob source: `4a807df5ba3a2675ef34c47fd38dfba96e212f51`. The source is isolated and unmodified. The models here are independently retrained because the original final weights were unavailable.

## Audit outcome

Across three independently retrained models, test four-class motion consistency is 96.92 ± 0.73% with true class and subject, 36.77 ± 0.75% with the decoded EEG belief and subject, and 24.76% with subject alone (25% four-class chance). The true-label oracle passes the locked extended quality gate in 2/3 test seeds. Together with the EEG reproduction, this supports condition decoding as the main measured limitation of this fixed pipeline. It does not show that EEG has no information, that no better decoder can exist, or that joint learning improves this model. The oracle score measures generation given the correct label, not EEG recognition.

## EEG result: independently reproduced

All accuracies below are class-balanced. The original four classes are retained. Train: repetitions 1–5; test: 7–8; repetition 6 is the temporal gap. The same participants occur in training and test. Bands, regularization, and splits are fixed from the source. No action classes were merged or removed.

| Test decoder | Rest / movement | Three actions | Four conditions |
| --- | ---: | ---: | ---: |
| EEG belief | 79.38% | 42.72% | 45.86% |
| EEG two-stage | 74.62% | 45.36% | 46.70% |
| Real hand motion | 99.43% | 97.84% | 98.20% |
| No-EEG random walk, eight seeds | 49.71% | 31.09% | 24.03% |
| Chance | 50.00% | 33.33% | 25.00% |

The EEG numbers reproduce the report at its displayed precision. This supports useful movement/rest information and weak action information, not an assertion that EEG contains no information. No-signal random-walk features remain near chance under the gap protocol.

| Test decoder | Three-action whole-trial bootstrap 95% interval |
| --- | ---: |
| EEG belief | 34.14%–51.76% |
| EEG two-stage | 37.11%–54.28% |

Uncertainty resamples whole cued trials (115 test trials), not overlapping individual windows. The development gap-CV two-stage three-action accuracy is 42.90%. These intervals describe the current within-participant protocol; they do not establish unseen-participant performance.

![EEG accuracies and uncertainty](eeg_decoding.png)
![EEG confusion matrices](eeg_confusion.png)

## Generator audit

The locked protocol uses three training seeds, 45,000 diffusion optimizer steps, the upstream EMA and validation denoising-loss selection, 50 DDIM sampling steps, ten draws per window, and guidance 1. True-label, decoded-EEG, and subject-only conditions use paired sampling seeds. Real-clip references draw exclusively from training repetitions. No quality metric or test result selects hyperparameters.

### val

| Input / reference | Seeds | Movement macro | Four-class macro | Pose MSE | Rest fingertip amplitude ratio | Frequency MAE (Hz) | Extended gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| True class + subject | [0, 1, 2] | 95.65 ± 1.08% | 96.74 ± 0.81% | 0.9928 | 1.068 | 0.189 | [True, True, False] |
| EEG belief + subject | [0, 1, 2] | 24.96 ± 0.96% | 34.96 ± 0.84% | 1.3663 | 11.820 | 0.205 | [False, False, False] |
| Subject only | [0, 1, 2] | 17.21 ± 1.11% | 25.38 ± 0.16% | 1.3309 | 15.886 | 0.210 | [False, False, False] |
| Real train: subject + class | reference | 99.11% | 99.31% | 1.0687 | 0.887 | 0.141 | True |
| Real train: subject | reference | 17.56% | 23.98% | 1.5271 | 20.974 | 0.526 | False |

Values are mean ± sample standard deviation over the available independent training seeds; they are not independent test datasets. The extended gate is intended for the true-label oracle; EEG and subject-only controls need not pass it.

| Oracle seed | Fingertip amplitude ratios: rest / open-close / wrist / tapping | Palm amplitude ratios | Diversity ratios | Failed checks |
| --- | --- | --- | --- | --- |
| 0 | 1.00 / 0.97 / 0.81 / 0.75 | 1.15 / 0.94 / 0.92 / 0.73 | 0.88 / 0.88 / 1.04 / 0.76 | none |
| 1 | 1.07 / 0.97 / 0.79 / 0.71 | 1.19 / 0.91 / 0.94 / 0.74 | 0.86 / 0.86 / 1.00 / 0.75 | none |
| 2 | 1.13 / 0.96 / 0.79 / 0.74 | 1.52 / 0.93 / 0.89 / 0.77 | 0.89 / 0.87 / 1.06 / 0.78 | movement_class |

A separate descriptive check holds subject and class fixed, so between-person pose variation cannot hide a collapse within each condition. These extra diagnostics do not change the pre-locked pass/fail gate. Each number below is the median over subject/class groups; raw values are in the conditional-diversity CSV. Within-input draw variance is compared with real same-subject/class across-clip variance (ten draws have finite-sample bias).

| Oracle / reference | Conditional pooled diversity ratio | Within-input draw diversity ratio |
| --- | ---: | ---: |
| real_train_same_subject_class | 1.254 | 1.172 |
| seed0_true_label_and_subject | 1.062 | 0.982 |
| seed1_true_label_and_subject | 1.030 | 0.933 |
| seed2_true_label_and_subject | 1.009 | 0.953 |

![Generator quality](generator_val_quality.png)

Fixed-selection animations use the median measured amplitude per class, seed 0, and the first two generated draws. They render five palm-to-fingertip vectors and palm orientation, with palm translation fixed. They do not show a fully articulated hand. Generated and measured phases are not expected to align.

- `val_rest.gif` (local artifact; regenerate with the scripts)
- `val_open_close.gif` (local artifact; regenerate with the scripts)
- `val_wrist_rotation.gif` (local artifact; regenerate with the scripts)
- `val_finger_tapping.gif` (local artifact; regenerate with the scripts)

### test

| Input / reference | Seeds | Movement macro | Four-class macro | Pose MSE | Rest fingertip amplitude ratio | Frequency MAE (Hz) | Extended gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| True class + subject | [0, 1, 2] | 95.90 ± 0.98% | 96.92 ± 0.73% | 1.0640 | 0.934 | 0.164 | [True, True, False] |
| EEG belief + subject | [0, 1, 2] | 26.61 ± 1.06% | 36.77 ± 0.75% | 1.4284 | 9.092 | 0.183 | [False, False, False] |
| Subject only | [0, 1, 2] | 16.59 ± 0.49% | 24.76 ± 0.49% | 1.3970 | 14.264 | 0.190 | [False, False, False] |
| Real train: subject + class | reference | 98.82% | 99.10% | 1.1358 | 0.787 | 0.131 | True |
| Real train: subject | reference | 18.77% | 25.12% | 1.5779 | 18.050 | 0.454 | False |

Values are mean ± sample standard deviation over the available independent training seeds; they are not independent test datasets. The extended gate is intended for the true-label oracle; EEG and subject-only controls need not pass it.

| Oracle seed | Fingertip amplitude ratios: rest / open-close / wrist / tapping | Palm amplitude ratios | Diversity ratios | Failed checks |
| --- | --- | --- | --- | --- |
| 0 | 0.87 / 0.93 / 0.94 / 0.67 | 1.19 / 0.89 / 0.88 / 0.66 | 0.90 / 0.89 / 1.17 / 0.73 | none |
| 1 | 0.93 / 0.91 / 0.95 / 0.65 | 1.25 / 0.88 / 0.90 / 0.66 | 0.89 / 0.85 / 1.12 / 0.73 | none |
| 2 | 1.00 / 0.91 / 0.93 / 0.70 | 1.59 / 0.89 / 0.85 / 0.71 | 0.88 / 0.86 / 1.18 / 0.76 | movement_class |

A separate descriptive check holds subject and class fixed, so between-person pose variation cannot hide a collapse within each condition. These extra diagnostics do not change the pre-locked pass/fail gate. Each number below is the median over subject/class groups; raw values are in the conditional-diversity CSV. Within-input draw variance is compared with real same-subject/class across-clip variance (ten draws have finite-sample bias).

| Oracle / reference | Conditional pooled diversity ratio | Within-input draw diversity ratio |
| --- | ---: | ---: |
| real_train_same_subject_class | 1.043 | 0.954 |
| seed0_true_label_and_subject | 0.918 | 0.827 |
| seed1_true_label_and_subject | 0.889 | 0.797 |
| seed2_true_label_and_subject | 0.902 | 0.839 |

![Generator quality](generator_test_quality.png)

Fixed-selection animations use the median measured amplitude per class, seed 0, and the first two generated draws. They render five palm-to-fingertip vectors and palm orientation, with palm translation fixed. They do not show a fully articulated hand. Generated and measured phases are not expected to align.

- `test_rest.gif` (local artifact; regenerate with the scripts)
- `test_open_close.gif` (local artifact; regenerate with the scripts)
- `test_wrist_rotation.gif` (local artifact; regenerate with the scripts)
- `test_finger_tapping.gif` (local artifact; regenerate with the scripts)

## Interpretation and relationship to local work

Oracle task consistency is a label-to-motion result and must never be reported as EEG decoding accuracy. A high oracle class score only establishes that generated clips look class-consistent to the independent real-train motion classifier. Amplitude, frequency, palm orientation, diversity, and visual artifacts must be considered separately.

The generated-motion movement macro uses a four-way motion classifier on movement windows, allowing a rest prediction. The EEG three-action metric chooses only among movement types. These are different scoring questions. Sampling labels from a soft EEG belief also differs from taking the EEG classifier's most likely label.

The pre-existing local joint-learning ablations investigate whether generator losses improve the encoder. They use different EEG features, condition inputs, generator architectures, and sampling settings; their scores are not a controlled comparison against this branch. The local DCT covariance prior is label-only and has no subject token; its selected epoch was zero, so its strong prior-matching result is not a demonstrated neural-learning gain. Those historical results remain documented in their own run reports.

The generator gates are heuristic: movement macro ≥95%, four-class macro ≥90%, each class's fingertip and palm amplitude and fingertip diversity ratios in [0.5, 2], and mean movement fingertip/palm frequency error <2 Hz. One-second clips have 1 Hz frequency resolution. Passing does not prove anatomical realism or exact phase reconstruction.

The team's test set has already informed earlier exploration. This is a reproducibility audit, not a fresh confirmatory test. A clean claim about generalization would need new recordings or a separately locked participant/session split.

## Reproduce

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

Inputs, package versions, and source hashes are in `manifest.json`. Per-model training settings and checkpoint hashes are preserved in each retrained run. Machine-readable tables are `per_model_metrics.csv` and `per_class_metrics.csv`. The pinned worktree must stay at the specified clean commit. Existing trained checkpoints are protected against accidental overwrite.

# Strong-generator inference and joint-learning follow-up

## Fixed inference comparison

Three existing generators were held fixed. Validation selected argmax before the historical test comparison. Only categorical label selection changes; within-class motion draws remain stochastic.

| Historical test policy | Four-class motion consistency | Rest false movement | Rest amplitude ratio |
| --- | ---: | ---: | ---: |
| sample | 36.77 ± 0.75% | 32.78% | 9.092 |
| argmax | 45.31 ± 0.16% | 10.38% | 3.061 |

This is an inference-policy effect, not an EEG-learning or joint-learning gain. The benefit is largely improved rest handling. Validation movement macro changes from 24.96% to 24.40%; the action problem remains. [Full comparison and paired intervals](inference/REPORT.md).

## Controlled joint protocol

Train repetitions 1–4, exclude 5 as a temporal gap, validate on 6. Repetitions 7–8 are absent from joint training and model selection. Generator pretraining and actual input/motion normalization follow this split. The encoder consumes 192 log-power features covering six bands in 1–45 Hz, with a trainable per-subject two-stage linear decoder and zero-initialized shared nonlinear residual. Legacy 8–30 Hz waveform arrays retained for upstream archive shape checks are never supplied to the learned models.

| Arm | Encoder supervision | Generator |
| --- | --- | --- |
| A | Classification | Frozen |
| B | Classification + generation loss | Frozen, with gradients through to encoder |
| C | Classification + generation loss | Joint updates plus true-label generation anchor |

All arms share the same warmed encoder, 45,000-step pretrained generator, training budget, minibatches, and evaluation noise within each seed. Categorical choices use one-hot forward / relaxed backward gradients, with a separate RNG. Primary selection maximizes pure-three-action EEG balanced accuracy while guarding four-class and rest/movement accuracy. C also guards oracle physical quality and class consistency. Epoch zero is eligible.

The pilot expansion screen requires at least +2 percentage points in EEG three-action accuracy for B or C over A, four-class and rest/movement no more than 1 point below A, and generator quality retained. This is a development screen, not statistical significance.

## Development validation results

| Arm | EEG three actions | EEG four classes | EEG rest / movement | Generated four-class consistency | Oracle four-class consistency |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 40.00% | 42.30% | 73.86% | 41.50% | 96.63% |
| B | 39.63% | 42.02% | 73.86% | 41.22% | 96.63% |
| C | 39.63% | 41.71% | 74.15% | 40.78% | 96.63% |

EEG three-action accuracy chooses only among movement types; generated-motion consistency uses a four-way motion classifier. These are different endpoints. The earlier inference comparison uses a different split and is not a controlled comparison against this table. All joint results here are development validation.

- B minus A EEG actions: paired participant-bootstrap 95% interval -1.11 to +0.00 percentage points.
- C minus A EEG actions: paired participant-bootstrap 95% interval -3.70 to +3.33 percentage points.

No pilot arm meets the predeclared expansion screen. Three-seed expansion was not run. This pilot establishes no reliable joint-learning gain; it does not establish that every joint method fails.

## Reusable model

Recommended arm: **A**, fixed seed 0. The classification baseline A remains the default unless three-seed evidence meets the declared effect, interval and endpoint criteria. This avoids promoting a joint model from one favorable pilot seed. `recommended_model.pt` (local artifact; regenerate with the scripts) and [selection record](recommendation.json).

The sampler reads only six-band EEG features and participant IDs, with no target motion or true labels:

```powershell
.\.venv\Scripts\python.exe tools/sample_strong_joint.py --power runs/motion-joint-strong/demonstration_eeg.npz --rows 0 1 2 3 --out runs/motion-joint-strong/joint_sample.npz
```

## Selection and EEG controls

- Seed 0 A: selected epoch 5; matched generation 41.50%, shuffled within participant 25.04%, subject only 25.28%.
- Seed 0 B: selected epoch 5; matched generation 41.22%, shuffled within participant 25.04%, subject only 25.28%.
- Seed 0 C: selected epoch 0; matched generation 40.78%, shuffled within participant 25.19%, subject only 25.28%.

An additional descriptive diagnostic holds participant and class fixed, preventing between-person pose differences from hiding collapse. Values below are median ratios over participant/class groups in standardized fingertip features. They do not change the predeclared selection gates. Full groups are saved in conditional_diversity.csv.

| Arm | Oracle pooled conditional diversity / real | Within-input draw diversity / real conditional variance |
| --- | ---: | ---: |
| A | 0.967 | 0.896 |
| B | 0.967 | 0.896 |
| C | 0.967 | 0.896 |

Generation-only gradient checks are saved in each seed's initial.json. A/B must leave G unchanged; C must update G during training. A selected epoch zero is reported as a no-gain outcome. Model checkpoints and encoder/motion predictions are saved under pilot/seed-N/A, B, C. Protocol files preserve input, source and code hashes.

C's selected epoch is zero: joint training took place, but its updated checkpoints did not meet the combined selection requirements. A higher unconstrained action score is not counted when rest/movement accuracy or generator class consistency falls below its guard. The selected C model therefore does not demonstrate a learned benefit.

![Validation comparisons](joint_validation.png)

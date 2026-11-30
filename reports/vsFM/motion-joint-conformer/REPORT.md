# Conformer + motion flow joint learning

EEG → pretrained Conformer → LayerNorm + four-class linear head → softmax → motion flow.

The frozen and joint+CE models have the same objectives. Only encoder updates differ. The no-CE joint model is an ablation. Encoder dropout and running statistics stay in eval mode in every variant; encoder parameters still receive gradients in joint variants.

Common CE weight: 0.1. Seeds: [0, 1, 2]. Training epochs: 60; head warmup: 40. Encoder LR: 1e-05; head/flow LR: 0.0003.

Train: repetitions 1–5; validation: repetition 6; test: repetitions 7–8. Pretrained encoder and flow weights are fixed across downstream seeds. Seeds quantify head/fine-tuning variation, not full pretraining variation. This is within-participant generalization, not unseen-participant evaluation.

Both frozen and joint models receive the same CE-weight search on the first seed. The common weight maximizes their average validation macro accuracy. Checkpoints maximize validation generated-motion macro accuracy, breaking ties by mean MSE. Epoch zero is eligible. All fitting and selection finish before test sampling.

Test sampling: 10 draws/window, 20 midpoint steps, fixed evaluation seed 100. Shuffling is within participant with no fixed pairs. No EEG uses the learned null condition, trained with 10% condition dropout. The scoring classifier is fit only to measured training motion and never supplies training gradients.

## Test results

Mean ± sample SD across downstream training seeds.

| Model | Four-condition macro | Three-movement macro | Mean MSE | Best-of-K MSE |
| --- | ---: | ---: | ---: | ---: |
| Frozen encoder + CE | 25.48 ± 0.22% | 32.33 ± 1.66% | 1.95 ± 0.11 | 1.02 ± 0.03 |
| Joint + CE | 27.93 ± 0.56% | 32.53 ± 0.59% | 1.96 ± 0.02 | 1.03 ± 0.01 |
| Joint, no CE | 25.72 ± 0.02% | 32.41 ± 1.58% | 1.92 ± 0.11 | 1.02 ± 0.02 |

Joint+CE minus frozen: four-condition macro +2.44 pp; three-movement macro +0.20 pp; mean MSE +0.0068. The participant-bootstrap interval supports a positive four-condition macro gain in this evaluation.

Per-condition task recall, averaged over downstream seeds:

| Model | Rest | Open/close | Wrist rotation | Finger tapping |
| --- | ---: | ---: | ---: | ---: |
| Frozen encoder + CE | 4.94% | 24.83% | 35.39% | 36.77% |
| Joint + CE | 14.11% | 26.98% | 37.52% | 33.10% |
| Joint, no CE | 5.64% | 25.00% | 34.61% | 37.61% |

Historical Conformer + fused sklearn decoder + hard-action flow: four-condition macro 29.86%, three-movement macro 36.24%, mean MSE 1.9320. This is context, not the controlled frozen baseline: it also uses band-power/spatial EEG descriptors and different sampling noise. The controlled comparison above isolates unfreezing the encoder within the same Conformer-only soft-condition architecture.

## Paired differences from frozen encoder

- Joint + CE: +2.44 percentage points; paired participant-bootstrap 95% interval [+1.41, +3.54] pp.
- Joint, no CE: +0.23 percentage points; paired participant-bootstrap 95% interval [-0.12, +0.67] pp.

Intervals resample participants, keeping overlapping windows together, and average over the fixed training seeds. A wide interval including zero does not establish a reliable gain.

## EEG controls

| Model | Matched macro | Shuffled macro | No-EEG macro | Matched − shuffled |
| --- | ---: | ---: | ---: | ---: |
| Frozen encoder + CE | 25.48% | 24.29% | 24.63% | +1.20 pp |
| Joint + CE | 27.93% | 25.11% | 24.49% | +2.82 pp |
| Joint, no CE | 25.72% | 24.25% | 24.56% | +1.46 pp |

## Saved model and figures

`selected_model.pt` was selected by validation: joint, seed 0, epoch 60.

![Test comparison](comparison.png)

![EEG controls](eeg_controls.png)

![Learning curves](learning_curves.png)

![Motion examples](motion_trajectories.png)

Each evaluated run also contains its complete checkpoint, epoch history, full per-class/participant metrics, and standardized predictions (all test windows/draws), with motion normalization statistics for conversion back to physical units. Best-of-K uses the real target to pick a draw and is not an inference-time selection rule.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m motion_generation.joint_learning --resume
.\.venv\Scripts\python.exe -m motion_generation.joint_sample
```

Use a fresh `--out` directory for a new run. Exact configuration, input hashes, library versions and the training source hash are in `config.json`. Resume refuses mismatches.

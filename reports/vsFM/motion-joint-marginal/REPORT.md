# Fixed-gate action learning and enumerated generative supervision

## Scope and result

All results are development validation: train repetitions 1–4, temporal gap 5, validate on 6. No historical test rows are used. All three fine-tuning seeds share one previously trained encoder/generator initialization. These are not three independent pretraining runs or three independent validation sets.

The pilot's predeclared joint-over-H0 expansion screen did not pass. The fixed-gate CE baseline improved over the starting checkpoint, prompting exploratory replication of all four arms with two further seeds. This replication decision followed inspection of the pilot; it must not be described as a predeclared confirmatory experiment.

## Methods

The rest/movement decision is produced by the frozen starting encoder, without true labels at inference. Only the action decoder is fine-tuned. This prevents action updates from changing EEG rest/movement decisions. The original four-class decision is preserved at initialization.

| Arm | Method |
| --- | --- |
| H0 | Fixed gate + action CE |
| H1 | Enumerated energy |
| H2 | Energy + gradient projection |
| H3 | Projected + joint G adapter |

H1/H2/H3 enumerate all three movement conditions with identical noise per clip, using a log-sum-exp mixture of denoising compatibility energies. Our x0-plus-velocity loss is a heuristic energy; this is not an exact diffusion log-likelihood. The approach is inspired by [Diffusion Classifier](https://arxiv.org/abs/2303.16203), adapted here to paired EEG/motion training.

H2/H3 remove auxiliary components opposing the classification gradient and cap the auxiliary norm at 25% of the CE gradient. This is an asymmetric primary-task adaptation of [gradient surgery](https://arxiv.org/abs/2001.06782), not the full original PCGrad procedure and not a guarantee of validation improvement. H3 trains only bounded action-condition offsets; temporal weights and subject embeddings stay fixed. Offsets preserve rest and no-EEG embeddings algebraically, with floating-point tolerance after folding. True-label anchoring and reference-output retention further constrain the generator.

The noise interval and temperature are selected solely from 240 training motion windows; all arms and seeds share that calibration. High motion-teacher classification accuracy is not EEG classification accuracy.

## Three-seed development comparison

| Arm | EEG three actions | EEG four classes | EEG rest/movement | EEG-generated four-class consistency | Oracle four-class consistency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting fixed checkpoint | 40.00% | 42.30% | 73.86% | 41.58% | reference |
| H0 | 42.96 ± 0.00% | 43.41 ± 0.00% | 73.86 ± 0.00% | 42.70 ± 0.11% | 96.60 ± 0.12% |
| H1 | 42.59 ± 0.00% | 43.13 ± 0.00% | 73.86 ± 0.00% | 42.48 ± 0.17% | 96.60 ± 0.12% |
| H2 | 42.59 ± 0.00% | 43.13 ± 0.00% | 73.86 ± 0.00% | 42.48 ± 0.17% | 96.60 ± 0.12% |
| H3 | 42.59 ± 0.00% | 43.13 ± 0.00% | 73.86 ± 0.00% | 42.48 ± 0.17% | 96.58 ± 0.12% |

## Paired uncertainty

Intervals resample participants and preserve overlapping windows, averaging the fixed downstream seeds. They describe selected development predictions and are exploratory, not fresh confirmation.

- H0 minus initial, actions: +2.96 pp, 95% interval [-0.37, +7.41] pp.
- H0 minus initial, generation: +1.12 pp, 95% interval [-1.16, +3.83] pp.
- H1 minus H0, actions: -0.37 pp, 95% interval [-1.60, +0.99] pp.
- H2 minus H0, actions: -0.37 pp, 95% interval [-1.60, +0.99] pp.
- H3 minus H0, actions: -0.37 pp, 95% interval [-1.60, +0.99] pp.

The fixed-gate action-only candidate gains 2.96 EEG action points and 1.12 generated-consistency points on this validation set. Both participant-bootstrap intervals include zero. It is a useful development candidate, not a confirmed generalization gain. None of the three generative-supervision arms beats H0; joint adaptation retains generator quality but supplies no extra EEG gain.

The logged checkpoint epochs have zero mean gradient-conflict rate under the enumerated objective. This explains why projection does not change the selected H1/H2 results. These logs do not record every intermediate epoch.


## Interpretation and candidate

The best development candidate is **H0**, exported at fixed seed 0. The improvement over the starting checkpoint must be separated from a joint-learning benefit: a generative-supervision arm must beat H0 to support the latter. Identical rounded accuracies across seeds do not mean the weights or probabilities are identical, nor do they eliminate uncertainty from the small validation cohort.

`recommended_model.pt` (local artifact; regenerate with the scripts), [per-seed table](validation.csv), [training-only calibration](calibration.json). Older run results and checkpoints remain separate.

```powershell
.\.venv\Scripts\python.exe tools/sample_strong_joint.py --checkpoint runs/motion-joint-marginal/recommended_model.pt --power runs/motion-joint-marginal/demonstration_eeg.npz --rows 0 1 2 3 --out runs/motion-joint-marginal/sample.npz
```

The demonstration includes EEG features and subject IDs only. True labels were used only to select one validation example per class for coverage, and are not fed to the model. Normalize generated raw xyzw quaternions before rendering.

The pilot source snapshot is archived under source_snapshot/seed0. The only trainer change before replication detached a scalar diagnostic to suppress a PyTorch warning; the objective and optimization were unchanged.

![Development comparison](comparison.png)

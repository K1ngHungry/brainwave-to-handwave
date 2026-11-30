# Motor-imagery pretrained MIRepNet: one-second transfer pilot

This is an exploratory within-participant development comparison. Train repetitions 1–4, exclude repetition 5, validate on 6. No test repetitions 7–8 were extracted, trained on, or used for selection. This validation cohort has been reused in previous work; the results are not independent confirmation or unseen-participant performance.

## Model and provenance

[Official MIRepNet code](https://github.com/staraink/MIRepNet), [official checkpoint](https://huggingface.co/starself/MIRepNet), [Braindecode conversion](https://huggingface.co/braindecode/mirepnet-pretrained). The model is specifically pretrained on motor imagery. All retained converted backbone tensors match the official checkpoint exactly; the source SHA-256 is `432288958007e344a5a84a9ffe9d0e5e5c0cb616aef86c85522375a3f4da9aaf`. The original three-output head is discarded: its class semantics are not our three hand actions.

## Preprocessing and controlled comparison

Rebuilt actual 8–30 Hz waveforms from cleaned continuous FIFs, resampled 256→250 Hz; the old archive's x arrays are never used because their standardization included repetition 5. Dead channels are excluded before fitting per-participant Euclidean alignment on moving training windows only. Rank loss is regularized at 1e-6 of the top covariance eigenvalue. The released 45-channel 2D inverse-distance template is applied after alignment. Neither alignment nor feature scaling is refit on validation data. The previously produced continuous FIFs used whole-recording referencing/ICA; preprocessing independence is therefore inherited from that pipeline, not re-established as prospective acquisition here.

The source checkpoint used four-second windows. We keep the existing one-second examples for a matched comparison. The model accepts this length through token mean pooling, but duration shift may reduce transfer performance. Interpolated channels add no new measurements, and dead motor electrodes remain a limitation.

All methods use per-participant three-action heads initialized by training-only standardized logistic regression (C=.03). Partial adaptation unfreezes the final two Transformer blocks (1e-5); full adaptation unfreezes the backbone (1e-4). Head learning rate is 3e-4. Random and pretrained arms use identical schedules within each adaptation method. Thirty epochs per training arm, three fine-tuning seeds; validation balanced accuracy chooses the epoch, with lower CE breaking ties. Epoch zero is eligible. Backbone batch statistics remain frozen and dropout is disabled throughout. The previous EEG rest/movement gate remains fixed, and no generator is updated. The pretrained probes are deterministic duplicates across seeds, not three independent pretraining runs.

## Results

| Method | EEG three actions | EEG four classes with fixed gate | Selected epochs |
| --- | ---: | ---: | --- |
| random_probe | 32.84 ± 3.15% | 36.56 ± 2.01% | [0, 0, 0] |
| pretrained_probe | 30.37 ± 0.00% | 34.52 ± 0.00% | [0, 0, 0] |
| random_partial | 35.43 ± 1.07% | 38.04 ± 0.42% | [23, 9, 23] |
| pretrained_partial | 30.49 ± 0.21% | 34.62 ± 0.16% | [15, 9, 22] |
| random_full | 37.65 ± 0.86% | 39.25 ± 0.56% | [2, 29, 28] |
| pretrained_full | 33.46 ± 1.30% | 36.65 ± 0.16% | [29, 13, 23] |
| Previous H0 band-power candidate | 42.96% | 43.41% | previously selected |

Seed standard deviations do not measure dataset uncertainty. Paired percentile intervals below resample participants, keeping all overlapping windows together and averaging the fixed seeds. These intervals are conditional on development selection.

| Comparison | Difference in three-action accuracy | Paired participant 95% interval |
| --- | ---: | ---: |
| pretraining_probe | -2.47 pp | [-10.00, +3.58] pp |
| pretraining_partial | -4.94 pp | [-11.85, +1.36] pp |
| pretraining_full | -4.20 pp | [-11.36, +1.85] pp |
| partial_vs_probe | +0.12 pp | [-0.62, +0.99] pp |
| full_vs_probe | +3.09 pp | [+0.49, +5.56] pp |
| pretrained_full_vs_previous | -9.51 pp | [-17.41, -2.47] pp |

## Candidate and interpretation

The best pretrained development candidate is **pretrained_full**, exported at fixed seed 0 as `candidate_model.pt`. Its mean three-action accuracy is 33.46%, compared with 42.96% for the earlier H0 candidate. The previous default checkpoint is not overwritten. A pretrained model beating a random control is distinct from beating the band-power baseline, and a fine-tuning gain must be measured against the frozen pretrained probe. These results do not establish that every foundation model or the native four-second recipe behaves the same way.

## Reproduce

```powershell
.\.venv\Scripts\python.exe tools/fetch_mirepnet.py
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 0
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 1
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 2
.\.venv\Scripts\python.exe tools/mirepnet_report.py
.\.venv\Scripts\python.exe tools/sample_mirepnet.py --waveforms runs/foundation-mirepnet/demonstration_eeg.npz --out runs/foundation-mirepnet/sample.npz
```

Sampler input contains only prepared 45-channel, 250 Hz, one-second aligned EEG and participant IDs. It produces three-action probabilities and does not infer rest by itself. Demonstration labels were used only to choose one validation example per action and are absent from model inputs. The checkpoint also stores training-fitted alignment and channel maps for future integration.

![Development comparison](comparison.png)

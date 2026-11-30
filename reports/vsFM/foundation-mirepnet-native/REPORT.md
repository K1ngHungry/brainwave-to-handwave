# MIRepNet native four-second adaptation check

This exploratory follow-up was added after the one-second pilot showed weak transfer. It keeps the same within-participant development split: train repetitions 1–4, gap 5, validate on 6; no historical test rows. Three independent fine-tuning seeds share the released pretrained checkpoint and validation cohort. The validation set has been reused, so these are not confirmatory generalization results.

## What changed from the one-second pilot

The encoder receives native 4-second, 250 Hz, 45-template-channel EEG. Each four-second context contains the original target one-second example and stays entirely inside its own six-second cued rest/action block, using recorded event timing. No cross-label windows or concatenation of separate trials are used. Some contexts overlap or duplicate; uncertainty resamples participants with their complete windows. This is event-segmented offline classification, not a causal online decoder.

Actual waveforms are filtered continuously at 8–30 Hz, resampled and demeaned. Euclidean alignment and feature standardization are fitted on moving training examples only. Dead channels are excluded; official inverse-distance template interpolation follows alignment. The earlier whole-recording cleaning/ICA is inherited. The official and converted backbone tensor checks are identical to the [one-second experiment](../foundation-mirepnet/REPORT.md). The authors' published pretraining table lists BNCI2014002, PhysionetMI, Dreyer2023, Weibo2014, Zhou2016, Lee2019 and Cho2017, not MOVING; this is the published list rather than an independent audit of the checkpoint's training recordings. [Paper](https://arxiv.org/html/2507.20254v1#S3.T1).

The original output head is discarded; per-participant three-action heads are fitted on training-only standardized features with logistic C=.03. Full adaptation uses AdamW, backbone 1e-4/head 3e-4, batch 32, 15 epochs, gradient norm cap 1. Unlike the one-second pilot, native dropout is enabled and batch-normalization statistics are updated on training minibatches only. Random and pretrained full-adaptation arms have identical optimization budgets and minibatch/dropout seeds. Epoch selection maximizes validation balanced accuracy, breaks ties with CE, and includes epoch zero. The old rest/movement gate stays fixed. No generator is updated.

Two simple per-participant logistic controls use these exact four-second contexts: 1–8 Hz log-power (64 features), and six-band 1–45 Hz log-power (192 features). Both use train-only standardization and fixed C=.03. They help distinguish longer context from pretrained representation benefits; they are not the previous one-second H0 model.

## Development results

| Method | Three-action balanced accuracy | Selected epochs |
| --- | ---: | --- |
| random_probe | 29.38 ± 1.54% | [0, 0, 0] |
| pretrained_probe | 30.37 ± 0.00% | [0, 0, 0] |
| random_full | 38.40 ± 2.17% | [4, 6, 14] |
| pretrained_full | 41.60 ± 2.23% | [15, 12, 14] |
| low_frequency_power, same 4-second contexts | 31.11% | fixed logistic |
| all_band_power, same 4-second contexts | 31.48% | fixed logistic |
| Previous one-second H0 candidate, different input context | 42.96% | previously selected |

Standard deviations describe three training seeds, not dataset uncertainty. The frozen pretrained probe is deterministic across seeds.

| Paired comparison | Difference | Participant bootstrap 95% interval |
| --- | ---: | ---: |
| pretrained_full_minus_random_full | +3.21 pp | [-7.90, +13.83] pp |
| pretrained_full_minus_pretrained_probe | +11.23 pp | [-0.25, +23.46] pp |
| candidate_minus_matched_spectral_control | +10.12 pp | [-5.93, +26.91] pp |
| candidate_minus_previous_one_second_H0 | -1.36 pp | [-9.26, +5.19] pp |

## Candidate and limits

The best pretrained development candidate is **pretrained_full** at 41.60%. The strongest same-context spectral control is **all_band_power** at 31.48%. The previous one-second H0 candidate scores 42.96% on the same target validation rows, with different input context. `candidate_model.pt` exports fixed seed 0 for further inspection; it does not replace the previous default. A gain over a random network is different from a gain over the frozen pretrained probe or the spectral baseline. The four-second and one-second protocols also differ in context and training-mode handling; their difference is not a pure window-duration ablation. Failure here does not establish that EEG lacks action information or that all foundation models fail.

## Reproduce

```powershell
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 0
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 1
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 2
.\.venv\Scripts\python.exe tools/mirepnet_native_report.py
.\.venv\Scripts\python.exe tools/sample_mirepnet.py --checkpoint runs/foundation-mirepnet-native/candidate_model.pt --waveforms runs/foundation-mirepnet-native/demonstration_eeg.npz --out runs/foundation-mirepnet-native/sample.npz
```

The demonstration contains prepared EEG and participant IDs only. True labels are used only to select one example per action for coverage and are not fed to inference. The model produces three action probabilities; rest detection requires the separately retained EEG gate.

![Native-duration results](comparison.png)

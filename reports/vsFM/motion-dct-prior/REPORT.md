# Gaussian DCT prior with residual flow: validation follow-up

Selected epoch 0: **epoch zero: fitted Gaussian prior; no learned gain established**. Extended motion gate: **PASS**.

True class labels only; no EEG and no test evaluation. A fitted class-conditional Gaussian DCT prior preserves training-set covariance and pose diversity. An analytic Gaussian bridge reproduces that prior at initialization; a zero-initialized, small neural velocity residual is trained with flow matching. If learning harms validation diversity or realism, epoch zero remains eligible.

| Metric | Earlier DCT neural model | Selected prior/residual model |
| --- | ---: | ---: |
| Movement macro | 98.80% | 99.54% |
| Four-class macro | 99.07% | 98.08% |
| Rest fingertip amplitude ratio | 0.981 | 1.689 |
| Fingertip frequency MAE (Hz) | 0.235 | 0.225 |
| Rest palm orientation amplitude ratio | 2.405 | 1.502 |
| Mean pose MSE | 1.6849 | 1.8533 |

## Diversity and palm checks

Ratios compare generated and measured validation distributions. Diversity is the mean per-frame fingertip variance across independently generated clips of the same label, divided by real within-class variance. It detects collapse to a single class pose, even when each clip moves.

| Class | Across-sample diversity ratio | Palm temporal amplitude ratio |
| --- | ---: | ---: |
| rest | 0.883 | 1.502 |
| open_close | 0.921 | 1.067 |
| wrist_rotation | 1.079 | 0.966 |
| finger_tapping | 0.785 | 0.979 |

The extended gate requires the earlier fingertip criteria, diversity and palm amplitude ratios in [0.5,2] for every class, and mean movement palm frequency error below 2 Hz. It is still a one-seed validation development result, not evidence of EEG decoding or complete anatomical realism. MSE is secondary for label-only generation because subject and phase are unspecified.

Palm movement frequency MAE: 0.203 Hz.

The strong statistical prior is an explicit source of performance. A selected epoch zero means the correction network has not demonstrated a benefit. Do not attribute prior matching to neural learning.

[Earlier ablations and figures](../motion-dct-oracle/REPORT.md)

```powershell
.\.venv\Scripts\python.exe -m motion_generation.dct_oracle_sample --checkpoint runs/motion-dct-prior/selected_model.pt --out runs/motion-dct-prior/sample.npz
```

## Post-training sampling-noise check

Fixed selected weights and the same validation split; these are sampling seeds, not independent training seeds.

| Model | Noise seed | Movement macro | Rest fingertip amplitude ratio | Frequency MAE (Hz) | Extended gate |
| --- | ---: | ---: | ---: | ---: | --- |
| neural_dct | 100 | 98.80% | 0.981 | 0.235 | False |
| covariance_prior | 100 | 99.54% | 1.689 | 0.225 | True |
| neural_dct | 101 | 99.26% | 0.957 | 0.228 | False |
| covariance_prior | 101 | 99.54% | 1.682 | 0.218 | True |
| neural_dct | 102 | 99.44% | 1.013 | 0.238 | False |
| covariance_prior | 102 | 99.35% | 1.674 | 0.220 | True |

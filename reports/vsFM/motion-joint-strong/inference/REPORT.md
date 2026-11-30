# Fixed-generator inference comparison

Validation selected **argmax**. No encoder or generator weights changed.

Three fixed generators, paired starting noise, 50 DDIM steps, ten draws, guidance 1. The sample policy chooses a label independently for each draw from the EEG belief; argmax fixes the highest-probability class. Only the categorical choice changes; within-class motion remains stochastic.

## val

| Policy | Four-class motion consistency | Movement macro | Rest false movement | Rest amplitude ratio | Frequency MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| sample | 34.96 ± 0.84% | 24.96% | 35.06% | 11.820 | 0.205 Hz |
| argmax | 39.47 ± 0.13% | 24.40% | 15.30% | 5.890 | 0.191 Hz |

Paired four-class difference 95% participant-bootstrap interval: -0.79 to +10.00 percentage points.

## test

| Policy | Four-class motion consistency | Movement macro | Rest false movement | Rest amplitude ratio | Frequency MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| sample | 36.77 ± 0.75% | 26.61% | 32.78% | 9.092 | 0.183 Hz |
| argmax | 45.31 ± 0.16% | 30.53% | 10.38% | 3.061 | 0.172 Hz |

Paired four-class difference 95% participant-bootstrap interval: +4.96 to +12.05 percentage points.

The change is an inference-policy effect, not a learned EEG improvement or joint-learning gain. The historical test set was already inspected; it supplies exploratory replication, not fresh confirmation. Rest false movement measures classifier-recognized movement among truly resting windows, not physical jitter alone. This comparison uses the earlier train-1–5 models. The subsequent joint experiment has a separate stricter train-1–4 / gap-5 / val-6 split.

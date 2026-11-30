# vsFM: joint learning and motor foundation-model comparisons

This branch collects the local encoder/generator experiments, an independent
reproduction of the team's conditional generator, and a motor-imagery pretrained
MIRepNet transfer pilot. The question is whether joint supervision or pretrained
EEG representations improve the current EEG-to-hand-motion pipeline.

The best current three-action development candidate remains the fixed-gate,
classification-only H0 model at **42.96%**. Native-duration MIRepNet fine-tuning
reaches **41.60 ± 2.23%** across three downstream seeds. Its paired difference
from H0 is **−1.36 percentage points**, with participant-bootstrap 95% interval
**[−9.26, +5.19]**. Neither the latest joint variants nor MIRepNet establishes
a reliable additional improvement over this candidate.

## Main comparison

All scores below are EEG three-action balanced accuracy on development
repetition 6, after training on repetitions 1–4 and excluding repetition 5.
Historical test repetitions 7–8 are not used by these development comparisons.
Participants occur in both training and validation; this is not an unseen-person
evaluation. The validation cohort has been reused, so results remain exploratory.

| Method | Input and adaptation | Three-action score |
| --- | --- | ---: |
| Initial strong-generator baseline | One-second, six-band encoder | 40.00% |
| H0 classification candidate | Fixed rest/movement gate; action CE | **42.96%** |
| H1/H2/H3 generative supervision | Energy, projection, and joint G adapter | 42.59% |
| MIRepNet frozen probe | One-second, official motor-imagery pretrained backbone | 30.37% |
| MIRepNet partial fine-tuning | One-second, final two Transformer blocks | 30.49 ± 0.21% |
| MIRepNet full fine-tuning | One-second, backbone in evaluation mode | 33.46 ± 1.30% |
| MIRepNet frozen probe | Four-second native-duration context | 30.37% |
| Random initialization, full training | Same four-second adaptation recipe | 38.40 ± 2.17% |
| MIRepNet full fine-tuning | Four-second context; training dropout/BN | **41.60 ± 2.23%** |

The one- and four-second foundation recipes also differ in training-mode
handling; their difference is not a pure window-duration ablation. H0 uses a
different input representation and context from MIRepNet. Random-versus-pretrained
controls within each recipe share the architecture and optimization budget.
Standard deviations describe fine-tuning seeds, not dataset uncertainty.
All seeds share the corresponding pretrained initialization and validation set.

Native-duration MIRepNet minus random initialization is **+3.21 pp**
**[−7.90, +13.83]**. Fine-tuning minus the frozen pretrained probe is
**+11.23 pp [−0.25, +23.46]**. These point estimates motivate further evaluation,
but both intervals include zero. H0's own +2.96 pp improvement over its starting
checkpoint also has an interval including zero: **[−0.37, +7.41]**.

## What the work contributes

- A controlled investigation of joint training, including classification-only,
  frozen-generator and jointly adapted-generator comparisons, matched sampling
  noise, no-EEG/shuffled controls, and generator-quality checks.
- A real pretrained motor-imagery model comparison: official MIRepNet parameters
  are downloaded and checked against the converted backbone, its original class
  head is replaced, and preprocessing statistics are fitted on training data.
- Separation of EEG decoding, generated-motion class consistency, and physical
  motion quality. A high score for one is not a score for the others.
- A reusable evidence package: source, protocols, aggregate/per-seed tables,
  plots, uncertainty estimates and verification records, with runtime artifacts
  excluded from Git.

The independent historical audit reproduces EEG rest/movement accuracy of
**79.38%** and three-action scores of **42.72–45.36%**, versus three-class chance
of 33.33%. Three independently retrained generators achieve **96.92 ± 0.73%**
four-class motion consistency with true labels and participant IDs, versus
**36.77 ± 0.75%** with decoded EEG beliefs. This supports condition decoding as
the main measured limitation of that fixed pipeline; it does not establish that
EEG contains no useful information. The oracle's extended quality gate passes
in 2/3 test seeds, so class consistency alone should not be called complete
motion realism or exact trajectory reconstruction.

The fixed-generator argmax policy raises historical four-class generated-motion
consistency from **36.77% to 45.31%**, largely through rest handling. This is an
inference-policy effect, not an encoder-learning or joint-learning gain.

## How this relates to the team's interpretation

The evidence supports a bounded conclusion: under the current recordings and
evaluation settings, decoding the specific action is difficult, and the tested
joint-learning and foundation-model approaches have not supplied a reliable
extra gain over H0. It does not justify saying that EEG is useless, that the
observed score is an information ceiling, or that every foundation model fails.

Even a limited but reliable EEG signal could help select a user's intended broad
action while a generator supplies movement details. This is a practical motive
for improving the decoder, not a demonstrated intent-reading result. The present
labels describe prompted executed actions; freely chosen intentions and causal
online control require separate validation.

## Evidence and source map

| Role | Entry |
| --- | --- |
| Main fixed-gate/joint comparison | [Report](motion-joint-marginal/REPORT.md) |
| Strong-generator A/B/C pilot | [Report](motion-joint-strong/REPORT.md) |
| Inference-policy comparison | [Report](motion-joint-strong/inference/REPORT.md) |
| One-second MIRepNet pilot | [Report](foundation-mirepnet/REPORT.md) |
| Native-duration MIRepNet check | [Report](foundation-mirepnet-native/REPORT.md) |
| Independently retrained teammate audit | [Report](team-final-reproduction/artifacts/REPORT.md) |
| Earlier Conformer/flow joint experiment | [Historical appendix](motion-joint-conformer/REPORT.md) |
| Fused/continuous joint experiment | [Historical appendix](motion-joint-fusion/REPORT.md) |
| Label-only DCT generation | [Oracle appendix](motion-dct-oracle/REPORT.md) |
| DCT covariance prior/residual | [Prior appendix](motion-dct-prior/REPORT.md) |

The DCT prior selected epoch zero: its result is fitted-prior performance, not a
demonstrated benefit from neural residual learning. Historical generation scores
use different pipelines and endpoints and must not be ranked directly against
the main EEG action-decoding table.

See [upload scope](UPLOAD_MANIFEST.md), [reproduction dependencies](REPRODUCE.md),
[Chinese results and significance](RESULTS_ZH.md), and [draft PR description](PR_DESCRIPTION.md).

## Layout and attribution

`tools/` contains the joint, audit and foundation workflows. Earlier local
`motion_generation` experiments are retained under
`experiments/vsfm_legacy/motion_generation/` and launched through
`tools/run_vsfm_legacy.py`; the current main-branch generator code is preserved.
The teammate reproduction imports the clean pinned source at
`4a807df5ba3a2675ef34c47fd38dfba96e212f51` rather than silently changing its implementation.
This is a local extension and independent reproduction of shared team work,
not a claim of authorship over the underlying dataset, teammate models or MIRepNet.

MIRepNet sources: [official implementation](https://github.com/staraink/MIRepNet),
[official weights](https://huggingface.co/starself/MIRepNet),
[Braindecode conversion](https://huggingface.co/braindecode/mirepnet-pretrained).
Official checkpoint SHA-256:
`432288958007e344a5a84a9ffe9d0e5e5c0cb616aef86c85522375a3f4da9aaf`.
MOVING dataset provenance and download instructions remain in the repository's
main README (Mattei et al., 2024; Zenodo 12804784, CC BY 4.0).

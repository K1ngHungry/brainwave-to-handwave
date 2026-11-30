# Compare joint EEG learning with motor-imagery pretrained MIRepNet

The current EEG-to-motion pipeline generates class-consistent motion when given
true labels, but EEG action decoding remains weak. This branch adds controlled
joint-learning comparisons and a real MIRepNet pretrained transfer pilot to test
whether either approach improves the decoder.

The fixed-gate classification candidate reaches 42.96% three-action development
balanced accuracy; generative-supervision variants reach 42.59%. Native-duration
MIRepNet full fine-tuning reaches 41.60 ± 2.23% across three fine-tuning seeds,
versus 38.40 ± 2.17% for matched random initialization. Its difference from the
previous candidate is −1.36 pp (paired participant 95% interval −9.26 to +5.19),
so the previous default is retained.

The branch includes source, aggregate/per-seed results, protocol/provenance
records, plots and a dependency-ordered reproduction guide. Earlier local
generator interfaces are isolated in an archived package; main's generator
implementation is preserved. Raw data, learned weights and prediction archives
are excluded from the proposed changes.

Validation uses train repetitions 1–4, a gap at 5, and repetition 6 for model
selection. This reused within-participant development set is not a fresh test;
historical audit results are labeled separately. The foundation run's original
verification passed five invariant tests and reloaded 30 exported checkpoints.
Preparation checks for this branch are recorded in `preparation_checks.json`.

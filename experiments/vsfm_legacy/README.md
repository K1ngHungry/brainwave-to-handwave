# Isolated historical local experiments

This package preserves the working local Conformer/flow and DCT experimental interfaces. Supporting older `data`, `models`, `metrics`, `experiment` and guidance modules are retained for compatibility; they include shared team code and are not all new contributions. Main's `motion_generation` is unchanged.

Launch with `python tools/run_vsfm_legacy.py motion_generation.joint_learning` or another archived module, from the repository root. Retrain legacy prerequisite checkpoints before downstream runs; no model files are included here.

See [dependencies and commands](../../reports/vsFM/REPRODUCE.md) and [the main results](../../reports/vsFM/README.md).

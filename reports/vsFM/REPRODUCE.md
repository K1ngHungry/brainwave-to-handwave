# Reproduction dependencies

The checked-in reports are a snapshot of completed runs. Runtime outputs remain
under ignored `runs/`. Reports can be reviewed without downloading EEG or weights.
Full training requires the dataset and locally regenerated checkpoints described
below; copying only the foundation scripts is insufficient.

## Environment

The recorded MIRepNet runs used Python 3.12, Torch 2.14.0+cu130, Braindecode 2.0.0,
MNE 1.13.2, NumPy 2.5.2, SciPy 1.18.1 and scikit-learn 1.9.1 on an RTX 4080 Laptop.
See the archived foundation protocols for exact versions and hashes. The base
repository's `pyproject.toml` contains newer Torch/NumPy pins; the original run
is not claimed to have used those pins. `huggingface_hub` and `safetensors` are
also required for pretrained checkpoint downloads/loading. Install a Torch build
compatible with the machine's CUDA support; no environment or dependency lock
from another machine is included.

The commands below assume the existing project environment and repository root.
They retrain models and can take substantial time. No long training is performed
as part of preparing the branch.

## Shared inputs and pinned source

Follow the main repository README to obtain MOVING, run general EEG cleaning,
create the continuous 8–30 Hz files and paired EEG/motion windows. Then:

```powershell
.\.venv\Scripts\python.exe tools/setup_vsfm_sources.py
.\.venv\Scripts\python.exe -m motion_generation.band_power --out runs/team-final-reproduction/artifacts/band_power_midway.npz
.\.venv\Scripts\python.exe tools/reproduce_team_final.py baseline
```

`setup_vsfm_sources.py` creates a clean detached worktree of teammate commit
`4a807df5ba3a2675ef34c47fd38dfba96e212f51` under
`runs/team-final-reproduction/jacob-4a807df`. Audit/joint scripts check that pin
and import its package explicitly. The current main package can create the
band-power input; the reproduction itself remains pinned.

For the independent historical generator audit, additionally retrain seeds
0, 1, 2 with `tools/reproduce_team_final.py train --seed N`, then use
`tools/audit_team_generator.py` and `tools/team_final_report.py`. Those historical
audit outputs are separate from the strict development comparison below.

## Strict development generator and H0 prerequisites

```powershell
.\.venv\Scripts\python.exe tools/strong_joint_common.py
.\.venv\Scripts\python.exe tools/reproduce_team_final.py train --seed 0 --pairs runs/motion-joint-strong/development/pairs.npz --power runs/motion-joint-strong/development/band_power.npz --out runs/motion-joint-strong/pretrain
.\.venv\Scripts\python.exe tools/strong_joint_experiment.py --seed 0
.\.venv\Scripts\python.exe tools/marginal_joint_experiment.py --seed 0
.\.venv\Scripts\python.exe tools/marginal_joint_experiment.py --seed 1
.\.venv\Scripts\python.exe tools/marginal_joint_experiment.py --seed 2
.\.venv\Scripts\python.exe tools/marginal_joint_baseline.py
.\.venv\Scripts\python.exe tools/marginal_joint_report.py
```

This sequence creates the strict-development pairs and six-band power archive,
the A checkpoint, and the H0 checkpoint used as a fixed rest/movement gate by FM.
The original A/B/C pilot did not meet its expansion screen; its G pretraining
was not replicated three times. Later marginal/FM seeds are downstream seeds
sharing the appropriate initial checkpoints.

The strong report also reads inference-policy outputs from the historical
three-generator audit. If regenerating that full report, run
`tools/strong_inference.py` after the historical audit inputs are available.
The strong training checkpoint can be produced independently of that report.

## Foundation transfer

```powershell
.\.venv\Scripts\python.exe tools/fetch_mirepnet.py
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 0
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 1
.\.venv\Scripts\python.exe tools/finetune_mirepnet.py --seed 2
.\.venv\Scripts\python.exe tools/mirepnet_report.py
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 0
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 1
.\.venv\Scripts\python.exe tools/mirepnet_native.py --seed 2
.\.venv\Scripts\python.exe tools/mirepnet_native_report.py
```

Downloads are pinned to the official and converted MIRepNet revisions recorded
in the protocol. The official checksum and retained converted backbone tensors
are verified. No upstream model source or pretrained weights are vendored here.

The FM scripts rebuild waveforms from cleaned continuous FIFs. They never use
the legacy pair archive's `x`, whose original standardization included repetition
5. Alignment/scaling are fitted on moving training examples only. Whole-recording
cleaning/ICA is inherited from the pre-existing preprocessing pipeline.

Model samplers need their regenerated checkpoint and prepared EEG + participant
IDs. Recorded `.pt` and `.npz` paths in reports refer to local runtime files,
not files promised to be available from this Git branch.

## Earlier experiments

The pre-merge local package is archived at
`experiments/vsfm_legacy/motion_generation`. Its core interfaces differ from
current main, so use the wrapper:

```powershell
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.experiment train
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.compare_eeg_methods
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.compare_eeg_encoders
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_learning
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.joint_fusion_experiment
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_oracle_experiment
.\.venv\Scripts\python.exe tools/run_vsfm_legacy.py motion_generation.dct_prior
```

Legacy base training must first populate `runs/motion-midway-3label/models.pt`;
the archived package does not include a fallback copy of the main package's
tracked weight file. Never reuse an old-package checkpoint with main's new
model definitions merely because filenames match.

## Checks

Run the legacy test files through the wrapper in separate processes, and the
strong/marginal/FM test files with normal unittest discovery. Strong/marginal
tests require the clean pinned teammate source. The FM forward/gradient check
requires the downloaded converted pretrained weight file; the other FM checks
exercise alignment, channel mapping, cue boundaries and fixed gating.

Completed-run checkpoint reload verification is archived separately from the
preparation-time source/import/unit checks. Retraining under different library
versions may change numerical results. Existing locked protocol files reject
incompatible reruns instead of silently mixing them.

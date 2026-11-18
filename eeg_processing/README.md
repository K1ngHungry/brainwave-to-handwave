# EEG processing

Run from the project root.

## 1. General preprocessing (MOVING Sec. 2.3), run once

```bash
uv run eeg_processing/preprocess_general.py
```

Reads the official Zenodo EDFs (`data/raw/zenodo_edf/edf/`). Per subject: drop the accelerometer, name
the triggers, mark dead channels (std < 1 uV), common average reference, 1-100 Hz Butterworth,
extended Infomax ICA, ICLabel removes eye/muscle components with p > 0.9, resample to 256 Hz.

Writes `data/processed/clean/Subj_XX_clean_raw.fif`, `qa.csv` (dead channels, removed components,
amplitude), and `psd/*.png`.

## 2. Band-pass, continuous

```bash
uv run eeg_processing/filter_band.py --bands 1-45 8-30
```

Writes `data/processed/band_{lo}-{hi}/Subj_XX_{lo}-{hi}Hz_raw.fif`. Same shape, triggers, and dead
channels as step 1. Filter the continuous recording, then slice; filtering 1 s windows alone distorts
the edges.

## What a `.fif` holds

One file per subject, 32 channels x ~149k samples (582 s at 256 Hz):

- signal: `raw.get_data()`, volts; `raw.to_data_frame()` for a table with a `time` column (s from EDF start)
- triggers: `raw.annotations` (onset in s on the same clock, name)
- dead channels: `raw.info["bads"]`; treat as missing

## Window rules to apply when slicing

- Blocks: `OPEN_CLOSE_HAND`, `WRIST_ROTATION`, `FINGER_GRIP` (finger tapping), and all three rests
  (`REST_oc`, `REST_wp`, `REST_ft`). Imagined-movement blocks are not used.
- 1 s windows, 0.5 s step, starting 1 s into movement blocks and 2 s into rest blocks (MOVING).
- Baseline: every block is preceded by a 2 s fixation cross (a "+" on screen that the subject looks at and does nothing). Subtract each channel's mean over those 2 s from the block.
- Repetition = number of `REST_oc` onsets so far (1-8). Split: reps 1-5 train, 6 val, 7-8 test.
- z-score each subject's channels with training-split statistics.

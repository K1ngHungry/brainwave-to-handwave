# Brain Wave to Hand Wave

EEG-to-hand-motion generation on the MOVING dataset (Mattei et al., 2024).

## Setup

```bash
uv sync            # creates .venv from pyproject.toml
```

Run scripts with `uv run <script>`.

## Data

Source: MOVING, Zenodo record 12804784 (CC BY 4.0). Everything goes under `data/raw/`, which git ignores.

```bash
mkdir -p data/raw/zenodo_edf && cd data/raw/zenodo_edf
curl -L -o edf.rar "https://zenodo.org/records/12804784/files/edf.rar?download=1"
bsdtar -xf edf.rar        # -> data/raw/zenodo_edf/edf/<timestamp>_Subj_XX_bci_32_gesture.edf
cd -

mkdir -p data/raw/zenodo_vg && cd data/raw/zenodo_vg
curl -L -o virtual_glove.rar "https://zenodo.org/records/12804784/files/virtual_glove.rar?download=1"   # 2.3 GB
bsdtar -xf virtual_glove.rar   # -> data/raw/zenodo_vg/virtual_glove/Subj_XX_bci_32_gesture.{Horizontal,Vertical}Leap_undefined.json
cd -
```

If you already have the dataset elsewhere, symlink it instead:

```bash
ln -s /path/to/moving/edf data/raw/zenodo_edf/edf
ln -s /path/to/moving/virtual_glove data/raw/zenodo_vg/virtual_glove
```

Subj_09 has no VG (hand) data.

## EEG preprocessing

```bash
uv run eeg_processing/preprocess_general.py              # general preprocessing (MOVING Sec. 2.3), run once
uv run eeg_processing/filter_band.py --bands 1-45 8-30   # continuous band-pass copies
```

Writes `data/processed/clean/Subj_XX_clean_raw.fif` (plus `qa.csv`, `psd/*.png`) and
`data/processed/band_{lo}-{hi}/Subj_XX_{lo}-{hi}Hz_raw.fif`. Window rules for slicing:
`eeg_processing/README.md`.

## MOVING replication (E0)

```bash
for s in 0 1 2 3 4; do uv run MOVING_replication/replicate_moving.py --seed $s; done
```

Results and caveats: `MOVING_replication/README.md`.

## VG (hand) data

`VG_data_prep/process_vg.py` parses one subject's Horizontal Leap JSON into hand features, sorted by time:

```python
import sys
sys.path.insert(0, "VG_data_prep")
from process_vg import process_vg, vg_path, to_global

vg = process_vg(vg_path(1))
vg["t_us"]        # (N,)          Leap clock, us
vg["joints"]      # (N, 5, 5, 3)  finger joints in the palm frame, m (fingers thumb..pinky; joints base..tip)
vg["palm_rot6d"]  # (N, 6)        palm orientation, 6D (first two columns of the rotation matrix)
vg["palm_pos"]    # (N, 3)        palm position, global frame, m (not a model feature)
to_global(vg)     # (N, 5, 5, 3)  joints back in the global frame
```

Frames are irregular, at about 55 Hz.

- **Feature choices:** see `VG_data_prep/NOTES.md`.
- **Why the Horizontal Leap only:** see `understanding_raw_data/VG/experiments/HorizontalLeap_vs_VerticalLeap/DECISION.md`.
- **JSON field reference:** `understanding_raw_data/VG/vg_json_fields.md`.

## VG ↔ EEG time sync

The two streams use different clocks. One offset per subject maps VG time onto EEG time (seconds from the EDF start, the same clock as MNE's `raw.times` and annotation onsets):

```python
t_eeg_s = vg["t_us"] / 1e6 + b[subj]   # b from time_syncing_VG_EEG/offsets.csv
```

This also holds for the FIFs from `eeg_processing/`: resampling doesn't move time zero.

- **Usage example:** `time_syncing_VG_EEG/README.md`.
- **How the offset was found and checked (about ±1 s, validated against motion onsets):** `time_syncing_VG_EEG/identifying_offset/README.md`.

## Layout

- `eeg_processing/`: EEG preprocessing, band-pass copies, window rules
- `MOVING_replication/`: E0, MOVING's EEGNet classification, with results
- `VG_data_prep/`: hand-feature extraction from the VG JSONs
- `time_syncing_VG_EEG/`: per-subject VG → EEG clock offsets
- `understanding_raw_data/`: exploration of the raw EEG and VG files (field references, dumps, plots, animations)
- `reference/`: papers and course documents
- `write-ups/`: proposal and reports

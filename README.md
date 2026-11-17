# Brain Wave to Hand Wave

EEG-to-hand-motion generation on the MOVING dataset (Mattei et al., 2024).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Data

Data is never committed. Source: MOVING, Zenodo record 12804784 (CC BY 4.0), the same files
MOABB's `MOVING2024` loads.

```bash
mkdir -p data/raw/zenodo_edf && cd data/raw/zenodo_edf
curl -L -o edf.rar "https://zenodo.org/records/12804784/files/edf.rar?download=1"
bsdtar -xf edf.rar        # -> data/raw/zenodo_edf/edf/<timestamp>_Subj_XX_bci_32_gesture.edf
```

Do not use the separately circulated `edf_with_trigger.zip`. Its EEG is identical, but its markers
sit on an idealized 2 s / 6 s grid that drifts up to ~2.9 s early relative to the recorded
triggers by repetition 8, and it is missing some final blocks.

## EEG preprocessing

Stage 1 (general, MOVING Sec. 2.3), run once:

```bash
.venv/bin/python scripts/preprocess_general.py
```

Writes `data/processed/clean/Subj_XX_clean_raw.fif`, `qa.csv`, and `psd/*.png`.

## Layout

- `bw2hw/schema.py`: the dataset contract between data and models
- `scripts/`: preprocessing and training entry points

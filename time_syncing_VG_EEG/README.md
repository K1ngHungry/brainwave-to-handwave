# VG ↔ EEG time sync

One offset per subject maps VG (Leap) time onto EEG time:

    t_eeg_s = t_us / 1e6 + b

- `t_us` is the VG `Timestamp`, as returned by `process_vg(...)["t_us"]`.
- `t_eeg_s` is seconds from the EDF start: the same clock as `raw.times` and `raw.annotations.onset` in MNE.
- `b` comes from `offsets.csv`.

| subj | b (s) |
|---|---|
| 1 | -458801.860 |
| 2 | -518426.859 |
| 3 | -521854.860 |
| 4 | -524428.860 |
| 5 | -527122.859 |
| 6 | -529989.860 |
| 7 | -535588.860 |
| 8 | -538941.860 |
| 10 | -550387.858 |
| 11 | -9878.807 |

Subj_09 has no VG data. The offsets are accurate to about ±1 s from the clocks, and were checked against motion onsets; see `identifying_offset/README.md`.

## Usage
```python
import csv
import sys

import mne

sys.path.insert(0, "VG_data_prep")  # from the project root
from process_vg import edf_path, process_vg, vg_path

B = {int(r["subj"]): float(r["b_s"]) for r in csv.DictReader(open("time_syncing_VG_EEG/offsets.csv"))}

subj = 1
vg = process_vg(vg_path(subj))
t_eeg = vg["t_us"] / 1e6 + B[subj]  # (N,) VG frame times on the EEG clock, s

raw = mne.io.read_raw_edf(edf_path(subj), preload=True)  # or the cleaned FIF; same clock
keep = (t_eeg >= 0) & (t_eeg <= raw.times[-1])  # VG runs ~70 s past the EEG end
eeg_idx = (t_eeg[keep] * raw.info["sfreq"]).round().astype(int)  # EEG sample nearest each VG frame
```

- **To pair an EEG window with its hand data,** select the VG frames with `t_eeg` in `[t0, t0 + 1)`.
- **VG frames are irregular,** at about 55 Hz with occasional gaps, so resample onto a uniform grid before using them as model targets.

To regenerate `offsets.csv`, run `uv run identifying_offset/compute_offsets.py`. Data is read from `data/raw/` (see the repo README).

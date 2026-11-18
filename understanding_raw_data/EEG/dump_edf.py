"""Dump one MOVING EDF into small human-readable files, to see what the file holds.

Loads with MNE-Python, as MOVING did.

    uv run dump_edf.py [subj] [--seconds S]   # defaults: Subj_01, first 2 s of samples

Writes next to this script:
  Subj_XX_header.txt        recording info and a per-channel table (type, range, flat or not)
  Subj_XX_annotations.tsv   every annotation: onset (s from file start), duration, label
  Subj_XX_first{S}s.csv     the first S seconds of every channel, EEG in uV, accelerometer as stored
"""

import argparse
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "VG_data_prep"))
from process_vg import edf_path  # noqa: E402

OUT_DIR = Path(__file__).parent
ACCEL = ["X", "Y", "Z"]  # headset accelerometer; labelled mm/s2, but |a| is about 9.8, so really m/s2

parser = argparse.ArgumentParser()
parser.add_argument("subj", type=int, nargs="?", default=1)
parser.add_argument("--seconds", type=float, default=2.0)
args = parser.parse_args()
path = edf_path(args.subj)
tag = f"Subj_{args.subj:02d}"

raw = mne.io.read_raw_edf(path, misc=ACCEL, preload=True, verbose="error")
info = raw.info
types = raw.get_channel_types()
# MNE holds EEG in V; misc channels keep the stored values.
x = raw.get_data(units={"eeg": "uV"})

with open(OUT_DIR / f"{tag}_header.txt", "w") as f:
    f.write(f"source: {Path(path).name}\n\n")
    f.write(f"meas_date  {info['meas_date']}   (EDF stores no timezone; this is local Italian time, UTC+1)\n")
    f.write(f"sfreq      {info['sfreq']:g} Hz\n")
    f.write(f"n_times    {raw.n_times}  ({raw.n_times / info['sfreq']:g} s)\n")
    f.write(f"highpass   {info['highpass']:g} Hz   lowpass {info['lowpass']:g} Hz\n\n")
    f.write(f"{'#':>2s} {'name':5s} {'type':5s} {'min':>10s} {'max':>10s} {'std':>9s}\n")
    for i, name in enumerate(raw.ch_names):
        flat = "  FLAT" if x[i].std() == 0 else ""
        f.write(f"{i:2d} {name:5s} {types[i]:5s} {x[i].min():10.3f} {x[i].max():10.3f} {x[i].std():9.3f}{flat}\n")

with open(OUT_DIR / f"{tag}_annotations.tsv", "w") as f:
    f.write("onset_s\tduration_s\tlabel\n")
    for a in raw.annotations:
        f.write(f"{a['onset']:.3f}\t{a['duration']:g}\t{a['description']}\n")

n = int(args.seconds * info["sfreq"])
names = [f"{c}_uV" if t == "eeg" else c for c, t in zip(raw.ch_names, types)]
np.savetxt(OUT_DIR / f"{tag}_first{args.seconds:g}s.csv", np.column_stack([raw.times[:n], x[:, :n].T]),
           delimiter=",", header=",".join(["t_s", *names]), comments="", fmt="%.4f")
print(f"wrote {tag}_header.txt, {tag}_annotations.tsv, {tag}_first{args.seconds:g}s.csv to {OUT_DIR}")

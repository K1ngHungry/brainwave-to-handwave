"""Wall-clock offset b between the Leap (VG) clock and the EEG clock, per subject: t_eeg_s = t_us / 1e6 + b.

See README.md for the method. Writes ../offsets.csv.

    uv run compute_offsets.py
"""

import glob
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import mne
import numpy as np
import orjson

DATA_ROOT = os.environ.get("MOVING_DATA", "/home/jacob/bulk_data/datasets/moving")
SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]  # Subj_09 has no VG data
OUT = Path(__file__).resolve().parents[1] / "offsets.csv"


def vg_offset_to_unix(subj):
    """c such that unix_time = t_us / 1e6 + c, from the MongoDB ObjectIds.

    Each ObjectId holds the insert time truncated to whole seconds, so oid - t_us / 1e6 is spread
    uniformly over [c - 1, c); the median + 0.5 estimates c.
    """
    with open(f"{DATA_ROOT}/virtual_glove/Subj_{subj:02d}_bci_32_gesture.HorizontalLeap_undefined.json", "rb") as f:
        recs = orjson.loads(f.read())
    oid = np.array([int(r["_id"]["$oid"][:8], 16) for r in recs], float)
    ts = np.array([int(r["Timestamp"]["$numberLong"]) for r in recs]) / 1e6
    return np.median(oid - ts) + 0.5


def eeg_start_unix(subj):
    """Unix time of the EDF start. EDF stores local wall time without a timezone; MNE labels it UTC."""
    (edf,) = glob.glob(f"{DATA_ROOT}/edf/*_Subj_{subj:02d}_bci_32_gesture.edf")
    local = mne.io.read_raw_edf(edf, verbose="error").info["meas_date"].replace(tzinfo=None)
    return datetime.combine(local.date(), local.time(), ZoneInfo("Europe/Rome")).timestamp()


def wall_clock_offset(subj):
    """b such that t_eeg_s = t_us / 1e6 + b."""
    return vg_offset_to_unix(subj) - eeg_start_unix(subj)


if __name__ == "__main__":
    with open(OUT, "w") as f:
        f.write("subj,b_s\n")
        for s in SUBJECTS:
            b = wall_clock_offset(s)
            f.write(f"{s},{b:.3f}\n")
            print(f"Subj_{s:02d}  b = {b:.3f} s")
    print(f"wrote {OUT}")

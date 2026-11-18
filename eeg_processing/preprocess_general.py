"""General EEG preprocessing, following MOVING (Mattei et al. 2024, Sec. 2.3).

Reads the official Zenodo EDFs.

Writes data/processed/clean/Subj_XX_clean_raw.fif, qa.csv, and psd/Subj_XX_psd.png.

Usage:
  python eeg_processing/preprocess_general.py
  python eeg_processing/preprocess_general.py --subjects 1 2
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.preprocessing import ICA
from mne_icalabel import label_components

matplotlib.use("Agg")  # save plots to files

# Reported in the MOVING paper
MONTAGE = "standard_1020"
REFERENCE = "average"
BAND = (1.0, 100.0)
ICA_METHOD = "infomax"
ICA_EXTENDED = True
ICA_MAX_ITER = 500
DROP_LABELS = {"eye blink": "eye", "muscle artifact": "muscle"}
DROP_PROB = 0.9
SFREQ_OUT = 256

# Not specified in the paper
DEAD_STD_V = 1e-6       # channels flatter than 1 uV are dead
BUTTER_ORDER = 4
FILTER_PHASE = "zero"
ICA_SEED = 97

# Dataset format
ACCEL = ["X", "Y", "Z"]  # accelerometer channels

# Zenodo trigger codes
TRIGGER_NAMES = {
    "Trigger#1": "REST_oc", "Trigger#2": "CROSS_prep_oc", "Trigger#3": "IMAGINE_OPEN_CLOSE_HAND",
    "Trigger#4": "CROSS_oc", "Trigger#5": "OPEN_CLOSE_HAND", "Trigger#6": "CROSS_rest_wp",
    "Trigger#7": "REST_wp", "Trigger#8": "CROSS_prep_wp", "Trigger#9": "IMAGINE_WRIST_ROTATION",
    "Trigger#10": "CROSS_wp", "Trigger#11": "WRIST_ROTATION", "Trigger#12": "CROSS_rest_ft",
    "Trigger#13": "REST_ft", "Trigger#14": "CROSS_prep_ft", "Trigger#15": "IMAGINE_FINGER_GRIP",
    "Trigger#16": "CROSS_ft", "Trigger#17": "FINGER_GRIP",
}


def subject_name(edf: Path) -> str:
    """'20231219170321_Subj_01_bci_32_gesture.edf' -> 'Subj_01'."""
    parts = edf.stem.split("_")
    i = parts.index("Subj")
    return f"Subj_{parts[i + 1]}"


def preprocess_subject(edf: Path, out_dir: Path) -> dict:
    """Clean one subject's recording and return its QA row."""
    t0 = time.time()
    raw = mne.io.read_raw_edf(edf, preload=True)
    raw.drop_channels(ACCEL)
    unknown = set(raw.annotations.description) - set(TRIGGER_NAMES)
    if unknown:
        raise ValueError(f"{edf.name}: unexpected annotations {unknown}")
    raw.annotations.rename(TRIGGER_NAMES)
    raw.set_montage(MONTAGE)

    # Dead channels go in info["bads"], which MNE skips in the reference and ICA
    std = raw.get_data().std(axis=1)
    raw.info["bads"] = [ch for ch, s in zip(raw.ch_names, std) if s < DEAD_STD_V]
    n_live = len(raw.ch_names) - len(raw.info["bads"])

    raw.set_eeg_reference(REFERENCE, projection=False)
    raw.filter(*BAND, method="iir", iir_params=dict(order=BUTTER_ORDER, ftype="butter"), phase=FILTER_PHASE)

    # CAR removes one dimension, so ICA gets n_live - 1 components
    ica = ICA(n_components=n_live - 1, method=ICA_METHOD, fit_params=dict(extended=ICA_EXTENDED),
              max_iter=ICA_MAX_ITER, random_state=ICA_SEED)
    ica.fit(raw)
    ic = label_components(raw, ica, method="iclabel")
    labels, probs = ic["labels"], ic["y_pred_proba"]
    exclude = [i for i, (lab, p) in enumerate(zip(labels, probs)) if lab in DROP_LABELS and p > DROP_PROB]
    ica.exclude = exclude
    ica.apply(raw)

    raw.resample(SFREQ_OUT)

    name = subject_name(edf)
    raw.save(out_dir / f"{name}_clean_raw.fif", overwrite=True)

    fig = raw.compute_psd(fmax=110, exclude="bads").plot(show=False)
    fig.suptitle(f"{name}: after general preprocessing")
    fig.savefig(out_dir / "psd" / f"{name}_psd.png", dpi=100)
    plt.close(fig)

    live = raw.get_data(picks="eeg", exclude="bads")
    return {
        "subject": name,
        "n_dead": len(raw.info["bads"]),
        "dead": " ".join(raw.info["bads"]),
        "n_ica": n_live - 1,
        "n_removed_eye": sum(DROP_LABELS[labels[i]] == "eye" for i in exclude),
        "n_removed_muscle": sum(DROP_LABELS[labels[i]] == "muscle" for i in exclude),
        "ica_labels": json.dumps([[lab, round(float(p), 2)] for lab, p in zip(labels, probs)]),
        "median_std_uV_before": round(float(np.median(std[std >= DEAD_STD_V]) * 1e6), 2),
        "median_std_uV_after": round(float(np.median(live.std(axis=1)) * 1e6), 2),
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edf-dir", default="data/raw/zenodo_edf/edf")
    ap.add_argument("--out-dir", default="data/processed/clean")
    ap.add_argument("--subjects", type=int, nargs="*", help="subject numbers; default all")
    args = ap.parse_args()

    mne.set_log_level("ERROR")
    out_dir = Path(args.out_dir)
    (out_dir / "psd").mkdir(parents=True, exist_ok=True)
    edfs = sorted(Path(args.edf_dir).glob("*_Subj_*.edf"), key=subject_name)
    if args.subjects:
        edfs = [e for e in edfs if int(subject_name(e).split("_")[1]) in args.subjects]
    if not edfs:
        raise SystemExit(f"no EDF files found in {args.edf_dir}")

    rows = []
    for edf in edfs:
        row = preprocess_subject(edf, out_dir)
        rows.append(row)
        print(f"{row['subject']}: dead={row['n_dead']:2d}  removed eye={row['n_removed_eye']} "
              f"muscle={row['n_removed_muscle']}  std {row['median_std_uV_before']} -> "
              f"{row['median_std_uV_after']} uV  ({row['seconds']} s)", flush=True)

    qa = out_dir / "qa.csv"
    with qa.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {qa}")


if __name__ == "__main__":
    main()

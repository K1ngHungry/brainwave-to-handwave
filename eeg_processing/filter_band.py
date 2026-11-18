"""Band-pass the Stage 1 EEG, continuous, one copy per band.

Filter here, before slicing: filtering 1 s windows on their own distorts the edges.
Everything else (windows, baseline, split, z-scoring) happens in the loader.

Writes data/processed/band_{lo}-{hi}/Subj_XX_{lo}-{hi}Hz_raw.fif. Triggers and info["bads"] carry over.

Usage:
  python eeg_processing/filter_band.py                      # 1-45 Hz
  python eeg_processing/filter_band.py --bands 1-45 8-30
  python eeg_processing/filter_band.py --bands 8-30 --subjects 3 5
"""

import argparse
from pathlib import Path

import mne

# Reported in the MOVING paper
FTYPE = "butter"

# Not specified in the paper
BUTTER_ORDER = 4
PHASE = "zero"  # forward-backward, no time shift


def parse_band(s: str):
    lo, hi = (float(x) for x in s.split("-"))
    if not 0 < lo < hi:
        raise argparse.ArgumentTypeError(f"bad band {s!r}, expected LO-HI like 1-45")
    return lo, hi


def fmt(x: float) -> str:
    return f"{x:g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bands", type=parse_band, nargs="+", default=[(1.0, 45.0)], help="e.g. 1-45 8-30")
    ap.add_argument("--clean-dir", default="data/processed/clean")
    ap.add_argument("--out-root", default="data/processed")
    ap.add_argument("--subjects", type=int, nargs="*", help="subject numbers; default all")
    args = ap.parse_args()

    mne.set_log_level("ERROR")
    fifs = sorted(Path(args.clean_dir).glob("Subj_*_clean_raw.fif"))
    if args.subjects:
        fifs = [f for f in fifs if int(f.name.split("_")[1]) in args.subjects]
    if not fifs:
        raise SystemExit(f"no cleaned .fif files in {args.clean_dir}")

    for lo, hi in args.bands:
        tag = f"{fmt(lo)}-{fmt(hi)}"
        out = Path(args.out_root) / f"band_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        for fif in fifs:
            raw = mne.io.read_raw_fif(fif, preload=True)
            if hi >= raw.info["sfreq"] / 2:
                raise SystemExit(f"{hi} Hz is above Nyquist ({raw.info['sfreq'] / 2} Hz)")
            raw.filter(lo, hi, method="iir", iir_params=dict(order=BUTTER_ORDER, ftype=FTYPE), phase=PHASE)
            name = fif.name.replace("_clean_raw.fif", f"_{tag}Hz_raw.fif")
            raw.save(out / name, overwrite=True)
        print(f"{tag} Hz: {len(fifs)} subjects -> {out}", flush=True)


if __name__ == "__main__":
    main()

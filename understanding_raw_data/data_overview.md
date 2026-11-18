# Data overview

MOVING (Zenodo 12804784): 11 subjects, about 9.7 min each. Subj_09 has no hand tracking.
All example values below are real.

## 1. Raw EEG: one EDF file per subject

Each file has a header, a big signal table, and a small marker table.

**Header** (Subj_01, the same subject as the tracking example below). One per file: the only absolute time in the EEG.

```mermaid
block-beta
  columns 2
  cap["header: 1 record per file"]:2
  h0["field"]
  h1["value"]
  r0c0["start time"]
  r0c1["2023-12-19 17:03:31 local (UTC+1) = 16:03:31 UTC"]
  r1c0["sampling rate"]
  r1c1["500 Hz"]
  r2c0["length"]
  r2c1["582 s (291,000 samples)"]
  r3c0["channels"]
  r3c1["32 EEG + 3 accelerometer (X, Y, Z)"]
  note["every time below (samples, markers) is seconds since this start time"]:2
  classDef head fill:#dbe4f0,stroke:#5b6b80,color:#111111,font-weight:bold
  classDef cap fill:none,stroke:none,font-style:italic
  class h0,h1 head
  class cap cap
  class note cap
  classDef key fill:#fff4cc,stroke:#b38f00,color:#111111,font-weight:bold
  class r0c0,r0c1 key
```

**Signal table**: 291,000 rows (582 s x 500 Hz) x 36 columns. EEG in uV.

```mermaid
block-beta
  columns 11
  cap["291,000 rows (582 s × 500 Hz) × 36 columns, EEG in µV"]:11
  h0["time (s)"]
  h1["wall clock UTC (computed)"]
  h2["Fp1"]
  h3["Cz"]
  h4["C4"]
  h5["C3"]
  h6["FC1"]
  h7["… 27 more EEG"]
  h8["X accel"]
  h9["Y accel"]
  h10["Z accel"]
  r0c0["0.000"]
  r0c1["16:03:31.000"]
  r0c2["58.10"]
  r0c3["70.56"]
  r0c4["14.99"]
  r0c5["657.60"]
  r0c6["657.60"]
  r0c7["…"]
  r0c8["0.88"]
  r0c9["8.24"]
  r0c10["-3.91"]
  r1c0["0.002"]
  r1c1["16:03:31.002"]
  r1c2["56.79"]
  r1c3["70.79"]
  r1c4["14.76"]
  r1c5["657.60"]
  r1c6["657.60"]
  r1c7["…"]
  r1c8["0.95"]
  r1c9["8.23"]
  r1c10["-3.92"]
  r2c0["0.004"]
  r2c1["16:03:31.004"]
  r2c2["61.86"]
  r2c3["74.50"]
  r2c4["18.02"]
  r2c5["657.60"]
  r2c6["657.60"]
  r2c7["…"]
  r2c8["0.95"]
  r2c9["8.23"]
  r2c10["-3.92"]
  r3c0["0.006"]
  r3c1["16:03:31.006"]
  r3c2["59.71"]
  r3c3["71.08"]
  r3c4["14.84"]
  r3c5["657.60"]
  r3c6["657.60"]
  r3c7["…"]
  r3c8["0.95"]
  r3c9["8.23"]
  r3c10["-3.92"]
  r4c0["…"]
  r4c1["…"]
  r4c2["…"]
  r4c3["…"]
  r4c4["…"]
  r4c5["…"]
  r4c6["…"]
  r4c7["…"]
  r4c8["…"]
  r4c9["…"]
  r4c10["…"]
  r5c0["581.998"]
  r5c1["16:13:12.998"]
  r5c2["52.44"]
  r5c3["45.12"]
  r5c4["-17.19"]
  r5c5["657.60"]
  r5c6["657.60"]
  r5c7["…"]
  r5c8["1.05"]
  r5c9["8.42"]
  r5c10["-3.54"]
  note["wall clock is not stored per row: it is the header start time (17:03:31 local = 16:03:31 UTC) + time"]:11
  classDef head fill:#dbe4f0,stroke:#5b6b80,color:#111111,font-weight:bold
  classDef cap fill:none,stroke:none,font-style:italic
  class h0,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10 head
  class cap cap
  class note cap
```

C3 and FC1 are dead in this subject: the same value in every row. The accelerometer has no units in the file; its magnitude (about 9.3) suggests m/s^2, i.e. gravity.

**Marker table**: 136 rows (8 repetitions x 17 events) x 2 columns.

```mermaid
block-beta
  columns 3
  cap["136 rows (8 repetitions × 17 events) × 2 columns"]:3
  h0["onset (s)"]
  h1["description"]
  h2["meaning (not in file)"]
  r0c0["10.366"]
  r0c1["Trigger#1"]
  r0c2["REST_oc: rest (6 s)"]
  r1c0["16.384"]
  r1c1["Trigger#2"]
  r1c2["fixation cross (2 s)"]
  r2c0["18.402"]
  r2c1["Trigger#3"]
  r2c2["imagine open/close (6 s)"]
  r3c0["24.428"]
  r3c1["Trigger#4"]
  r3c2["fixation cross (2 s)"]
  r4c0["26.444"]
  r4c1["Trigger#5"]
  r4c2["OPEN_CLOSE_HAND: movement (6 s)"]
  r5c0["…"]
  r5c1["…"]
  r5c2["…"]
  classDef head fill:#dbe4f0,stroke:#5b6b80,color:#111111,font-weight:bold
  classDef cap fill:none,stroke:none,font-style:italic
  class h0,h1,h2 head
  class cap cap
```

## 2. Raw hand tracking: two JSON files per subject

One file per Leap controller (horizontal, vertical). Each file is a list of frames.
A frame is nested (frame -> hand -> 5 fingers -> 4 bones). Trimmed:

```json
{
  "_id": {"$oid": "6581bed6ea8e9b50507453c3"},
  "Timestamp": {"$numberLong": "458805411862"},
  "CurrentFramesPerSecond": 85.29,
  "Hands": [{
    "PalmPosition": {"x": 0.1461, "y": -0.0550, "z": 0.1756},
    "Rotation": {"x": 0.350, "y": -0.045, "z": 0.223, "w": 0.909},
    "Fingers": [
      {"Type": 0, "TipPosition": {"x": 0.2146, "y": -0.0489, "z": 0.1429}, "bones": ["..."]},
      {"Type": 1, "TipPosition": {"x": 0.1779, "y": -0.0175, "z": 0.1001}, "bones": ["..."]},
      "... 3 more fingers"
    ],
    "...": "also PalmNormal, WristPosition, GrabStrength, PinchStrength, Arm"
  }]
}
```

**Flattened to a table**: one row per frame (about 58 frames/s on average). Positions in meters.
Subj_01, horizontal Leap:

```mermaid
block-beta
  columns 13
  cap["one row per frame (~58 frames/s, irregular spacing) × several hundred values if fully flattened (only these few are needed); meters"]:13
  h0["wall clock (UTC)"]
  h1["device time (µs)"]
  h2["palm x"]
  h3["palm y"]
  h4["palm z"]
  h5["rot x"]
  h6["rot y"]
  h7["rot z"]
  h8["rot w"]
  h9["thumb x"]
  h10["thumb y"]
  h11["thumb z"]
  h12["… 4 more fingers, bones, …"]
  r0c0["16:03:34"]
  r0c1["458805411862"]
  r0c2["0.1461"]
  r0c3["-0.0550"]
  r0c4["0.1756"]
  r0c5["0.350"]
  r0c6["-0.045"]
  r0c7["0.223"]
  r0c8["0.909"]
  r0c9["0.2146"]
  r0c10["-0.0489"]
  r0c11["0.1429"]
  r0c12["…"]
  r1c0["16:03:34"]
  r1c1["458805607080"]
  r1c2["0.1459"]
  r1c3["-0.0525"]
  r1c4["0.1770"]
  r1c5["0.349"]
  r1c6["-0.027"]
  r1c7["0.222"]
  r1c8["0.910"]
  r1c9["0.2163"]
  r1c10["-0.0441"]
  r1c11["0.1417"]
  r1c12["…"]
  r2c0["16:03:34"]
  r2c1["458805632717"]
  r2c2["0.1459"]
  r2c3["-0.0524"]
  r2c4["0.1770"]
  r2c5["0.349"]
  r2c6["-0.027"]
  r2c7["0.222"]
  r2c8["0.910"]
  r2c9["0.2163"]
  r2c10["-0.0441"]
  r2c11["0.1417"]
  r2c12["…"]
  r3c0["16:03:34"]
  r3c1["458805644463"]
  r3c2["0.1459"]
  r3c3["-0.0524"]
  r3c4["0.1770"]
  r3c5["0.349"]
  r3c6["-0.027"]
  r3c7["0.223"]
  r3c8["0.910"]
  r3c9["0.2163"]
  r3c10["-0.0441"]
  r3c11["0.1417"]
  r3c12["…"]
  r4c0["…"]
  r4c1["…"]
  r4c2["…"]
  r4c3["…"]
  r4c4["…"]
  r4c5["…"]
  r4c6["…"]
  r4c7["…"]
  r4c8["…"]
  r4c9["…"]
  r4c10["…"]
  r4c11["…"]
  r4c12["…"]
  classDef head fill:#dbe4f0,stroke:#5b6b80,color:#111111,font-weight:bold
  classDef cap fill:none,stroke:none,font-style:italic
  class h0,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10,h11,h12 head
  class cap cap
```

- Wall clock comes from the first 4 bytes of `_id` (1 s resolution). Device time is precise but relative.
- Frames are irregular (195, 26, 12, 36 ms apart above) and sometimes repeat, so motion gets resampled to an even 30 Hz.
- Frames with no hand have an empty `Hands` list.

## 3. How they're synced

The devices have separate clocks, and no event is stamped in both. One offset `b` per subject puts
the glove on the EEG clock:

    t_eeg = t_us / 1e6 + b[subj]

- `t_eeg` is seconds from the EDF start, the same clock as the `.fif` `time` column and trigger onsets.
- `b` comes from wall clock: the `_id` insert times on the glove side, the EDF header start (local Rome
  time) on the EEG side. See `time_syncing_VG_EEG/README.md` and `time_syncing_VG_EEG/offsets.csv`.
- The EEG is never converted; only the glove frames move.

## 4. Pairing EEG with motion

Both sides stay continuous; a training example is a slice of each at the same time:

- EEG: band-passed `.fif` (`eeg_processing/filter_band.py`), samples `[t_start * 256, + 256)`.
- Motion: glove features resampled to a uniform grid on the EEG clock, frames `[t_start * 30, + 30)`.
- Which `t_start` values exist, and their labels, comes from the trigger table (window rules in
  `eeg_processing/README.md`).

# How the VG → EEG offset was identified

## The problem
- The EEG (EDF) and VG (Leap JSON) files are stamped by different clocks, and no event is stamped in both.
  - **EEG:** seconds from the EDF start. The triggers are on this clock.
  - **VG:** `Timestamp`, the logger PC's monotonic clock in µs (roughly time since boot).
- Both are ordinary computer clocks, so we assume equal rate (no drift). One offset `b` per subject then maps one onto the other:

  `t_eeg_s = t_us / 1e6 + b`

## Method: link both clocks to wall time
1. **VG → Unix time.** Each VG record's MongoDB `_id` (ObjectId) starts with its insert time in Unix seconds, truncated to whole seconds.
   - So `oid_s − t_us/1e6` is spread uniformly over `[c − 1, c)`, where `c` is the Unix time of the Leap clock's zero.
   - We estimate `c = median(oid_s − t_us/1e6) + 0.5`.
   - Checked on subjects 1, 2, 5 and 11: p1–p99 of `oid_s − t_us/1e6` spans 0.98 s, which fits truncation. A few records arrive up to 2.8 s late (insert latency), and the median is robust to them.
   - The median of each quarter of the session agrees to within ±3 ms, so there's no drift between the Leap clock and the PC's wall clock.
2. **EEG → Unix time.** The EDF `meas_date` is the local wall time of the recording start, stored without a timezone. MNE labels it UTC, but it isn't. We read it as `Europe/Rome` time (UTC+1 in December), which converts it to Unix time.
3. **Offset:** `b = c − eeg_start_unix`.

The code is `compute_offsets.py`, which writes `../offsets.csv`.

## Expected accuracy
About ±1 s, dominated by `meas_date` having only 1 s resolution.

A constant database-write latency L, from Leap capture to insert, can't be distinguished from `c`. It would place every VG frame L too late on the EEG clock. That direction is safe for us, since EEG then precedes the motion it causes. Reaction times bound it: the fastest onsets are about 0.4–0.5 s after the cue, and humans can't respond much faster than about 0.15–0.2 s, so L ≲ 0.3 s.

The estimate also assumes the EEG and VG PCs' clocks agree; they may well be the same PC. Nothing in the files can do better than this, which is why we validated against the data.

## Validation: does motion start after the ME cues?
`plot_vg_signals.py --me --subj N` plots each subject's 24 executed-movement (ME) blocks. Each block is aligned on its EEG trigger and shows joint speed and palm angular speed. The outputs are in `artifacts/Subj_XX_vg_signals_ME_blocks.png`.

- **Every subject passes.** In every subject, motion starts after the cue, typically 0.5–2 s after: that's reaction time. It stops 0.5–1.5 s after the block ends.
  - Fastest: Subj_11, about 0.5 s.
  - Slowest: Subj_07, about 1.5 s.
- **No sign of a bad offset.** A bad offset would show up as onsets systematically before the cue, or several seconds after it. No subject shows either.
- **We kept the wall-clock offset rather than fitting one from motion.** A motion-based offset would absorb the reaction time, shifting the hand data earlier than it really happened. We prefer that EEG precede the motion it causes, since a model can learn a delay but can't anticipate. With the wall-clock offset, almost every onset is already ≥ 0.5 s after the cue.

## Data quirks found along the way
- **Subj_09:** no VG data.
- **VG runs past the EEG.** VG keeps logging for about 70 s after the EEG ends. Subj_01's EEG ends 0.8 s into the last ME block, and Subj_05's EEG ends before its last ME cue.
- **Subj_03:** VG starts late, so repetition 1's open/close block has no hand data.
- **Subj_06, repetition 2, finger tapping:** no motion recorded.
- **Subj_02, 03 and 10:** periodic speed spikes during rest (tracking jitter). Smooth the data or require a minimum duration before using it to detect onsets automatically.
- **Movement at the wrong time.** A few blocks show motion before the cue (Subj_11; Subj_01, repetition 4 finger tapping and repetition 7 wrist rotation; Subj_04, repetition 3 wrist rotation) or a very late start (Subj_04, repetition 6 open/close, about 4 s).

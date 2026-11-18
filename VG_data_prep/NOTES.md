# VG data prep notes

## Decisions
- Hand features per frame: finger joint positions in the palm frame, plus palm orientation in the 6D representation (first two columns of the rotation matrix; Zhou et al. 2019). Global palm position is not a model feature.
- Use the Horizontal Leap only; no switching or fusion. See `../understanding_raw_data/VG/experiments/HorizontalLeap_vs_VerticalLeap/DECISION.md`.

## Deferred (nice-to-have, not on the critical path)
- **Check the H-only decision on the other subjects.** The evidence so far is Subj_01 only.
- **Hand-size normalization across subjects.** Joint positions encode each subject's bone lengths, so pooling subjects mixes hand size with pose. Options: scale by `PalmWidth` or by finger length, or switch to joint angles. Decide after looking at the variance across subjects.
- **Drop joints that don't move in the palm frame.** On Subj_01 H, the metacarpal base and the MCP of every finger move only 1–2 mm (std over the session), while PIP, DIP and tip move 7–28 mm. Keeping just the moving 15 joints gives 45 + 6 = 51 dims per frame instead of 75 + 6. Check on all subjects before dropping.

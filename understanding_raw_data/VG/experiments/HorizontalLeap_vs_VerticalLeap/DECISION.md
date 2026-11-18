# Decision: use the Horizontal Leap only

**Decision.** Hand features come from the Horizontal Leap (`DeviceID` 2) alone. We don't switch to the Vertical Leap or fuse the two.

## Background
The Virtual Glove has two orthogonal Leap sensors. Placidi et al. (2018), cited by MOVING as [37], select one sensor per frame from the palm roll. The Vertical Leap is selected when the palm is sideways to the horizontal sensor, which is when the horizontal sensor's view of the fingers is worst. Our concern with using H alone: during those frames, H's hand model might hallucinate occluded fingers.

## Evidence (Subj_01)
1. **The two sensors disagree consistently**, so switching has a cost (`compare_hv.py`, `artifacts/Subj_01_hv_timeseries.png`).
   - Palm position differs by 23.5 mm median, nearly constant: V − H = (−10, −10, −18) ± 4 mm. This looks like a calibration offset.
   - Palm orientation differs by 9.8° median.
   - Fingertips in the palm frame differ by 12–19 mm median.
   - A hard switch would add jumps of this size at every switch.
2. **The roll rule would select V in only 14% of frames** (`H_vs_V_experiment.py`, `artifacts/Subj_01_V_active_timeline.png`).
   - Mostly these are brief passages through "sideways" during wrist rotation: about 20% of the frames in those blocks.
   - The rest are stretches where the palm rests a few degrees past the 315° threshold.
3. **H doesn't disagree more with V when V would be selected.** Median fingertip disagreement is 14.0 mm in V-active frames vs 17.0 mm in H-active frames. If H hallucinated when its view is poor, its disagreement with the well-placed V sensor should rise in those frames. It doesn't.
4. **Visual check.** In the wrist-rotation stretches we watched (15 and 23; GIFs in `artifacts/`, not tracked by git), the H hand follows the same motion as the V hand through the V-active frames.

## Why H only
- It gives one continuous stream with no switching jumps, it's the sensor the roll rule picks 86% of the time anyway, and it's the simplest option.
- We found no sign of occlusion hallucination in H during the frames where V would have been used.

## Caveats
- One subject only; the other subjects haven't been checked.
- There's no ground truth. Agreement between sensors isn't accuracy: both could be wrong in the same way.
- The visual check covered two stretches and was a judgment call.
- If later validation shows H artifacts, revisit with offset-corrected switching or fusion.

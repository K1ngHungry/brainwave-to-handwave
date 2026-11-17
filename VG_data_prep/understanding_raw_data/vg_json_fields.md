# MOVING virtual-glove JSON: field reference

Files: `virtual_glove/Subj_NN_bci_32_gesture.{Horizontal,Vertical}Leap_undefined.json`, one per Leap sensor per subject (Subj_09 has none). Examples: `Subj_01_*Leap_first5.json` in this folder.

**Basis tags** for how each claim is known:
- **data**: checked in the data. Unless noted, this is Subj_01 only: either the 5 example frames or the full horizontal file.
- **API**: Leap/Ultraleap SDK convention, from Claude's knowledge of the SDK. Not stated in either paper.
- **paper**: MOVING (Mattei et al. 2024) or the VG paper it cites, [37] (Placidi et al. 2018).
- **guess**: plausible but unverified.

## Global conventions

| Item | Claim | Basis |
|---|---|---|
| Format | One JSON array of frame records, exported from MongoDB (Extended JSON: `$oid`, `$numberLong`) | data |
| Frame | All positions and directions are in one global frame, shared by both sensors. Nothing is relative to the hand. | Global frame: data (bone joints chain exactly; magnitudes match palm). Shared by both sensors: paper [37] says both are mapped to the horizontal Leap's frame; consistent with H and V agreeing to about 2.5 cm (data). |
| Axis meaning | Forearm points roughly along −z. What the other axes mean is **not yet determined**. | data |
| Units | Positions in m, velocities in m/s, times in s. **Exception: `PinchDistance` is in mm.** | data (bone lengths 1.4–7 cm, arm 25 cm, palm 8.4 cm). Leap's native unit is mm, so the logger presumably converted (guess). |
| Quaternions | `{x, y, z, w}`, scalar last, unit norm | data (norm = 1) |

## Frame record

| Field | Meaning | Basis |
|---|---|---|
| `_id.$oid` | MongoDB ObjectId. First 4 bytes are the Unix insert time, at 1 s resolution. | API (MongoDB spec). data: span 653 s vs 652.6 s Timestamp span; start 16:03:34 UTC vs EDF 17:03:31, which fits a 1 h timezone shift (guess). |
| `DeviceID` | 2 = horizontal, 1 = vertical. Constant per file. | data (full files) |
| `Id` | Leap tracking-frame counter | data: steps by 1 or 2 between saved records, so about 40% of tracked frames weren't saved. Why they weren't saved: guess (logger polls at ~60 Hz). |
| `Timestamp.$numberLong` | Leap host clock, µs. Not wall time (≈ host uptime). Both sensors share this clock. | data: span matches ObjectId span. The ObjectId − Timestamp offset is identical in both files. API: the tracking service stamps frames with the host clock. |
| `CurrentFramesPerSecond` | Tracking rate, ~85–90 Hz. This is not the logging rate, which is ~55 Hz. | data |
| `Hands` | Detected hands. Subj_01 H: 35,628 records have 1, 23 have 2, none have 0. | data |

**Ordering:** records are **not** in time order (67 backward jumps in Subj_01 H, up to ~1.3 s) and have duplicate timestamps (58 in H). Sort, then de-duplicate. (data)

## Hand (`Hands[i]`)

| Field | Meaning | Basis |
|---|---|---|
| `FrameId` | Always 0, so unused | data (full file) |
| `Id` | Hand tracking ID. Changes when the hand is lost and re-acquired (1 in 99.6% of frames). | data. Meaning: API |
| `PalmPosition` | Palm center | API. data: plausible position |
| `PalmVelocity` | Palm velocity, computed by Leap. ≈0 on the first frame of a track. | API, data |
| `PalmNormal` | Unit vector out of the palm. The [37] H/V switch uses it. | API, paper [37] |
| `Direction` | Unit vector, palm → fingers. Perpendicular to `PalmNormal`. | API, data |
| `Rotation` | Palm orientation. Rotation-matrix columns = [lateral, −`PalmNormal`, −`Direction`], so the two vectors above are redundant. | data (exact in all frames checked) |
| `GrabStrength` | Always −1, never populated | data (full file) |
| `PinchStrength` | 0–1 thumb–index pinch score | API |
| `PinchDistance` | Thumb–index distance, **mm**. Close to, but not equal to, the tip-to-tip distance (59.9 vs 64.6 mm), so Leap measures between slightly different points. | data. Exact definition: unsure |
| `PalmWidth` | Palm width | API, data (8.4 cm) |
| `StabilizedPalmPosition` | Meant to be Leap's smoothed palm position. **Here it's a constant (0.147, −0.169, 0.129) in every H frame checked**, about 11 cm from the palm, so not usable. Why it's constant: unknown. | data (6 frames, not the full file) |
| `WristPosition` | Wrist center. Equals `Arm.NextJoint`. | data |
| `TimeVisible` | Seconds this hand has been tracked | data (0, 0.18, 0.21, … across frames) |
| `Confidence` | Leap's 0–1 model-fit quality. Low right after acquisition (0.018); median ≈ 0.78. Neither paper mentions it, so we don't know whether MOVING filtered on it. | data, API |
| `IsLeft` | Handedness. Only the right hand was recorded, but 39 Subj_01 H hands say left. Probably 23 spurious second hands plus ~16 misclassified frames (guess). | data |
| `Arm` | Forearm as one bone (fields as below). `PrevJoint` = elbow, `NextJoint` = wrist, `Type` = −1. About 25 cm long. Mostly estimated by the model, since the sensor sees little of the forearm (guess). | data, API |

## Finger (`Fingers[j]`, 5 per hand)

| Field | Meaning | Basis |
|---|---|---|
| `Type` | 0 thumb, 1 index, 2 middle, 3 ring, 4 pinky | API |
| `Id` | `10 × HandId + Type` | data |
| `HandId` | Owning hand's `Id` | data |
| `TipPosition` | Fingertip. Equals the distal bone's `NextJoint`. | data |
| `Direction` | Equals the **intermediate** bone's `Direction` | data (exact, all fingers, 2 frames) |
| `Width` | Finger thickness. Same value on every bone of the finger. | data |
| `Length` | Leap's "finger length". **Doesn't match any sum of bone lengths tried. Definition unknown.** | data |
| `IsExtended` | Leap's straight/curled heuristic | API |
| `TimeVisible` | Copy of the hand's `TimeVisible` | data |
| `bones` | 4 bones, palm → tip (below) | data, API |

## Bone (`bones[k]`, 4 per finger; also `Arm`)

| Field | Meaning | Basis |
|---|---|---|
| `Type` | 0 metacarpal, 1 proximal, 2 intermediate, 3 distal | API names. data: chain order, and lengths shrink toward the tip (index finger 6.8, 3.2, 2.1, 1.6 cm) |
| `PrevJoint` | Proximal end. For bone 0 this is the base of the metacarpal (carpometacarpal joint), about 3 cm from the wrist. | data, anatomy |
| `NextJoint` | Distal end. Equals the next bone's `PrevJoint`. | data (exact) |
| `Center` | Midpoint of Prev and Next | data (exact for `Arm`; assumed for finger bones) |
| `Direction` | Unit vector Prev → Next | data (exact) |
| `Length` | Distance Prev → Next | data (exact) |
| `Width` | Thickness | API |
| `Rotation` | Bone orientation in the global frame. Twist about the bone's long axis isn't observable from its endpoints, so it comes mainly from the hand model. | API. Twist claim: reasoning, not tested |

**Thumb:** the metacarpal has `Length` 0 and Prev = Next (`Direction` = 0). The Leap gives the thumb a dummy bone so every finger has 4 (data, API). Joints per hand = 5 fingers × 5 points = 25, matching MOVING's "25 joints".

## Sampling (Subj_01 H; not yet checked for other subjects)

- Effective rate ~55 Hz, irregular. Median spacing between saved frames 13.9 ms.
- Gaps: 43 longer than 200 ms and 11 longer than 1 s (max 9.7 s). Both sensors show the same gaps, which points to logging dropouts rather than occlusion (guess).
- Use `Timestamp` for time, not `Id` or `CurrentFramesPerSecond`.

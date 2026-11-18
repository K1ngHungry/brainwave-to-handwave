"""Parse one MOVING virtual-glove JSON into palm-frame hand features.

We use the Horizontal Leap only (see ../understanding_raw_data/VG/experiments/HorizontalLeap_vs_VerticalLeap/DECISION.md);
the Vertical file stays readable for those experiments.

Per frame (first right hand only), sorted by time:
  t_us        (N,)          Leap host clock, us
  palm_pos    (N, 3)        palm center, global frame, m. Not a model feature; kept to rebuild global joints.
  palm_rot6d  (N, 6)        palm orientation R as its first two columns (Zhou et al. 2019)
  joints      (N, 5, 5, 3)  finger joints in the palm frame, m: R^T (p - palm_pos)

R maps palm-frame vectors to the global frame. joints[:, f, 0] is the base of finger f's
metacarpal and joints[:, f, k] the end of bone k-1, so joints[:, f, 4] is the tip.
Fingers: thumb, index, middle, ring, pinky.
"""

import glob
import sys
from pathlib import Path

import numpy as np
import orjson

# Raw MOVING data, laid out as the Zenodo archives extract (see the repo README).
DATA_RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
EDF_DIR = DATA_RAW / "zenodo_edf" / "edf"
VG_DIR = DATA_RAW / "zenodo_vg" / "virtual_glove"


def vg_path(subj, device="Horizontal"):
    """device: 'Horizontal' (what we use) or 'Vertical'."""
    return VG_DIR / f"Subj_{subj:02d}_bci_32_gesture.{device}Leap_undefined.json"


def edf_path(subj):
    (path,) = glob.glob(f"{EDF_DIR}/*_Subj_{subj:02d}_bci_32_gesture.edf")
    return path


def quat_to_matrix(q):
    """(..., 4) unit quaternions (x, y, z, w) -> (..., 3, 3) rotation matrices."""
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def rot6d_to_matrix(r6):
    """(..., 6) -> (..., 3, 3) by Gram-Schmidt on the two stored columns."""
    a1, a2 = r6[..., :3], r6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, -1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], -1)


def to_global(data):
    """Finger joints back in the global frame, (N, 5, 5, 3)."""
    R = rot6d_to_matrix(data["palm_rot6d"])
    return np.einsum("nij,nfkj->nfki", R, data["joints"]) + data["palm_pos"][:, None, None]


def _xyz(d):
    return (d["x"], d["y"], d["z"])


def process_vg(path):
    with open(path, "rb") as f:
        recs = orjson.loads(f.read())

    t_us, palm_pos, quat, joints = [], [], [], []
    for r in recs:
        h = next((h for h in r["Hands"] if not h["IsLeft"]), None)
        if h is None:
            continue
        t_us.append(int(r["Timestamp"]["$numberLong"]))
        palm_pos.append(_xyz(h["PalmPosition"]))
        quat.append((*_xyz(h["Rotation"]), h["Rotation"]["w"]))
        joints.append([[_xyz(f["bones"][0]["PrevJoint"])] + [_xyz(b["NextJoint"]) for b in f["bones"]]
                       for f in sorted(h["Fingers"], key=lambda f: f["Type"])])
    t_us, palm_pos, joints = np.array(t_us), np.array(palm_pos), np.array(joints)
    R = quat_to_matrix(np.array(quat))

    # Records are not stored in time order, and some timestamps repeat: sort, keep the first of each.
    _, keep = np.unique(t_us, return_index=True)
    t_us, palm_pos, joints, R = t_us[keep], palm_pos[keep], joints[keep], R[keep]

    return {
        "t_us": t_us,
        "palm_pos": palm_pos,
        "palm_rot6d": np.concatenate([R[:, :, 0], R[:, :, 1]], -1),
        "joints": np.einsum("nji,nfkj->nfki", R, joints - palm_pos[:, None, None]),
    }


if __name__ == "__main__":
    data = process_vg(vg_path(int(sys.argv[1]) if len(sys.argv) > 1 else 1))
    for k, v in data.items():
        print(f"{k:11s} {str(v.shape):16s} {v.dtype}")

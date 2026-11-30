"""Motor-imagery pretrained MIRepNet: train-only preprocessing and subject heads."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reproduce_team_final import ROOT, digest
from strong_joint_common import lock, write_json

OUT = ROOT / "runs/foundation-mirepnet"
OFFICIAL_SHA = "432288958007e344a5a84a9ffe9d0e5e5c0cb616aef86c85522375a3f4da9aaf"
HUB_REVISION = "34af751b8acb937f30771c38d44c853bb011db79"
MODES = ("random_probe", "pretrained_probe", "random_partial", "pretrained_partial", "random_full", "pretrained_full")


def inverse_sqrt(covariance, floor=1e-6):
    """Regularized inverse square root, including average-reference rank loss."""
    covariance = (covariance + covariance.T) * .5
    values, vectors = np.linalg.eigh(covariance)
    threshold = max(float(values.max()) * floor, 1e-12)
    return (vectors * np.maximum(values, threshold) ** -.5) @ vectors.T


def fit_alignment(windows):
    centered = windows.astype(np.float64) - windows.mean(axis=-1, keepdims=True)
    covariance = np.einsum("nct,ndt->cd", centered, centered) / (len(windows) * (windows.shape[-1] - 1))
    return inverse_sqrt(covariance)


def channel_matrix(actual, target, positions):
    """Official inverse-distance 2D template; dead channels excluded beforehand."""
    actual = [name.upper() for name in actual]
    target = [name.upper() for name in target]
    source = np.array([positions[name] for name in actual])
    result = np.zeros((len(target), len(actual)))
    for i, name in enumerate(target):
        if name in actual:
            result[i, actual.index(name)] = 1
        else:
            distance = np.linalg.norm(source - np.array(positions[name]), axis=1)
            weights = 1 / (distance + 1e-6)
            result[i] = weights / weights.sum()
    return result


def new_backbone(pretrained=True, seed=0):
    from braindecode.models import MIRepNet
    from safetensors.torch import load_file
    torch.manual_seed(seed)
    model = MIRepNet(n_chans=45, n_outputs=3, n_times=250, sfreq=250)
    if pretrained:
        model.load_state_dict(load_file(OUT / "pretrained/model.safetensors"), strict=True)
    # The original three output classes do not correspond to our hand labels.
    model.final_layer = nn.Identity()
    return model


def verify_pretrained():
    from braindecode.models import MIRepNet
    official = OUT / "official_weights/MIRepNet.pth"
    if digest(official) != OFFICIAL_SHA:
        raise ValueError("Official checkpoint checksum differs")
    original = torch.load(official, map_location="cpu", weights_only=True)
    converted = new_backbone(True)
    model = MIRepNet(n_chans=45, n_outputs=3, n_times=1000, sfreq=250)
    result = model.load_state_dict(original, strict=False)
    permitted = {"mask_token", "embedding.chan_embed.weight", *(k for k in original if k.startswith("decoder."))}
    assert not result.missing_keys and set(result.unexpected_keys) == permitted
    compared = 0
    for key, value in converted.state_dict().items():
        if not torch.equal(value, model.state_dict()[key]):
            raise AssertionError(f"Converted weight differs: {key}")
        compared += 1
    return {"official_sha256": digest(official), "converted_sha256": digest(OUT / "pretrained/model.safetensors"),
            "downstream_tensors_identical": compared, "hub_revision": HUB_REVISION}


def prepare_data():
    """Rebuild actual waveforms; do not reuse archive x normalized on reps 1-5."""
    import mne
    from scipy.signal import resample_poly
    folder = OUT / "data"
    folder.mkdir(parents=True, exist_ok=True)
    source = ROOT / "runs/motion-joint-strong/development/pairs.npz"
    data_path = folder / "waveforms.npz"
    settings = {"source_pairs_sha256": digest(source), "train_reps": [1, 2, 3, 4], "gap_rep": 5,
                "validation_rep": 6, "excluded_test_reps": [7, 8], "seconds": 1, "sfreq": 250,
                "band_hz": [8, 30], "filter": "continuous fourth-order Butterworth zero-phase",
                "alignment": "per participant, moving training windows only, eigenvalue floor 1e-6",
                "template": "official 45-channel inverse-distance 2D mapping after alignment; dead channels excluded",
                "units": "microvolts before dimensionless Euclidean alignment",
                "labels": {"1": "open_close", "2": "wrist_rotation", "3": "finger_tapping"}}
    lock(folder / "protocol.json", settings)
    if data_path.exists():
        saved = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if saved["sha256"] != digest(data_path):
            raise ValueError("Prepared waveforms changed")
        return data_path
    with np.load(source) as archive:
        data = {k: archive[k] for k in ("label", "subject", "rep", "start_s")}
    assert set(np.unique(data["rep"])) == {1, 2, 3, 4, 6}
    spec = importlib.util.spec_from_file_location("mirepnet_channel_template", OUT / "upstream/utils/channel_list.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from braindecode.models.mirepnet import MIREPNET_CHANNEL_ORDER
    target = MIREPNET_CHANNEL_ORDER
    assert [s.upper() for s in target] == module.use_channels_names
    waveforms = np.empty((len(data["label"]), 45, 250), dtype=np.float32)
    subjects = np.unique(data["subject"])
    reports, transforms, maps, good_masks = {}, [], [], []
    for subject in subjects:
        path = ROOT / f"data/processed/clean/Subj_{subject:02d}_clean_raw.fif"
        raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
        assert raw.info["sfreq"] == 256
        good = np.array([name not in raw.info["bads"] for name in raw.ch_names])
        names = [name for name, keep in zip(raw.ch_names, good) if keep]
        raw.filter(8, 30, picks=np.flatnonzero(good), method="iir",
                   iir_params=dict(order=4, ftype="butter"), phase="zero", verbose="ERROR")
        continuous = raw.get_data(picks=np.flatnonzero(good)) * 1e6
        rows = np.flatnonzero(data["subject"] == subject)
        indices = np.rint((data["start_s"][rows] - raw.first_time) * 256).astype(int)
        clips = np.stack([continuous[:, start:start + 256] for start in indices])
        clips = resample_poly(clips, 125, 128, axis=-1)
        assert clips.shape[-1] == 250
        clips -= clips.mean(axis=-1, keepdims=True)
        fit = (data["rep"][rows] <= 4) & (data["label"][rows] != 0)
        align = fit_alignment(clips[fit])
        mapping = channel_matrix(names, target, module.channel_positions)
        waveform = np.einsum("oc,nct->not", mapping @ align, clips)
        if not np.isfinite(waveform).all():
            raise ValueError("Non-finite aligned EEG")
        waveforms[rows] = waveform
        padded_align, padded_map = np.zeros((32, 32)), np.zeros((45, 32))
        padded_align[np.ix_(good, good)] = align
        padded_map[:, good] = mapping
        transforms.append(padded_align)
        maps.append(padded_map)
        good_masks.append(good)
        reports[str(subject)] = {"source_sha256": digest(path), "good_channels": names,
                                 "dead_channels": raw.info["bads"], "alignment_train_windows": int(fit.sum()),
                                 "direct_template_channels": sum(name.upper() in module.use_channels_names for name in names)}
        print(f"Prepared participant {subject}: {good.sum()} live channels, {fit.sum()} training movement windows", flush=True)
    np.savez_compressed(data_path, x=waveforms, **data, subjects=subjects, target_channels=target,
                        alignment=np.array(transforms), channel_mapping=np.array(maps), good_masks=np.array(good_masks))
    write_json(folder / "manifest.json", {"sha256": digest(data_path), "subjects": reports,
        "train_windows": int(((data["rep"] <= 4) & (data["label"] > 0)).sum()),
        "validation_moving_windows": int(((data["rep"] == 6) & (data["label"] > 0)).sum())})
    return data_path


class SubjectClassifier(nn.Module):
    def __init__(self, backbone, subjects):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("subjects", torch.as_tensor(subjects, dtype=torch.long))
        self.register_buffer("mean", torch.zeros(len(subjects), 256))
        self.register_buffer("scale", torch.ones(len(subjects), 256))
        self.weight = nn.Parameter(torch.zeros(len(subjects), 3, 256))
        self.bias = nn.Parameter(torch.zeros(len(subjects), 3))

    def classify(self, features, subject):
        same = subject[:, None] == self.subjects[None]
        if not bool(same.any(dim=1).all()):
            raise ValueError("Unknown participant; current evaluation is within participant")
        index = same.long().argmax(1)
        z = (features - self.mean[index]) / self.scale[index]
        return torch.einsum("bf,bcf->bc", z, self.weight[index]) + self.bias[index]

    def forward(self, x, subject):
        return self.classify(self.backbone(x, return_features=True)["features"], subject)

    @torch.no_grad()
    def fit_probe(self, features, subjects, labels, fit):
        from sklearn.linear_model import LogisticRegression
        for i, subject in enumerate(self.subjects.cpu().numpy()):
            keep = fit & (subjects == subject)
            mean, scale = features[keep].mean(0), features[keep].std(0)
            scale = np.where(scale > 1e-5, scale, 1.)
            z = (features[keep] - mean) / scale
            head = LogisticRegression(C=.03, class_weight="balanced", max_iter=3000).fit(z, labels[keep] - 1)
            assert head.classes_.tolist() == [0, 1, 2]
            for destination, value in ((self.mean[i], mean), (self.scale[i], scale),
                                       (self.weight[i], head.coef_), (self.bias[i], head.intercept_)):
                destination.copy_(torch.as_tensor(value, dtype=destination.dtype, device=destination.device))
        return self


def configure_training(model, mode):
    model.requires_grad_(False)
    model.weight.requires_grad_(True)
    model.bias.requires_grad_(True)
    if mode.endswith("partial"):
        model.backbone.transformer[-2:].requires_grad_(True)
    elif mode.endswith("full"):
        model.backbone.requires_grad_(True)
    # Evaluation mode keeps batch statistics fixed and removes dropout noise.
    # It still allows gradient computation on explicitly trainable parameters.
    model.eval()
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def action_score(probability, labels):
    prediction = probability.argmax(1) + 1
    return float(np.mean([(prediction[labels == c] == c).mean() for c in (1, 2, 3)]))


def gate_probabilities(action_probability, gate):
    result = np.zeros((len(action_probability), 4))
    result[:, 0] = ~gate
    result[:, 1:] = action_probability * gate[:, None]
    return result

"""Train EEG-only action decoders and select one on held-out validation EEG."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import CLASS_NAMES, EEG_HZ, REST_LABEL


EEG_BANDS = ((8, 13), (13, 18), (18, 23), (23, 31))


def band_power_features(eeg):
    """Return per-channel log power in four sub-bands of the cleaned EEG."""
    eeg = np.asarray(eeg, dtype=np.float32)
    freqs = np.fft.rfftfreq(eeg.shape[-1], d=1 / EEG_HZ)
    spectrum = np.fft.rfft(eeg, axis=-1)
    power = np.square(np.abs(spectrum))
    bands = [np.log1p(power[..., (freqs >= low) & (freqs < high)].mean(axis=-1))
             for low, high in EEG_BANDS]
    return np.stack(bands, axis=-1).reshape(len(eeg), -1).astype(np.float32)


def _spatial_features(eeg):
    """Measure correlations between channels without amplifying dead channels."""
    centered = eeg - eeg.mean(axis=-1, keepdims=True)
    normalized = centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-6)
    correlations = normalized @ normalized.transpose(0, 2, 1)
    first, second = np.triu_indices(eeg.shape[1], k=1)
    return np.arctanh(np.clip(correlations[:, first, second], -0.98, 0.98))


def _participant_centered(features, subjects, train):
    mean = features[train].mean(axis=0)
    centered = features - mean
    for participant in np.unique(subjects[train]):
        own = subjects == participant
        centered[own] = features[own] - features[train & own].mean(axis=0)
    return centered


def _fit(features, labels, strength):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=strength, class_weight="balanced", max_iter=1000),
    ).fit(features, labels)


def _hierarchical_decoder(features, labels, strength):
    """Decode rest and action identity with separate EEG classifiers."""
    active = labels != REST_LABEL
    gate = _fit(features, active.astype(np.int64), strength)
    action = _fit(features[active], labels[active], strength)

    def predict(eeg_features):
        rest, movement = gate.predict_proba(eeg_features).T
        # The gate was trained with equal binary priors. Use equal priors
        # across the four final classes when combining the two predictions.
        joint = np.column_stack((rest / (len(CLASS_NAMES) - 1),
                                 movement[:, None] * action.predict_proba(eeg_features)))
        return joint / joint.sum(axis=1, keepdims=True)

    return predict


def _validation_metrics(probabilities, labels):
    predicted = probabilities.argmax(axis=1)
    correct = predicted == labels
    by_class = {name: float(correct[labels == index].mean()) for index, name in enumerate(CLASS_NAMES)}
    return {
        "movement_macro_accuracy": float(np.mean([by_class[name] for name in CLASS_NAMES[1:]])),
        "task_macro_accuracy": float(np.mean(list(by_class.values()))),
        "task_accuracy": float(correct.mean()),
        "by_class": by_class,
    }


def decode_actions(eeg, embeddings, labels, subjects, train, validation, *, fused_only=False):
    """Choose the decoder on validation and return ordered probabilities for all windows."""
    eeg = np.asarray(eeg, dtype=np.float32)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels, subjects = np.asarray(labels), np.asarray(subjects)
    train, validation = np.asarray(train, dtype=bool), np.asarray(validation, dtype=bool)
    if train.shape != labels.shape or validation.shape != labels.shape or np.any(train & validation):
        raise ValueError("Training and validation must be disjoint masks over the paired windows")
    if any(set(labels[mask]) != set(range(len(CLASS_NAMES))) for mask in (train, validation)):
        raise ValueError("Both EEG decoder splits must contain rest and all three actions")

    power = band_power_features(eeg)
    spatial = _spatial_features(eeg)
    feature_sets = {
        "eegnet": embeddings,
        "power": power,
        "power_eegnet": np.column_stack((power, embeddings)),
        "power_spatial": np.column_stack((power, spatial)),
        "power_eegnet_spatial": np.column_stack((power, embeddings, spatial)),
    }
    if fused_only:
        feature_sets = {"power_encoder_spatial": feature_sets["power_eegnet_spatial"]}
    candidates = {}
    best = None

    def consider(name, predict, features):
        nonlocal best
        metrics = _validation_metrics(predict(features[validation]), labels[validation])
        candidates[name] = metrics
        rank = (metrics["task_macro_accuracy"], metrics["movement_macro_accuracy"])
        if best is None or rank > best[0]:
            best = (rank, name, predict, features)

    for feature_name, raw_features in feature_sets.items():
        centered = _participant_centered(raw_features, subjects, train)
        for kind, features in (("global", raw_features), ("participant_centered", centered)):
            for strength in (0.03, 0.1):
                decoder = _fit(features[train], labels[train], strength)
                consider(f"{feature_name}_{kind}_c{strength:g}", decoder.predict_proba, features)
            if feature_name in ("power", "power_eegnet"):
                hierarchical = _hierarchical_decoder(features[train], labels[train], 0.03)
                consider(f"{feature_name}_{kind}_hierarchical", hierarchical, features)

    _, name, predict, features = best
    return predict(features), {
        "selected": name,
        "primary_metric": "task_macro_accuracy",
        "class_names": list(CLASS_NAMES),
        "validation": candidates,
    }

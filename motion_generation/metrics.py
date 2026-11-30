"""Motion-only classification, reconstruction, and realism metrics for E1/E2."""

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import CLASS_NAMES, JOINT_VALUES, MOTION_DIM, MOTION_HZ


def _clips(values, name, *, dimensions):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != dimensions or values.shape[-2:] != (MOTION_HZ, MOTION_DIM):
        raise ValueError(f"{name} must end in ({MOTION_HZ}, {MOTION_DIM}) with {dimensions} axes")
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite, nonempty motion clips")
    return values


def _labels(labels, count):
    labels = np.asarray(labels)
    n_classes = len(CLASS_NAMES)
    if labels.shape != (count,) or not np.isin(labels, range(n_classes)).all():
        raise ValueError(f"Expected one task label from 0 to {n_classes - 1} per clip")
    return labels.astype(np.int64)


def _motion_features(clips):
    """Summarize pose, motion amplitude, and frame speed for each channel."""
    velocity = np.diff(clips, axis=-2)
    return np.concatenate(
        [clips.mean(axis=-2), clips.std(axis=-2), np.sqrt(np.square(velocity).mean(axis=-2))],
        axis=-1,
    )


def fit_motion_classifier(train_motion, train_labels):
    """Fit a small motion classifier using real, standardized training clips."""
    motion = _clips(train_motion, "train_motion", dimensions=3)
    labels = _labels(train_labels, len(motion))
    if len(np.unique(labels)) < 2:
        raise ValueError("The motion classifier needs training clips from at least two classes")
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    return classifier.fit(_motion_features(motion), labels)


def _descriptor_scores(generated, real):
    """Energy score and Frechet distance between generated and real clip descriptors.

    Descriptors are the motion classifier's inputs (pose, amplitude, speed per channel), which ignore
    movement phase. The energy score, mean ||g - r|| - 0.5 mean ||g - g'|| over draws g, g' of a
    window with real clip r, is lowest when the draws follow the true conditional distribution.
    The Frechet distance compares all generated clips with all real clips as two Gaussians.
    """
    from scipy.linalg import sqrtm

    draws = generated.shape[1]
    to_real = np.linalg.norm(generated - real[:, None], axis=-1).mean(axis=1)
    energy = to_real
    if draws > 1:
        spread = np.linalg.norm(generated[:, :, None] - generated[:, None], axis=-1).sum(axis=(1, 2))
        energy = to_real - 0.5 * spread / (draws * (draws - 1))
    pooled = generated.reshape(-1, generated.shape[-1])
    covariance, real_covariance = np.cov(pooled.T), np.cov(real.T)
    frechet = np.square(pooled.mean(axis=0) - real.mean(axis=0)).sum() + np.trace(
        covariance + real_covariance - 2 * sqrtm(covariance @ real_covariance).real)
    return float(energy.mean()), float(frechet)


def _relative_rotation_vectors(features):
    """Express xyzw quaternion orientations relative to frame zero."""
    # Normalize predictions, and use identity when the norm is near zero.
    quaternions = features.reshape(-1, 4).astype(np.float64)
    norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
    quaternions = np.where(norms > 1e-8, quaternions / np.maximum(norms, 1e-8), [0, 0, 0, 1])
    matrices = Rotation.from_quat(quaternions).as_matrix().reshape(*features.shape[:-1], 3, 3)
    start_inverse = matrices[..., :1, :, :].swapaxes(-1, -2)
    relative = start_inverse @ matrices
    vectors = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
    return vectors.reshape(*features.shape[:-1], 3)


def _dominant_frequency(clips, fps, stationary_threshold):
    """Peak non-DC frequency after summing power across motion coordinates."""
    centered = clips - clips.mean(axis=-2, keepdims=True, dtype=np.float64)
    power = np.square(np.abs(np.fft.rfft(centered, axis=-2)[..., 1:, :])).sum(axis=-1)
    frequency = (power.argmax(axis=-1) + 1) * fps / clips.shape[-2]
    moving = np.max(np.abs(centered), axis=(-1, -2)) > stationary_threshold
    return np.where(moving, frequency, 0.0)


def _realism(generated, real, fps, stationary_threshold, *, compare_frequency):
    """Compare temporal amplitudes and, for movements, dominant frequencies."""
    generated_amplitude = float(generated.std(axis=-2, dtype=np.float64).mean())
    real_amplitude = float(real.std(axis=-2, dtype=np.float64).mean())
    ratio = generated_amplitude / real_amplitude if real_amplitude > stationary_threshold else None
    metrics = {
        "generated_amplitude": generated_amplitude,
        "real_amplitude": real_amplitude,
        "amplitude_ratio": ratio,
    }
    if compare_frequency:
        target_frequency = _dominant_frequency(real, fps, stationary_threshold)
        generated_frequency = _dominant_frequency(generated, fps, stationary_threshold)
        metrics["dominant_frequency_mae_hz"] = float(
            np.abs(generated_frequency - target_frequency[:, None]).mean()
        )
    return metrics


def evaluate_motion(predictions, target, labels, motion_mean, motion_scale, classifier, fps=MOTION_HZ):
    """Evaluate standardized (clip, draw, frame, feature) motion predictions.

    A (clip, frame, feature) prediction supplies one deterministic draw. MSE
    and task consistency use standardized motion, while the physical realism
    metrics undo standardization and report fingertip coordinate amplitudes in
    meters and palm rotation-vector amplitudes in radians. Dominant frequency
    has 1 Hz bins at the default 30 frames / 30 Hz and is reported only
    for executed movements.
    """
    predictions = np.asarray(predictions)
    if predictions.ndim == 3:
        predictions = predictions[:, None, :, :]
    predictions = _clips(predictions, "predictions", dimensions=4)
    target = _clips(target, "target", dimensions=3)
    labels = _labels(labels, len(target))
    motion_mean = np.asarray(motion_mean, dtype=np.float32)
    motion_scale = np.asarray(motion_scale, dtype=np.float32)
    if len(predictions) != len(target):
        raise ValueError("Expected the same number of predicted and real clips")
    if motion_mean.shape != (MOTION_DIM,) or motion_scale.shape != (MOTION_DIM,):
        raise ValueError(f"Expected {MOTION_DIM} motion means and scales")
    if not np.isfinite(motion_mean).all() or not np.isfinite(motion_scale).all() or (motion_scale <= 0).any():
        raise ValueError("Motion means and scales must be finite, and scales must be positive")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")

    errors = np.square(predictions - target[:, None]).mean(axis=(-1, -2), dtype=np.float64)
    descriptors = _motion_features(predictions).reshape(-1, 3 * MOTION_DIM)
    generated_labels = classifier.predict(descriptors).reshape(errors.shape)
    real_labels = classifier.predict(_motion_features(target))
    scaler = classifier[0]  # compare descriptors in the classifier's standardized units
    energy_score, frechet_distance = _descriptor_scores(
        scaler.transform(descriptors).reshape(*errors.shape, -1), scaler.transform(_motion_features(target)))
    generated_correct = generated_labels == labels[:, None]
    real_correct = real_labels == labels
    rest_label = CLASS_NAMES.index("rest")
    rest_vs_movement_correct = (generated_labels == rest_label) == (labels[:, None] == rest_label)
    by_class = {}
    for label, name in enumerate(CLASS_NAMES):
        keep = labels == label
        if not keep.any():
            continue
        generated = predictions[keep] * motion_scale + motion_mean
        real = target[keep] * motion_scale + motion_mean
        is_movement = label != rest_label
        joint_metrics = _realism(
            generated[..., :JOINT_VALUES], real[..., :JOINT_VALUES], fps, 1e-9,
            compare_frequency=is_movement,
        )
        rotation_metrics = _realism(
            _relative_rotation_vectors(generated[..., JOINT_VALUES:]),
            _relative_rotation_vectors(real[..., JOINT_VALUES:]),
            fps, 1e-7, compare_frequency=is_movement,
        )
        by_class[name] = {
            "clips": int(keep.sum()),
            "mse_mean": float(errors[keep].mean()),
            "mse_best": float(errors[keep].min(axis=1).mean()),
            "task_accuracy": float(generated_correct[keep].mean()),
            "real_task_accuracy": float(real_correct[keep].mean()),
            "joints_m": joint_metrics,
            "palm_orientation_rad": rotation_metrics,
        }
    movement_accuracies = [scores["task_accuracy"] for name, scores in by_class.items() if name != "rest"]
    return {
        "clips": len(target),
        "samples_per_clip": predictions.shape[1],
        "mse_mean": float(errors.mean()),
        "mse_best": float(errors.min(axis=1).mean()),
        "energy_score": energy_score,
        "descriptor_frechet_distance": frechet_distance,
        "generated_rest_fraction": float((generated_labels == rest_label).mean()),
        "real_rest_fraction": float((labels == rest_label).mean()),
        "task_accuracy": float(generated_correct.mean()),
        "real_task_accuracy": float(real_correct.mean()),
        "task_macro_accuracy": float(np.mean([scores["task_accuracy"] for scores in by_class.values()])),
        "real_task_macro_accuracy": float(np.mean([scores["real_task_accuracy"] for scores in by_class.values()])),
        "movement_macro_accuracy": float(np.mean(movement_accuracies)) if movement_accuracies else None,
        "rest_vs_movement_accuracy": float(rest_vs_movement_correct.mean()),
        "by_class": by_class,
    }

"""Fusion equivalence, pretrained preservation, gradients and held-out selection."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from motion_generation.action_decoder import _fit, _spatial_features, band_power_features
from motion_generation.data import CLASS_NAMES, MOTION_DIM
from motion_generation.eeg_flow import ActionProbe
from motion_generation.joint_fusion import EEGDescriptors, FusedMotionFlow, load_fusion, training_objective
from motion_generation.joint_fusion_experiment import checkpoint, eligible, generation_gradients
from motion_generation.joint_learning import cpu_state, seed_all
from motion_generation.models import MotionDenoiser


class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        seed_all(3)
        self.eeg = torch.randn(8, 32, 256)
        self.motion = torch.randn(8, 30, MOTION_DIM)
        self.labels = torch.arange(8) % 4

    def test_torch_descriptors_match_existing_numpy_with_dead_channels(self):
        self.eeg[:, 2] = 0
        self.eeg[:, 5] = 3
        eeg = self.eeg.requires_grad_()
        power, spatial = EEGDescriptors()(eeg)
        np.testing.assert_allclose(power.detach().numpy(), band_power_features(eeg.detach().numpy()), atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(spatial.detach().numpy(), _spatial_features(eeg.detach().numpy()), atol=2e-6, rtol=2e-6)
        (power.mean() + spatial.mean()).backward()
        self.assertTrue(torch.isfinite(eeg.grad).all())

    def test_zero_continuous_projection_preserves_pretrained_output_and_null(self):
        old = MotionDenoiser(4, width=64, depth=3).eval()
        for block in old.blocks:
            torch.nn.init.normal_(block.modulation[-1].weight, std=0.02)
        model = FusedMotionFlow("continuous").eval()
        model.load_action_flow(old.state_dict())
        noisy, time = torch.randn(8, 30, 19), torch.arange(8).float() * 100
        condition = torch.randn(8, 4)
        extended = torch.cat((condition, torch.randn(8, 32)), dim=1)
        with torch.no_grad():
            torch.testing.assert_close(old(noisy, time, condition), model.flow(noisy, time, extended))
            torch.testing.assert_close(old(noisy, time), model.flow(noisy, time))

    def test_linear_head_reproduces_fitted_sklearn_probabilities(self):
        model = FusedMotionFlow().eval()
        with torch.no_grad():
            raw = model.raw_features(self.eeg).numpy()
        fitted = _fit(raw, self.labels.numpy(), 0.1)
        scaler, logistic = fitted.steps[0][1], fitted.steps[1][1]
        with torch.no_grad():
            model.feature_mean.copy_(torch.as_tensor(scaler.mean_))
            model.feature_scale.copy_(torch.as_tensor(scaler.scale_))
            model.head.weight.copy_(torch.as_tensor(logistic.coef_))
            model.head.bias.copy_(torch.as_tensor(logistic.intercept_))
            actual = model(self.eeg)[1][:, :4].numpy()
        np.testing.assert_allclose(actual, fitted.predict_proba(raw), atol=2e-6, rtol=2e-6)

    def test_continuous_branch_activates_after_one_update(self):
        model = FusedMotionFlow("continuous")
        for block in model.flow.blocks:
            torch.nn.init.normal_(block.modulation[-1].weight, std=0.02)
        with torch.no_grad():
            model.flow.condition.weight[:, 4:].zero_()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        args = (self.eeg, self.motion, self.labels)
        first = generation_gradients(model, args, torch.ones(4), 0, "cpu")
        self.assertGreater(first["encoder"], 0)
        self.assertEqual(first["latent"], 0)
        rng = torch.Generator().manual_seed(1)
        loss, _ = training_objective(model, *args, torch.ones(4), rng, ce_weight=0)
        loss.backward()
        optimizer.step()
        later = generation_gradients(model, args, torch.ones(4), 0, "cpu")
        self.assertGreater(later["latent"], 0)

    def test_auxiliary_rollout_backpropagates_through_frozen_teacher(self):
        model = FusedMotionFlow("continuous_aux").train()
        probe = ActionProbe().eval().requires_grad_(False)
        _, parts = training_objective(model, self.eeg, self.motion, self.labels, torch.ones(4),
            torch.Generator().manual_seed(1), probe=probe, amplitude_prototypes=torch.zeros(4, 19),
            aux_weight=0.1, aux_rng=torch.Generator().manual_seed(2), aux_steps=2, aux_batch_size=4)
        (parts["action"] + parts["amplitude"]).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.flow.parameters()))
        self.assertTrue(all(p.grad is None for p in probe.parameters()))

    def test_frozen_encoder_and_buffers_stay_fixed(self):
        model = FusedMotionFlow("frozen").train()
        before = cpu_state(model.encoder)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        F.cross_entropy(model(self.eeg)[0], self.labels).backward()
        optimizer.step()
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.encoder.state_dict().items()))

    def test_checkpoint_round_trip_restores_mode_scaling_and_predictions(self):
        model = FusedMotionFlow("continuous").eval()
        pairs = {"motion_mean": np.zeros(19, dtype=np.float32), "motion_scale": np.ones(19, dtype=np.float32)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(checkpoint(cpu_state(model), pairs, {"mode": "continuous"}), path)
            loaded, _ = load_fusion(path, pairs, "cpu")
            self.assertTrue(loaded.use_continuous)
            with torch.no_grad():
                torch.testing.assert_close(model(self.eeg)[1], loaded(self.eeg)[1], rtol=0, atol=0)

    def test_selection_rejects_macro_or_mse_regression(self):
        initial = {"task_macro_accuracy": 0.35, "mse_mean": 2.0}
        args = SimpleNamespace(macro_tolerance=0.0, mse_tolerance=0.05)
        self.assertFalse(eligible({"task_macro_accuracy": 0.34, "mse_mean": 1.9}, initial, args))
        self.assertFalse(eligible({"task_macro_accuracy": 0.36, "mse_mean": 2.11}, initial, args))
        self.assertTrue(eligible({"task_macro_accuracy": 0.36, "mse_mean": 2.05}, initial, args))


if __name__ == "__main__":
    unittest.main()

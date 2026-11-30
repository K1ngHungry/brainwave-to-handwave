"""Decoder equivalence, split isolation, and real-generator gradient checks."""

import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from strong_joint_common import RUN, load_upstream, write_json
from strong_joint_model import BandPowerEncoder, straight_through


class StrongJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        load_upstream()

    def setUp(self):
        rng = np.random.default_rng(2)
        self.power = rng.normal(size=(160, 6, 32)).astype(np.float32)
        self.subjects = np.repeat([1, 2], 80)
        self.labels = np.tile(np.arange(4), 40)
        self.fit = np.tile(np.arange(80) < 64, 2)

    def test_initial_probabilities_reproduce_upstream_two_stage_decoder(self):
        from motion_generation.eeg_classifier import predict
        model = BandPowerEncoder([1, 2]).initialize(self.power, self.subjects, self.labels, self.fit)
        with torch.no_grad():
            actual = model(torch.from_numpy(self.power), torch.from_numpy(self.subjects)).softmax(1).numpy()
        expected = predict(self.power, self.subjects, self.labels, self.fit, ~self.fit)
        np.testing.assert_allclose(actual[~self.fit], expected[~self.fit], atol=3e-6, rtol=3e-5)

    def test_held_out_features_cannot_change_fitted_encoder_initialization(self):
        torch.manual_seed(5)
        a = BandPowerEncoder([1, 2]).initialize(self.power, self.subjects, self.labels, self.fit)
        changed = self.power.copy()
        changed[~self.fit] = changed[~self.fit] * 1000 + 500
        torch.manual_seed(5)
        b = BandPowerEncoder([1, 2]).initialize(changed, self.subjects, self.labels, self.fit)
        for name in a.state_dict():
            torch.testing.assert_close(a.state_dict()[name], b.state_dict()[name], atol=0, rtol=0)

    def test_one_hot_sampling_has_gradients_without_consuming_shared_rng(self):
        logits = torch.randn(12, 4, requires_grad=True)
        state = torch.random.get_rng_state().clone()
        sampled = straight_through(logits, torch.Generator().manual_seed(10))
        torch.testing.assert_close(sampled.sum(1), torch.ones(12))
        self.assertTrue(torch.all((sampled == 0) | (sampled == 1)))
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        (sampled * torch.arange(4)).sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.norm()), 0.)

    def test_transient_windows_lock_preserves_old_json_until_atomic_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.json"
            path.write_text('{"epoch": 5}', encoding="utf-8")
            original_replace = Path.replace
            attempts = []

            def busy_once(temporary, target):
                attempts.append(1)
                if len(attempts) == 1:
                    self.assertEqual(json.loads(path.read_text())["epoch"], 5)
                    raise PermissionError("simulated temporary file lock")
                return original_replace(temporary, target)

            with mock.patch.object(Path, "replace", busy_once), mock.patch("strong_joint_common.time.sleep"):
                write_json(path, {"epoch": 10, "complete": True})
            self.assertEqual(json.loads(path.read_text()), {"epoch": 10, "complete": True})
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    @unittest.skipUnless((RUN / "artifacts/retrained-label-seed0/models.pt").exists(), "requires local reproduced generator")
    def test_generation_only_gradient_passes_through_real_frozen_generator(self):
        from motion_generation.models import MotionDenoiser, MotionDiffusion
        from strong_joint_experiment import gradient_check
        saved = torch.load(RUN / "artifacts/retrained-label-seed0/models.pt", map_location="cpu", weights_only=True)
        model = MotionDenoiser(4 + len(saved["subjects"]))
        model.load_state_dict(saved["diffusion"])
        encoder = BandPowerEncoder([1, 2])
        tensors = (torch.randn(8, 6, 32), torch.tensor([1, 2] * 4), torch.arange(8) % 4, torch.randn(8, 30, 19))
        result = gradient_check(encoder, model, MotionDiffusion(), tensors, torch.tensor(saved["subjects"]), 0)
        norms = result["generation_only_encoder_gradient_norms"]
        self.assertGreater(norms["residual.3.weight"], 0.)
        self.assertGreater(sum(norms.values()), 0.)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()

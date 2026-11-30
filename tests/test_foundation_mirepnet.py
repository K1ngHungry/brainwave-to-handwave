"""Checks for leakage boundaries, rank-deficient alignment, and pretrained transfer."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from foundation_mirepnet import (SubjectClassifier, channel_matrix, configure_training,
    fit_alignment, gate_probabilities, new_backbone)


class FoundationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_rank_deficient_alignment_is_finite_and_whitens_live_subspace(self):
        rng = np.random.default_rng(5)
        windows = rng.normal(size=(30, 4, 250))
        windows -= windows.mean(axis=1, keepdims=True)
        align = fit_alignment(windows)
        aligned = np.einsum("cd,ndt->nct", align, windows)
        covariance = np.mean([np.cov(x) for x in aligned], axis=0)
        np.testing.assert_allclose(covariance, np.eye(4) - np.ones((4, 4)) / 4, atol=1e-7)
        self.assertTrue(np.isfinite(align).all())

    def test_template_keeps_measured_channels_and_interpolates_missing(self):
        matrix = channel_matrix(["C3", "C4"], ["C3", "Cz", "C4"],
                                {"C3": (-1, 0), "CZ": (0, 0), "C4": (1, 0)})
        np.testing.assert_allclose(matrix, [[1, 0], [.5, .5], [0, 1]])

    def test_pretrained_accepts_one_second_and_partial_freezes_stem(self):
        torch.manual_seed(1)
        model = SubjectClassifier(new_backbone(True), [1, 2])
        names = configure_training(model, "pretrained_partial")
        self.assertIn("weight", names)
        self.assertTrue(any(name.startswith("backbone.transformer.4.") for name in names))
        self.assertFalse(any(name.startswith("backbone.embedding") for name in names))
        with torch.no_grad():
            model.weight.normal_(0, .01)
        original = {key: value.clone() for key, value in model.state_dict().items() if key.startswith("backbone.embedding.")}
        result = model(torch.randn(2, 45, 250), torch.tensor([1, 2]))
        result.square().mean().backward()
        self.assertEqual(result.shape, (2, 3))
        self.assertTrue(any(p.grad is not None for p in model.backbone.transformer[-1].parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.embedding.parameters()))
        for key, value in original.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)

    def test_action_updates_cannot_change_frozen_gate(self):
        rng = np.random.default_rng(8)
        probability = rng.dirichlet([1, 1, 1], size=6)
        gate = np.array([True, False, True, False, True, False])
        four = gate_probabilities(probability, gate)
        np.testing.assert_allclose(four.sum(1), 1.)
        np.testing.assert_array_equal(four.argmax(1) != 0, gate)

    def test_native_context_keeps_target_and_same_cued_block(self):
        from mirepnet_native import context_start
        cue = round(12.3678 * 256) / 256
        targets = cue + np.arange(1, 5.01, .5)
        context = context_start(targets, cue)
        self.assertTrue(np.all(context >= cue))
        self.assertTrue(np.all(context + 4 <= cue + 6))
        self.assertTrue(np.all(context <= targets))
        self.assertTrue(np.all(context + 4 >= targets + 1))


if __name__ == "__main__":
    unittest.main()

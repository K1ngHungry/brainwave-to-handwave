"""Meaningful invariants for the end-to-end EEG/flow experiment."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from motion_generation.data import CLASS_NAMES, MOTION_DIM, PROTOCOL_NAME
from motion_generation.eeg_flow import flow_loss, sample_flow
from motion_generation.joint_learning import (
    JointMotionFlow, cpu_state, gradient_check, load_joint, quick_motion_scores, seed_all,
)


class JointLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        seed_all(7)
        self.model = JointMotionFlow()
        self.eeg = torch.randn(8, 32, 256)
        self.motion = torch.randn(8, 30, MOTION_DIM)
        self.labels = torch.arange(8) % 4
        self.weights = torch.ones(4)

    def test_generation_loss_reaches_encoder_without_classification_loss(self):
        # Use a trained-like modulation: production tests also check actual weights.
        for block in self.model.flow.blocks:
            torch.nn.init.normal_(block.modulation[-1].weight, std=0.02)
        norms = gradient_check(self.model, (self.eeg, self.motion, self.labels), self.weights, 0, "cpu")
        self.assertTrue(all(value > 0 for value in norms.values()))

    def test_frozen_encoder_parameters_and_buffers_do_not_change(self):
        self.model.set_mode("frozen").train()
        before = cpu_state(self.model.encoder)
        head_before = cpu_state(self.model.head)
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=1e-3)
        logits, features = self.model(self.eeg)
        loss = flow_loss(self.model.flow, features, self.motion, self.labels, self.weights, None, 0)
        loss = loss + F.cross_entropy(logits, self.labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.assertFalse(self.model.encoder.training)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in self.model.encoder.state_dict().items()))
        self.assertTrue(any(not torch.equal(head_before[k], v) for k, v in self.model.head.state_dict().items()))

    def test_joint_optimizer_updates_encoder_but_keeps_eval_statistics(self):
        self.model.set_mode("joint").train()
        before = cpu_state(self.model.encoder)
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=1e-3)
        logits, _ = self.model(self.eeg)
        F.cross_entropy(logits, self.labels).backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in self.model.encoder.state_dict().items()))
        for name, buffer in self.model.encoder.named_buffers():
            self.assertTrue(torch.equal(before[name], buffer), name)

    def test_complete_checkpoint_round_trip_and_normalization_guard(self):
        self.model.eval()
        pairs = {"motion_mean": np.zeros(MOTION_DIM, dtype=np.float32),
                 "motion_scale": np.ones(MOTION_DIM, dtype=np.float32)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"schema": "joint-motion-flow-v1", "protocol": PROTOCOL_NAME,
                        "class_names": list(CLASS_NAMES), "state": cpu_state(self.model),
                        **{k: torch.from_numpy(v) for k, v in pairs.items()}, "selection": {}}, path)
            loaded, _ = load_joint(path, pairs, "cpu")
            with torch.no_grad():
                self.assertTrue(torch.equal(self.model(self.eeg)[1], loaded(self.eeg)[1]))
            pairs["motion_scale"][0] = 2
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_joint(path, pairs, "cpu")

    def test_sampling_reuses_noise_and_no_eeg_ignores_condition(self):
        from types import SimpleNamespace
        args = SimpleNamespace(seed=3, samples=2, steps=2, batch_size=4)
        self.model.eval()
        condition = self.model(self.eeg[:2])[1].detach()
        first = sample_flow(self.model.flow, condition, args, "cpu", with_eeg=False)
        second = sample_flow(self.model.flow, condition.flip(0), args, "cpu", with_eeg=False)
        np.testing.assert_array_equal(first, second)

    def test_participant_metrics_allow_missing_classes(self):
        class Probe:
            def predict(self, values):
                return np.zeros(len(values), dtype=int)
        scores = quick_motion_scores(np.zeros((2, 2, 30, MOTION_DIM)),
                                     np.zeros((2, 30, MOTION_DIM)), np.array([0, 1]), Probe())
        self.assertEqual(scores["task_macro_accuracy"], 0.5)
        self.assertEqual(scores["class_counts"]["finger_tapping"], 0)


if __name__ == "__main__":
    unittest.main()

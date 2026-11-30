"""Analytic loss gradients, safe adaptation, frozen gating, and paired class comparisons."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from marginal_joint_model import (ActionConditionAdapter, candidate_costs, decisions,
                                  folded_generator_state, merge_gradients, mixture_energy)
from strong_joint_common import OUT, load_upstream
from strong_joint_model import encode_condition


class MarginalJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_enumerated_loss_has_analytic_encoder_and_generator_gradients(self):
        logits = torch.tensor([[.2, .4, -.1], [-.3, .7, .1]], requires_grad=True)
        costs = torch.tensor([[.1, .3, .2], [.6, .2, .1]], requires_grad=True)
        loss = mixture_energy(logits, costs, .2)
        e_grad, g_grad = torch.autograd.grad(loss, (logits, costs))
        probability = logits.softmax(1)
        posterior = (logits.log_softmax(1) - costs / .2).softmax(1)
        torch.testing.assert_close(e_grad, (probability - posterior) / 2)
        torch.testing.assert_close(g_grad, posterior / (.2 * 2))

    def test_projected_auxiliary_does_not_oppose_classification_gradient(self):
        primary = [torch.tensor([1., 0.])]
        auxiliary = [torch.tensor([-3., 4.])]
        merged, metrics = merge_gradients(primary, auxiliary, project=True)
        used = merged[0] - primary[0]
        self.assertGreaterEqual(float(primary[0].dot(used)), -1e-7)
        self.assertLessEqual(float(used.norm()), .250001)
        self.assertEqual(metrics["conflict"], 1.)
        _, raw = merge_gradients(primary, auxiliary, project=False)
        self.assertLess(raw["used_dot"], 0.)

    def test_adapter_preserves_rest_and_unconditional_embeddings_and_is_bounded(self):
        torch.manual_seed(4)
        base = nn.Linear(14, 16)
        null = torch.tensor([.2, -.1, .3, .1])
        adapter = ActionConditionAdapter(base, null)
        with torch.no_grad():
            adapter.offset.normal_(std=3)
            adapter.constrain()
        condition = torch.randn(8, 14)
        condition[:4, :4] = torch.tensor([1.5, -.5, -.5, -.5])
        condition[4:, :4] = null
        torch.testing.assert_close(adapter(condition), base(condition), atol=2e-6, rtol=2e-6)
        self.assertTrue(torch.all(adapter.effective().norm(dim=1) <= adapter.limit * 1.00001))

    def test_gate_decisions_are_invariant_to_action_updates(self):
        gate = torch.tensor([True, False, True, False])
        for _ in range(5):
            prediction, p = decisions(torch.randn(4, 3).softmax(1), gate)
            torch.testing.assert_close(prediction != 0, gate)
            torch.testing.assert_close(p.sum(1), torch.ones(4))

    def test_each_class_is_compared_using_identical_noisy_motion(self):
        class Recorder(nn.Module):
            def forward(self, noisy, time, condition):
                self.noisy, self.time = noisy, time
                return noisy * 0
        model = Recorder()
        schedule = SimpleNamespace(alpha_bar=torch.linspace(1, .001, 1001))
        candidate_costs(model, schedule, torch.randn(5, 30, 19), torch.ones(5, dtype=torch.long),
                        torch.tensor([1]), torch.Generator().manual_seed(2), 500, 1000)
        noisy, time = model.noisy.reshape(5, 3, 30, 19), model.time.reshape(5, 3)
        for c in (1, 2):
            torch.testing.assert_close(noisy[:, 0], noisy[:, c])
            torch.testing.assert_close(time[:, 0], time[:, c])

    @unittest.skipUnless((OUT / "pretrain/retrained-label-seed0/models.pt").exists(), "requires local generator")
    def test_folded_real_generator_matches_adapter(self):
        load_upstream()
        from motion_generation.models import MotionDenoiser
        saved = torch.load(OUT / "pretrain/retrained-label-seed0/models.pt", map_location="cpu", weights_only=True)
        model = MotionDenoiser(4 + len(saved["subjects"])).eval()
        model.load_state_dict(saved["diffusion"])
        model.condition = ActionConditionAdapter(model.condition, model.null_condition[:4])
        with torch.no_grad():
            model.condition.offset.normal_(std=.01)
            model.condition.constrain()
        folded = MotionDenoiser(4 + len(saved["subjects"])).eval()
        folded.load_state_dict(folded_generator_state(model))
        condition = encode_condition(F.one_hot(torch.arange(8) % 4, 4).float(),
                                     torch.full((8,), saved["subjects"][0]), torch.tensor(saved["subjects"]))
        noisy, timestep = torch.randn(8, 30, 19), torch.arange(8) * 100
        with torch.no_grad():
            torch.testing.assert_close(model(noisy, timestep, condition), folded(noisy, timestep, condition), atol=5e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()

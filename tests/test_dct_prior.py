"""Preserved statistical prior, whitening and residual learning gradients."""

import unittest
import torch

from motion_generation.dct_oracle import conditions,integrate
from motion_generation.dct_prior import PriorMotionFlow,PriorVelocity


class DCTPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_zero_residual_preserves_gaussian_bridge_endpoint(self):
        torch.manual_seed(2)
        flow=PriorVelocity(12).eval()
        noise=torch.randn(4,12,19)
        with torch.no_grad():
            output=integrate(flow,torch.eye(4),noise,20)
        torch.testing.assert_close(output,noise,atol=.01,rtol=.01)

    def test_class_whitening_round_trip(self):
        torch.manual_seed(3)
        model=PriorMotionFlow(12)
        motion=torch.randn(8,30,19)
        labels=torch.arange(8)%4
        model.codec.fit(motion)
        with torch.no_grad():
            model.prior_mean.copy_(torch.randn_like(model.prior_mean))
            perturbation=torch.tril(torch.randn_like(model.prior_factor))*.01
            model.prior_factor.add_(perturbation)
        white=model.encode(motion,labels)
        torch.testing.assert_close(model.decode(white,labels),model.codec.project(motion),atol=3e-6,rtol=3e-6)

    def test_residual_head_receives_finite_training_gradients(self):
        torch.manual_seed(4)
        flow=PriorVelocity(12)
        x=torch.randn(4,12,19);target=torch.randn_like(x)
        prediction=flow(x,torch.ones(4)*250,conditions(torch.arange(4)))
        (prediction-target).square().mean().backward()
        head=flow.network.output[-1].weight
        self.assertTrue(torch.isfinite(head.grad).all())
        self.assertGreater(float(head.grad.abs().sum()),0)


if __name__=='__main__':unittest.main()

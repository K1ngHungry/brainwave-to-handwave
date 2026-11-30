"""DCT geometry, train-only statistics, generated rollouts and checkpoint invariants."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dct

from motion_generation.dct_oracle import DCTCodec, DCTMotionFlow, load_dct_model, objective
from motion_generation.dct_oracle_experiment import model_checkpoint, rollout_steps
from motion_generation.eeg_flow import ActionProbe
from motion_generation.joint_learning import seed_all


class DCTOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        seed_all(6)
        self.motion = torch.randn(16,30,19)
        self.labels = torch.arange(16) % 4

    def test_basis_is_orthonormal_and_matches_scipy(self):
        codec = DCTCodec(12)
        torch.testing.assert_close(codec.basis.T @ codec.basis, torch.eye(12), atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(codec.raw_encode(self.motion).numpy(),
                                  dct(self.motion.numpy(),type=2,norm='ortho',axis=1)[:,:12],atol=2e-6,rtol=2e-6)

    def test_full_basis_round_trip_and_truncated_projection(self):
        full = DCTCodec(30).fit(self.motion)
        torch.testing.assert_close(full.decode(full.encode(self.motion)),self.motion,atol=2e-6,rtol=2e-6)
        codec = DCTCodec(12).fit(self.motion)
        torch.testing.assert_close(codec.decode(codec.encode(self.motion)),codec.project(self.motion),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(codec.project(codec.project(self.motion)),codec.project(self.motion),atol=2e-6,rtol=2e-6)

    def test_validation_encoding_does_not_change_training_statistics(self):
        codec=DCTCodec(12).fit(self.motion)
        mean,scale=codec.mean.clone(),codec.scale.clone()
        codec.encode(torch.randn(4,30,19)*100+100)
        self.assertTrue(torch.equal(mean,codec.mean))
        self.assertTrue(torch.equal(scale,codec.scale))
        with torch.no_grad():
            self.assertTrue(torch.isfinite(DCTCodec(12).fit(torch.zeros_like(self.motion)).encode(self.motion)).all())

    def test_auxiliary_constraints_backpropagate_to_flow_not_teacher(self):
        model=DCTMotionFlow(12)
        model.codec.fit(self.motion)
        probe=ActionProbe().eval().requires_grad_(False)
        z=model.codec.encode(self.motion)
        loss,parts=objective(model,z,self.labels,torch.ones(4),torch.Generator().manual_seed(2),
            auxiliary_weight=.1,probe=probe,temporal_targets={'amplitude':torch.zeros(4,15),'spectrum':torch.ones(4,15)/15},
            motion_mean=torch.zeros(19),motion_scale=torch.ones(19),auxiliary_rng=torch.Generator().manual_seed(3),
            auxiliary_steps=2,auxiliary_batch=4)
        self.assertTrue(torch.isfinite(loss))
        (parts['action']+parts['amplitude']+parts['spectrum']).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.flow.parameters()))
        self.assertTrue(all(p.grad is None for p in probe.parameters()))

    def test_checkpoint_restores_codec_and_output(self):
        model=DCTMotionFlow(12).eval()
        model.codec.fit(self.motion)
        pairs={'motion_mean':np.zeros(19,dtype=np.float32),'motion_scale':np.ones(19,dtype=np.float32)}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            torch.save(model_checkpoint(model,pairs,{'variant':'flow'}),path)
            restored,_=load_dct_model(path,pairs=pairs)
            torch.testing.assert_close(model.codec.encode(self.motion),restored.codec.encode(self.motion),atol=0,rtol=0)
            x=torch.randn(4,12,19);t=torch.ones(4)*300;c=torch.eye(4)
            with torch.no_grad():
                torch.testing.assert_close(model.flow(x,t,c),restored.flow(x,t,c),atol=0,rtol=0)

    def test_sampling_schedule_reaches_actual_evaluation_steps(self):
        self.assertEqual(rollout_steps('spectral_4',40,40),4)
        self.assertEqual([rollout_steps('spectral_schedule',e,40) for e in (1,10,11,20,21,40)],[4,4,8,8,20,20])


if __name__=='__main__':
    unittest.main()

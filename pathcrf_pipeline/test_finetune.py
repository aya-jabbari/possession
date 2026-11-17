"""Checks for partial CRF supervision and clean tracklet boundaries."""
import itertools
import unittest

import numpy as np
import torch

from .cleaned import prepare_clean_window
from .finetune import confident_controls, partial_crf_loss, path_feasible, split_window, PUBLIC, PURGE
from .test_pipeline import synthetic_tracking
from models.static_sparse_crf import StaticSparseCRF


class PartialSupervisionTests(unittest.TestCase):
    def test_partition_matches_explicit_legal_paths_and_has_gradients(self):
        crf=StaticSparseCRF(torch.tensor([0,0,1,1]),torch.tensor([0,1,0,1]),team_size=1).double()
        z=torch.tensor([[[.2,-.1,.4,.3],[.5,.1,-.3,.6],[.2,.8,.1,-.2]]],dtype=torch.double,requires_grad=True)
        allowed=torch.ones_like(z,dtype=torch.bool)
        allowed[0,0]=torch.tensor([True,False,False,False])
        allowed[0,2]=torch.tensor([False,False,False,True])
        unrestricted=[]; restricted=[]
        for path in itertools.product(range(4),repeat=3):
            if all(((crf.inc_idx[b]==a)&crf.inc_mask[b]).any() for a,b in zip(path[:-1],path[1:])):
                score=sum(z[0,t,k] for t,k in enumerate(path))
                unrestricted.append(score)
                if all(allowed[0,t,k] for t,k in enumerate(path)): restricted.append(score)
        exact=(torch.logsumexp(torch.stack(unrestricted),0)-torch.logsumexp(torch.stack(restricted),0))/2
        loss=partial_crf_loss(crf,z,allowed,2)
        torch.testing.assert_close(loss,exact)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()),0)
        self.assertTrue(path_feasible(crf,allowed[0].numpy()))
        impossible=np.array([[True,False,False,False],[False,False,False,True]])
        self.assertFalse(path_feasible(crf,impossible))

    def test_controls_require_visibility_and_separation(self):
        ball=np.tile([.4,.5],(35,1)).astype(np.float32)
        xy=np.tile([[.4,.5],[.8,.8]],(35,1,1)).astype(np.float32)
        controls=confident_controls(xy,ball)
        self.assertTrue((controls[6:30]==0).all())
        self.assertTrue((controls[:6]==-1).all())
        missing=ball.copy(); missing[:]=np.nan
        self.assertTrue((confident_controls(xy,missing)==-1).all())
        xy[:,1]=xy[:,0]
        self.assertTrue((confident_controls(xy,ball)==-1).all())

    def test_tracklet_change_excludes_slot_before_derivatives(self):
        xy,team=synthetic_tracking(250)
        tid=np.tile(np.arange(22),(250,1))
        labels=np.tile(team,(250,1))
        data={'positions':xy,'tracklet_id':tid,'team_corrected':labels}
        prepared,_=prepare_clean_window(data,0,250)
        self.assertIn(2,prepared['node_slot'])
        tid[125:,2]=100
        prepared,_=prepare_clean_window(data,0,250)
        self.assertNotIn(2,prepared['node_slot'])
        self.assertEqual(int(prepared['active'][:22].sum()),21)

    def test_public_and_temporal_boundaries_are_excluded(self):
        self.assertIsNone(split_window(1,PUBLIC[0],PUBLIC[0]+250))
        self.assertIsNone(split_window(1,PUBLIC[1]+PURGE-1,PUBLIC[1]+PURGE+249))
        self.assertEqual(split_window(1,PUBLIC[1]+PURGE,PUBLIC[1]+PURGE+250),'train')
        self.assertEqual(split_window(1,88000,88250),'validation')


if __name__=='__main__':
    unittest.main()

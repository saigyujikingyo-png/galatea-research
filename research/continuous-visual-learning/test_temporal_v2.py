from dataclasses import replace
import unittest
import torch
from temporal import Config
from temporal_v2 import ReadoutVision, balanced_bce, matching_loss
from test_temporal import frame, absent, reorder_obs

torch.set_num_threads(1)


class ReadoutMechanisms(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        self.config=Config("synthetic-v2",visual_dim=8,geometry_dim=3,auditory_dim=4,body_dim=2,hidden=8,fused_dim=5)
        self.model=ReadoutVision(self.config,arm="matched-balanced-v2")
        self.event=frame(self.config)

    def test_query_changes_selection_not_perception_or_passive_state(self):
        a,sa=self.model(self.event);b,sb=self.model(replace(self.event,query=-self.event.query))
        for key in ("fusion","passive_salience","prediction_mean","scene_salience"):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        torch.testing.assert_close(sa.objects,sb.objects,rtol=0,atol=0)
        torch.testing.assert_close(sa.scene,sb.scene,rtol=0,atol=0)
        self.assertGreater((a["active_relevance"]-b["active_relevance"]).abs().max().item(),1e-6)

    def test_active_gradient_reaches_shared_projection_without_perception_gradient(self):
        out,_=self.model(self.event)
        positive=torch.tensor([[True,False,False]])
        matching_loss(out["matching_logits"],positive,torch.tensor([False]),torch.tensor([True])).sum().backward()
        self.assertGreater(self.model.match_projection.weight.grad.norm().item(),0)
        self.assertIsNone(self.model.visual_encoder.weight.grad)
        self.assertIsNone(self.model.geometry_encoder.weight.grad)
        self.assertIsNone(self.model.object_cell.cell.weight_ih.grad)

    def test_unknown_query_and_missing_visual_are_not_choices(self):
        e=replace(self.event,visual=absent(self.event.visual),query=torch.full_like(self.event.query,float("nan")),query_known=torch.tensor([False]))
        out,_=self.model(e)
        torch.testing.assert_close(out["active_relevance"],torch.zeros(1,3))
        self.assertEqual(out["search_priority"].item(),0)
        self.assertFalse(torch.isnan(out["matching_logits"]).any())

    def test_matching_is_permutation_equivariant(self):
        a,_=self.model(self.event);order=[1,0,2]
        e=replace(self.event,track_ids=(("two","one",None),),visual=reorder_obs(self.event.visual,order),geometry=reorder_obs(self.event.geometry,order))
        b,_=self.model(e)
        torch.testing.assert_close(a["active_relevance"][:,order],b["active_relevance"],atol=1e-6,rtol=1e-6)

    def test_unknown_target_does_not_train_null(self):
        logits=torch.tensor([[1.,2.,3.]],requires_grad=True)
        loss=matching_loss(logits,torch.tensor([[False,False]]),torch.tensor([False]),torch.tensor([True]))
        self.assertEqual(loss.item(),0);loss.sum().backward()
        torch.testing.assert_close(logits.grad,torch.zeros_like(logits))

    def test_explicit_absence_supervises_null(self):
        logits=torch.tensor([[1.,2.,3.]],requires_grad=True)
        loss=matching_loss(logits,torch.tensor([[False,False]]),torch.tensor([True]),torch.tensor([True]))
        loss.sum().backward();self.assertLess(logits.grad[0,-1].item(),0)
        self.assertGreater(logits.grad[0,0].item(),0)

    def test_all_unknown_slots_have_finite_zero_unsupervised_gradient(self):
        logits=torch.tensor([[-torch.inf,-torch.inf,1.]],requires_grad=True)
        loss=matching_loss(logits,torch.tensor([[False,False]]),torch.tensor([False]),torch.tensor([False]))
        loss.sum().backward();self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad.abs().sum().item(),0)

    def test_contradictory_supervision_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"contradictory"):
            matching_loss(torch.zeros(1,3),torch.tensor([[True,False]]),torch.tensor([True]),torch.tensor([True]))

    def test_class_balancing_removes_constant_majority_solution(self):
        p=torch.full((4,1),.5,requires_grad=True);target=torch.tensor([[1.],[0.],[0.],[0.]])
        loss=balanced_bce(p,target,torch.ones_like(p,dtype=torch.bool),positive=1,negative=3).mean()
        loss.backward();self.assertAlmostEqual(p.grad.sum().item(),0,places=6)
        self.assertLess(p.grad[0].item(),0);self.assertGreater(p.grad[1].item(),0)

    def test_unknown_target_is_not_negative_and_single_class_is_rejected(self):
        p=torch.tensor([[.5,.5]],requires_grad=True)
        loss=balanced_bce(p,torch.tensor([[1.,float("nan")]]),torch.tensor([[True,False]]),positive=1,negative=1)
        loss.sum().backward();self.assertEqual(p.grad[0,1].item(),0)
        with self.assertRaises(ValueError):balanced_bce(p,torch.zeros_like(p),torch.ones_like(p,dtype=torch.bool),positive=0,negative=1)


if __name__=="__main__":unittest.main()

"""Small CPU counterexamples for the new query-supported active term."""
import math
import unittest
from unittest.mock import patch
import torch
from torch import nn

import query_active_v3 as profile
import train_query_active_v3 as trainer
from loss_v3 import raw_bce, objective, conditional_loss
from test_gradient_diagnostic import fixture, outputs


def tiny():
    valid=torch.ones(1,3)
    query=torch.zeros(1,3,4);query[0,:2,0]=1
    truth=torch.zeros_like(query);truth[0,0,0]=1
    return dict(valid=valid,query=query,active=truth)


def prediction(logit,batch):
    return dict(active=torch.sigmoid(logit).expand_as(batch["active"])
                * batch["query"] * batch["valid"][...,None])


def old_active(out,batch):
    mask=batch["valid"][...,None]*(1+3*batch["active"])
    return (raw_bce(out["active"],batch["active"])*mask).sum()/mask.sum().clamp_min(1)


class QueryActiveProfileOracles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_original_positive_four_negative_one_analytic_loss_and_gradient(self):
        b=tiny();logit=nn.Parameter(torch.tensor(.2))
        value,count=profile.query_active_loss(prediction(logit,b),b)
        p=1/(1+math.exp(-.2))
        self.assertAlmostEqual(float(value.detach()),-(4*math.log(p)+math.log(1-p))/5,places=6)
        grad,=torch.autograd.grad(value,(logit,))
        self.assertAlmostEqual(float(grad),p-.8,places=6)
        self.assertEqual(count,dict(eligibleClassWindows=2,weightedDenominator=5.,
                                    positiveWindows=1,emptySupport=False))

    def test_extra_query_off_samples_leave_new_term_and_gradient_unchanged(self):
        b=tiny();extended={k:torch.cat((v,torch.ones_like(v) if k=="valid" else torch.zeros_like(v)),0) for k,v in b.items()}
        a=nn.Parameter(torch.tensor(.2))
        value,_=profile.query_active_loss(prediction(a,b),b)
        grad,=torch.autograd.grad(value,(a,))
        extra,_=profile.query_active_loss(prediction(a,extended),extended)
        extra_grad,=torch.autograd.grad(extra,(a,))
        self.assertTrue(torch.equal(value.detach(),extra.detach()))
        self.assertTrue(torch.equal(grad,extra_grad))
        old=old_active(prediction(a,b),b);old_grad,=torch.autograd.grad(old,(a,))
        padded=old_active(prediction(a,extended),extended);padded_grad,=torch.autograd.grad(padded,(a,))
        self.assertAlmostEqual(float(padded_grad/old_grad),15/27,places=6)

    def test_query_and_valid_both_mask_gradients(self):
        b=tiny();b["valid"][0,0]=0
        logits=nn.Parameter(torch.full((1,3,4),.2))
        out=dict(active=torch.sigmoid(logits))
        value,count=profile.query_active_loss(out,b)
        gradient,=torch.autograd.grad(value,(logits,))
        self.assertEqual(count["eligibleClassWindows"],1)
        self.assertEqual(count["weightedDenominator"],1.)
        selected=b["valid"][...,None].bool()&b["query"].bool()
        self.assertTrue(torch.equal(gradient[~selected],torch.zeros_like(gradient[~selected])))
        self.assertEqual(int((gradient!=0).sum()),1)

    def test_empty_query_support_has_exact_zero_not_legacy_fallback(self):
        b=tiny();b["query"].zero_();b["active"].zero_()
        a=nn.Parameter(torch.tensor(.2));out=prediction(a,b)
        value,count=profile.query_active_loss(out,b)
        grad,=torch.autograd.grad(value,(a,))
        self.assertEqual(float(value.detach()),0.)
        self.assertEqual(float(grad),0.)
        self.assertTrue(count["emptySupport"]);self.assertEqual(count["weightedDenominator"],0.)
        self.assertGreater(float(old_active(prediction(a,b),b).detach()),0.)

    def test_all_invalid_support_is_also_zero(self):
        b=tiny();b["valid"].zero_();a=nn.Parameter(torch.tensor(.2))
        value,count=profile.query_active_loss(prediction(a,b),b)
        self.assertEqual(float(value.detach()),0.)
        self.assertTrue(count["emptySupport"])
        self.assertEqual(float(torch.autograd.grad(value,(a,))[0]),0.)

    def test_legacy_profile_is_exact_delegate(self):
        sentinel=(object(),object(),object())
        with patch.object(profile,"original_objective",return_value=sentinel) as original:
            actual=profile.objective_for_profile("outputs","batch","N5")
        self.assertIs(actual,sentinel)
        original.assert_called_once_with("outputs","batch","N5")
        b,_=fixture();a=nn.Parameter(torch.tensor(.2));c=nn.Parameter(torch.tensor(-.1))
        o=outputs(b,a,c)
        x,parts,counts=objective(o,b,"N5")
        y,again,counts_again=profile.objective_for_profile(o,b,"N5")
        self.assertTrue(torch.equal(x,y));self.assertEqual(counts,counts_again)
        for key in parts:self.assertTrue(torch.equal(parts[key],again[key]))
        gx=torch.autograd.grad(x,(a,c),retain_graph=True)
        gy=torch.autograd.grad(y,(a,c))
        for u,v in zip(gx,gy):self.assertTrue(torch.equal(u,v))

    def test_new_profile_changes_only_active_and_derived_totals(self):
        b,_=fixture();o=outputs(b,torch.tensor(.2,requires_grad=True),torch.tensor(-.1,requires_grad=True))
        before_b={k:v.clone() for k,v in b.items()};before_o={k:v.clone() for k,v in o.items()}
        _,old,counts=objective(o,b,"N5")
        total,new,newcounts=profile.objective_for_profile(o,b,profile.NEW_PROFILE)
        for key in old:
            if key not in ("active","base"):self.assertTrue(torch.equal(old[key],new[key]),key)
        for key in counts:self.assertEqual(counts[key],newcounts[key])
        expected,_=profile.query_active_loss(o,b)
        self.assertTrue(torch.equal(new["active"],expected))
        self.assertTrue(torch.equal(total,new["base"]+new["conditional"]+.5*(new["boundary"]+new["persistence"])))
        for key in b:self.assertTrue(torch.equal(b[key],before_b[key]))
        for key in o:self.assertTrue(torch.equal(o[key],before_o[key]))

    def test_existing_conditional_strata_stay_query_off_invariant(self):
        b,_=fixture();a=nn.Parameter(torch.tensor(.2));c=nn.Parameter(torch.tensor(-.1))
        o=outputs(b,a,c)
        off={k:torch.zeros_like(v[:1]) for k,v in b.items()}
        off["valid"].fill_(1);off["passive_valid"].fill_(1)
        extended={k:torch.cat((v,off[k]),0) for k,v in b.items()}
        # Existing rows keep exactly the same predictions; new off rows have their own values.
        extra_o=outputs(off,a,c)
        ext_o={k:torch.cat((v,extra_o[k]),0) for k,v in o.items()}
        original,counts=conditional_loss(o,b);extra,counts_extra=conditional_loss(ext_o,extended)
        self.assertTrue(torch.equal(original,extra));self.assertEqual(counts,counts_extra)
        g=torch.autograd.grad(original,(a,c),retain_graph=True)
        eg=torch.autograd.grad(extra,(a,c))
        for x,y in zip(g,eg):torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-7)

    def test_invalid_profile_never_falls_back(self):
        with patch.object(profile,"original_objective",side_effect=AssertionError("must not call")):
            with self.assertRaisesRegex(ValueError,"QUERY_ACTIVE_PROFILE"):
                profile.objective_for_profile({},{},"unknown")

    def test_single_forward_reports_distinct_reference_and_optimization(self):
        b,episodes=fixture();out=outputs(b,torch.tensor(.2),torch.tensor(-.1))
        class Fixed:
            calls=0
            def eval(self):return self
            def __call__(self,data):self.calls+=1;return out,None
        model=Fixed()
        with patch.object(torch.optim,"AdamW",side_effect=AssertionError("no optimizer")):
            report,_=trainer.measure(model,b,episodes,"cpu")
        self.assertEqual(model.calls,1)
        reference,parts,counts=objective(out,b,"N5")
        self.assertEqual(report["referenceN5Objective"],float(reference))
        self.assertEqual(report["referenceN5Parts"],{k:float(v) for k,v in parts.items()})
        self.assertNotEqual(report["optimizationParts"]["active"],report["referenceN5Parts"]["active"])
        self.assertEqual(report["referenceN5Counts"],counts)

    def test_fixed_budget_and_no_baseline_fit_entry(self):
        trainer.check_plan()
        with self.assertRaisesRegex(ValueError,"NEW_PROFILE_ONLY_NO_BASELINE_RETRAIN"):
            trainer.fit("not-read","N5","not-created")
        altered=dict(trainer.PLAN,updates=161)
        with patch.object(trainer,"PLAN",altered):
            with self.assertRaisesRegex(ValueError,"UNCHANGED_BUDGET:updates"):trainer.check_plan()

    def test_no_cpu_or_laptop_gpu_training_fallback(self):
        with patch.object(torch.cuda,"is_available",return_value=False):
            with self.assertRaisesRegex(RuntimeError,"EDGE_RTX_PRO_4000_REQUIRED"):
                trainer.fit("not-read",profile.NEW_PROFILE,"not-created")
        with patch.object(torch.cuda,"is_available",return_value=True),patch.object(torch.cuda,"get_device_name",return_value="NVIDIA GeForce RTX 5070"):
            with self.assertRaisesRegex(RuntimeError,"EDGE_RTX_PRO_4000_REQUIRED"):
                trainer.fit("not-read",profile.NEW_PROFILE,"not-created")


if __name__=="__main__":unittest.main()

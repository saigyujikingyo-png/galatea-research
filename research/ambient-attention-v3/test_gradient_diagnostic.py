"""Synthetic CPU oracles for checkpoint diagnostics; no original training data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import diagnose_gradients_v3 as diagnostic
from config_v3 import C, BINS, FRAMES
from evaluation_v3 import score
from loss_v3 import objective
from model_v3 import AmbientNet
from train_small_v3 import state_sha


def fixture():
    n, t = 3, 12
    x = torch.linspace(-2., 1., n*t*BINS).reshape(n, t, BINS)
    present = torch.zeros(n, t, C)
    present[0, 2:8, :] = 1
    present[1, 1:10, :2] = 1
    present[2, 4:11, 2:] = 1
    query = torch.ones_like(present)
    query[1, :3] = 0
    valid = torch.ones(n, t)
    valid[1, 7:9] = 0
    known = torch.ones_like(present)
    known[2, :2] = 0
    passive = present.clone()
    passive[0, 2:4, :] = 0
    source = present[..., None].repeat(1, 1, 1, BINS)*.001
    source[2] *= .01
    batch = dict(
        x=x, short=x[:, :, None, :].repeat(1, 1, FRAMES, 1),
        fine=torch.linspace(-3., 2., n*t*1120).reshape(n, t, 1120),
        fine_valid=torch.ones(n, t), valid=valid, presence=present,
        active=present*query, passive=passive, passive_valid=known, query=query,
        hard=torch.tensor([[1.]*t, [0.]*t, [1.]*t]),
        mask=torch.full((n, t, C+1, BINS), 1/(C+1)),
        sourcePower=source, residualPower=torch.full((n, t, BINS), .005))
    episodes=[dict(target=i%C, targetPresent=bool(i%2), queryOn=True) for i in range(n)]
    return batch, episodes


def outputs(batch, a, b):
    valid = batch["valid"][..., None]
    offsets = torch.linspace(-.5, .5, batch["presence"].numel()).reshape_as(batch["presence"])
    present = torch.sigmoid(a + offsets) * valid
    active = torch.sigmoid(b + offsets) * valid * batch["query"]
    passive = torch.sigmoid(a - .7*b + offsets) * valid
    mask_logits = torch.arange(C+1, dtype=torch.float32)[None, None, :, None] * a
    masks = mask_logits.expand(len(valid), valid.shape[1], C+1, BINS).softmax(2)
    future = b.expand_as(batch["x"])
    return dict(presence=present, active=active, passive=passive, masks=masks, future=future)


class GradientDiagnosticOracles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_exact_shared_scope_includes_time_fine_and_tau_but_no_heads(self):
        model = AmbientNet("N2")
        named, scopes, layout = diagnostic.selection(model)
        self.assertEqual(len(named), 23)
        self.assertEqual(len(scopes["shared"]), 72888)
        self.assertEqual(len(scopes["narrow_encoder_gru"]), 20408)
        self.assertEqual({k:len(scopes[k]) for k in diagnostic.BLOCKS}, diagnostic.EXPECTED_COUNTS)
        self.assertFalse(any(n.startswith(("presence.", "routes.", "mask.", "future.")) for n,_ in named))
        self.assertEqual(layout[-1]["stop"], 72888)

    def test_original_weights_recompose_every_arm_objective(self):
        batch,_ = fixture()
        out=outputs(batch, torch.tensor(.2,requires_grad=True),torch.tensor(-.1,requires_grad=True))
        terms,support,counts=diagnostic.terms_and_counts(out,batch)
        self.assertEqual(len(terms),12)
        self.assertEqual(set(terms) - set(diagnostic.LOSSES),{"passive:"+str(c) for c in range(4)})
        self.assertTrue(all(support[k]>0 for k in terms))
        for arm in ("N2","N3","N4","N5"):
            expected,_,_=objective(out,batch,arm)
            actual=sum(terms[k]*w for k,w in diagnostic.weights(arm).items())
            torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
        self.assertEqual(counts["passiveClassNormalizer"], support["passive"])

    def test_class_contributions_have_original_global_denominator_and_gradient(self):
        batch,_=fixture()
        a=nn.Parameter(torch.tensor(.2)); b=nn.Parameter(torch.tensor(-.1))
        terms,support,_=diagnostic.terms_and_counts(outputs(batch,a,b),batch)
        actual=torch.stack([terms["passive:"+str(c)] for c in range(4)]).sum()
        torch.testing.assert_close(actual,terms["passive"],rtol=1e-6,atol=1e-7)
        ga=torch.autograd.grad(actual,(a,b),retain_graph=True)
        ge=torch.autograd.grad(terms["passive"],(a,b),retain_graph=True)
        for x,y in zip(ga,ge):torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-7)
        self.assertAlmostEqual(sum(support["passive:"+str(c)] for c in range(4)),support["passive"])

    def test_whole_pool_objective_is_not_unweighted_mean_of_unequal_batches(self):
        batch,_=fixture()
        out=outputs(batch,torch.tensor(.2),torch.tensor(-.1))
        full,_,_=diagnostic.terms_and_counts(out,batch)
        halves=[]
        for indexes in (slice(0,1),slice(1,3)):
            sub={k:v[indexes] for k,v in batch.items()}
            o={k:v[indexes] for k,v in out.items()}
            terms,_,_=diagnostic.terms_and_counts(o,sub)
            halves.append(float(terms["passive"]))
        self.assertGreater(abs(float(full["passive"])-sum(halves)/2),1e-5)

    def test_unconnected_zero_missing_and_nonfinite_are_distinct(self):
        a=nn.Parameter(torch.tensor(2.)); b=nn.Parameter(torch.tensor(3.))
        terms={"finite":a*a,"zero":a*0,"constant":torch.tensor(4.),
               "missing":a*1,"nonfinite":a*float("nan")}
        vectors,records,calls=diagnostic.gradients(terms,{k:0 if k=="missing" else 1 for k in terms},
                                                 [("encoder.weight",a),("cell.bias",b)])
        self.assertEqual(records["finite"]["status"],"OK")
        self.assertEqual(records["finite"]["parameters"][1]["status"],"UNCONNECTED")
        self.assertEqual(records["zero"]["status"],"ZERO")
        self.assertEqual(records["zero"]["parameters"][0]["status"],"ZERO")
        self.assertEqual(records["constant"]["status"],"UNCONNECTED")
        self.assertEqual(records["missing"]["status"],"MISSING_OPPORTUNITY")
        self.assertEqual(records["nonfinite"]["status"],"UNAVAILABLE")
        np.testing.assert_array_equal(vectors["finite"],[4.,0.])
        self.assertIsNone(vectors["missing"]); self.assertIsNone(vectors["nonfinite"])
        self.assertEqual(calls,2)

    def test_derivative_exception_and_nonfinite_derivative_stay_unavailable(self):
        a=nn.Parameter(torch.tensor(0.))
        with patch.object(torch.autograd,"grad",side_effect=RuntimeError("synthetic derivative failure")):
            vectors,records,calls=diagnostic.gradients({"x":a*2},{"x":1},[("encoder.w",a)])
        self.assertIsNone(vectors["x"]); self.assertEqual(records["x"]["status"],"UNAVAILABLE")
        vectors,records,calls=diagnostic.gradients({"x":torch.sqrt(a)},{"x":1},[("encoder.w",a)])
        self.assertIsNone(vectors["x"]);self.assertIn("NONFINITE_GRADIENT",records["x"]["error"])

    def test_pair_zero_tiny_and_unavailable_have_null_cosine(self):
        for vector in (np.zeros(2),np.array([1e-13,0.])):
            item=diagnostic.pair(vector,np.ones(2))
            self.assertEqual(item["status"],"NUMERICALLY_TINY")
            self.assertIsNone(item["cosine"]); self.assertIsNone(item["angleDegrees"])
            json.dumps(item,allow_nan=False)
        self.assertEqual(diagnostic.pair(None,np.ones(2))["status"],"UNAVAILABLE")

    def test_pair_conflict_and_positive_scaling_preserve_angle(self):
        a=np.array([1.,0.]);b=np.array([-1.,1.])
        original=diagnostic.pair(a,b);scaled=diagnostic.pair(3*a,.5*b)
        self.assertAlmostEqual(original["cosine"],-1/np.sqrt(2))
        self.assertAlmostEqual(original["angleDegrees"],135.)
        self.assertAlmostEqual(original["cosine"],scaled["cosine"])
        self.assertAlmostEqual(scaled["dot"],1.5*original["dot"])

    def test_inactive_weight_does_not_turn_raw_failure_into_active_contribution(self):
        vectors={k:np.array([1.,2.],np.float32) for k in diagnostic.LOSSES}
        vectors.update({"passive:"+str(c):np.array([.25,.5],np.float32) for c in range(4)})
        vectors["conditional"]=None
        records={k:dict(status="UNAVAILABLE" if v is None else "OK") for k,v in vectors.items()}
        scopes={"shared":np.array([0,1])}
        n2=diagnostic.weighted_view(vectors,records,scopes,"N2")["shared"]
        row=n2["components"]["conditional"]
        self.assertEqual(row["weightedStatus"],"INACTIVE_WEIGHT")
        self.assertEqual(row["weightedNorm"],0.)
        self.assertEqual(row["rawStatus"],"UNAVAILABLE")
        self.assertIsNone(row["rawNorm"])
        self.assertIsNotNone(n2["totalNorm"])
        n5=diagnostic.weighted_view(vectors,records,scopes,"N5")["shared"]
        self.assertIsNone(n5["totalNorm"])
        self.assertIsNone(n5["directions"]["passive"]["toAuxiliary"]["cosine"])

    def test_weighted_norms_use_original_scalars(self):
        vectors={k:np.array([3.,4.],np.float32) for k in diagnostic.LOSSES}
        vectors.update({"passive:"+str(c):np.array([.75,1.],np.float32) for c in range(4)})
        records={k:dict(status="OK") for k in vectors}
        view=diagnostic.weighted_view(vectors,records,{"shared":np.array([0,1])},"N5")["shared"]
        self.assertAlmostEqual(view["components"]["mask"]["weightedNorm"],1.25)
        self.assertAlmostEqual(view["components"]["future"]["weightedNorm"],.25)
        self.assertAlmostEqual(view["components"]["boundary"]["weightedNorm"],2.5)
        self.assertAlmostEqual(view["cancellationRatio"],1.)

    def test_error_wrapper_keeps_original_events_and_unknowns(self):
        batch,episodes=fixture()
        out={k:v.detach().numpy() for k,v in outputs(batch,torch.tensor(.2),torch.tensor(-.1)).items()}
        data={k:v.numpy() for k,v in batch.items()}
        result=diagnostic.errors(out,data,episodes)
        self.assertEqual(result["original"],score(out,data,episodes))
        for c,name in enumerate(diagnostic.CLASSES):
            rows=result["descriptiveStrata"][name]
            for channel in ("presence","active","passive"):
                counts=rows[channel]["difficulty"]
                eligible=sum(x["positiveCount"]+x["negativeCount"] for x in counts.values())
                v=data["valid"].astype(bool)
                if channel=="active":v=v&data["query"][...,c].astype(bool)
                if channel=="passive":v=v&data["passive_valid"][...,c].astype(bool)
                self.assertEqual(eligible,int(v.sum()))

    def test_absent_windows_do_not_enter_weak_positive_stratum(self):
        batch,episodes=fixture()
        out={k:v.detach().numpy() for k,v in outputs(batch,torch.tensor(.2),torch.tensor(-.1)).items()}
        data={k:v.numpy() for k,v in batch.items()}
        result=diagnostic.errors(out,data,episodes)
        for c,name in enumerate(diagnostic.CLASSES):
            for channel in ("presence","active","passive"):
                rows=result["descriptiveStrata"][name][channel]
                positive=sum(x["positiveCount"] for x in rows["difficulty"].values())
                self.assertEqual(sum(x["denominator"] for x in rows["positiveIsolatedPowerRatio"].values()),positive)

    def test_single_initial_forward_reports_four_weight_views_without_mutation(self):
        torch.manual_seed(919)
        model=AmbientNet("N2");batch,episodes=fixture()
        original=state_sha(model.state_dict())
        with patch.object(model,"forward",wraps=model.forward) as forward, \
             patch.object(torch.optim,"AdamW",side_effect=AssertionError("optimizer forbidden")):
            result,vectors=diagnostic.analyze(model,batch,episodes,"initial")
        self.assertEqual(forward.call_count,1)
        self.assertEqual(result["measuredStateCount"],1)
        self.assertEqual(set(result["weightedViews"]),{"N2","N3","N4","N5"})
        self.assertEqual(result["forwardCalls"],1)
        self.assertLessEqual(result["vjpCalls"],12)
        self.assertEqual(result["status"],"COMPLETE_DIAGNOSTIC")
        self.assertTrue(result["passiveClassDecomposition"]["withinFloat32Tolerance"])
        self.assertEqual(result["stateSha256Before"],original)
        self.assertEqual(state_sha(model.state_dict()),original)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(result["optimizerUpdates"],0)
        json.dumps(result,allow_nan=False)
        self.assertEqual(set(vectors),set(result["losses"]))

    def test_pin_rejection_precedes_any_model_loading(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"fixture.bin";p.write_bytes(b"synthetic")
            diagnostic.verify_pins(root,{"fixture.bin":diagnostic.sha(p)})
            with self.assertRaisesRegex(ValueError,"DIAGNOSTIC_INPUT_BINDING"):
                diagnostic.verify_pins(root,{"fixture.bin":"0"*64})

    def test_no_extra_point_or_arm(self):
        with self.assertRaisesRegex(ValueError,"POINT"):
            diagnostic.load_point("not-opened","not-opened","step80")
        with self.assertRaisesRegex(ValueError,"ARM"):diagnostic.weights("N0")


if __name__=="__main__":
    unittest.main()

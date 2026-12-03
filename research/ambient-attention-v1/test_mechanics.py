"""CPU mechanics tests; no optimizer, fitted weights or microphone."""
import json, unittest
import numpy as np
import torch
from data import BINS,C,DT,STEP_SAMPLES,STEPS,episode,features
from model import AmbientNet,AttentionRuntime,ARMS,loss

class Mechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.case,cls.meta=episode(19017)
        cls.batch={k:torch.from_numpy(v[:12])[None] for k,v in cls.case.items()}
    def test_causal_frontend_prefix(self):
        r=np.random.default_rng(4);x=r.normal(size=STEP_SAMPLES*4).astype(np.float32)
        self.assertTrue(np.array_equal(features(x)[:2],features(x[:STEP_SAMPLES*2])))
    def test_complete_window_required(self):
        with self.assertRaises(ValueError):features(np.zeros(STEP_SAMPLES-1,np.float32))
    def test_inference_inputs_do_not_contain_labels(self):
        self.assertEqual(self.batch["x"].shape[-1],BINS)
        self.assertEqual(self.batch["query"].shape[-1],C)
        self.assertFalse(np.shares_memory(self.case["x"],self.case["active"]))
    def test_all_arms_same_parameter_count(self):
        counts={sum(p.numel() for p in AmbientNet(a).parameters()) for a in ARMS}
        self.assertEqual(len(counts),1)
    def test_streamed_and_batched_match(self):
        torch.manual_seed(14);m=AmbientNet().eval();b=self.batch
        with torch.no_grad():
            whole,last=m(b["x"],b["query"],b["valid"])
            h=m.initial(1,"cpu");parts=[]
            for i in range(b["x"].shape[1]):
                out,h=m.step(b["x"][:,i],b["query"][:,i],h,b["valid"][:,i]);parts.append(out["active"])
            self.assertTrue(torch.allclose(whole["active"],torch.stack(parts,dim=1),atol=2e-6,rtol=2e-6))
            self.assertTrue(torch.allclose(h,last,atol=2e-6,rtol=2e-6))
    def test_batched_encoder_preserves_streaming_gradients(self):
        torch.manual_seed(41);a=AmbientNet();b=AmbientNet();b.load_state_dict(a.state_dict())
        v=self.batch;ao,_=a(v["x"],v["query"],v["valid"]);loss(ao,v)[0].backward()
        h=b.initial(1,"cpu");parts={}
        for i in range(v["x"].shape[1]):
            item,h=b.step(v["x"][:,i],v["query"][:,i],h,v["valid"][:,i])
            for k,z in item.items():parts.setdefault(k,[]).append(z)
        bo={k:torch.stack(z,dim=1) for k,z in parts.items()};loss(bo,v)[0].backward()
        for (ka,va),(kb,vb) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(ka,kb)
            self.assertTrue(torch.allclose(va.grad,vb.grad,atol=2e-6,rtol=2e-5),ka)
    def test_future_query_cannot_change_past(self):
        torch.manual_seed(15);m=AmbientNet().eval();b=self.batch;q=b["query"].clone();q[:,8:]=1
        with torch.no_grad():
            a,_=m(b["x"],b["query"],b["valid"]);z,_=m(b["x"],q,b["valid"])
            self.assertTrue(torch.equal(a["active"][:,:8],z["active"][:,:8]))
    def test_missing_does_not_assimilate_zero_or_create_focus(self):
        m=AmbientNet().eval();h=torch.ones(1,48)
        with torch.no_grad():
            out,new=m.step(torch.randn(1,BINS),torch.ones(1,C),h,torch.zeros(1))
            self.assertTrue(torch.equal(out["active"],torch.zeros(1,C)))
            self.assertTrue(torch.equal(out["passive"],torch.zeros(1,C)))
            self.assertTrue(torch.allclose(new,h*np.exp(-DT/30)))
    def test_query_ablation_is_exact(self):
        torch.manual_seed(16);m=AmbientNet("no_query").eval();b=self.batch
        with torch.no_grad():
            a,_=m(b["x"],b["query"],b["valid"]);z,_=m(b["x"],torch.ones_like(b["query"]),b["valid"])
            self.assertTrue(torch.equal(a["active"],z["active"]))
    def test_rms_arm_ignores_spectral_shape(self):
        torch.manual_seed(18);m=AmbientNet("rms_only").eval()
        q=torch.zeros(1,C);h=m.initial(1,"cpu");v=torch.ones(1);r=torch.tensor([-45.])
        with torch.no_grad():
            a,_=m.step(torch.randn(1,BINS),q,h,v,rms=r)
            b,_=m.step(torch.randn(1,BINS)*4,q,h,v,rms=r)
            self.assertTrue(torch.equal(a["active"],b["active"]))
        with self.assertRaises(ValueError):m.step(torch.zeros(1,BINS),q,h,v)
    def test_gradient_reaches_encoder_memory_router_and_masks(self):
        torch.manual_seed(17);m=AmbientNet();b=self.batch
        out,_=m(b["x"],b["query"],b["valid"]);v,_=loss(out,b);v.backward()
        for name in ["encoder.0.weight","cell.weight_hh","routes.0.weight","mask.weight","tau_raw"]:
            g=dict(m.named_parameters())[name].grad
            self.assertIsNotNone(g,name);self.assertTrue(torch.isfinite(g).all(),name)
            self.assertGreater(float(g.abs().sum()),0,name)
    def test_runtime_consumer_no_missing_observation(self):
        rt=AttentionRuntime(AmbientNet())
        before=rt.time;r=rt.push([],query="motor_texture",valid=False)
        self.assertEqual(r["focus"],[]);self.assertGreater(rt.time,before)
        with self.assertRaises(ValueError):rt.push(np.zeros(STEP_SAMPLES,np.float32),"invented_source")
    def test_same_seed_data_reproducible(self):
        a,ma=episode(19019);b,mb=episode(19019)
        self.assertEqual(ma,mb)
        for k in a:self.assertTrue(np.array_equal(a[k],b[k]),k)
    def test_raw_audio_reproduces_stored_features_and_no_label_change(self):
        a,ma,pcm=episode(19023,return_audio=True);b,mb=episode(19023)
        self.assertEqual(ma,mb)
        for key in a:self.assertTrue(np.array_equal(a[key],b[key]),key)
        f=features(pcm);f[a["valid"]==0]=0
        self.assertTrue(np.array_equal(f,a["x"]))
    def test_fit_requires_edge_cuda_before_creating_outputs(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from train import fit
        with patch("torch.cuda.is_available",return_value=False):
            with self.assertRaisesRegex(RuntimeError,"EDGE_CUDA_REQUIRED_NO_CPU_FALLBACK"):
                fit(SimpleNamespace())
    def test_split_seed_ranges_disjoint(self):
        from data import SPLITS
        groups=[set(range(start,start+n)) for start,n in SPLITS.values()]
        for i,a in enumerate(groups):
            for b in groups[i+1:]:self.assertFalse(a & b)
    def test_valid_quiet_is_not_missing(self):
        r=AttentionRuntime(AmbientNet()).push(np.zeros(STEP_SAMPLES,np.float32),valid=True)
        self.assertTrue(r["valid"])
        self.assertTrue(all(np.isfinite(r["backgroundPresence"])))

if __name__=="__main__":unittest.main(verbosity=2)
